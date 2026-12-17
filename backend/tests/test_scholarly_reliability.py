from __future__ import annotations

import asyncio
import json
import time

import httpx
import pytest

from app.retrieval import scholarly


def _make_oa_response(url: str, title: str = "Sign Language Transformers") -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "results": [
                {
                    "id": "https://openalex.org/W100",
                    "doi": "https://doi.org/10.1000/oa.100",
                    "title": title,
                    "publication_year": 2023,
                    "cited_by_count": 10,
                    "authorships": [{"author": {"display_name": "Ada Lovelace"}}],
                    "primary_location": {},
                    "open_access": {},
                    "abstract_inverted_index": {"Sign": [0], "language": [1], "transformers": [2]},
                }
            ]
        },
        request=httpx.Request("GET", url),
    )


def _make_arxiv_response(url: str, title: str = "Sign Language Recognition Review") -> httpx.Response:
    xml_body = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<feed xmlns="http://www.w3.org/2005/Atom">'
        "<entry>"
        "<id>http://arxiv.org/abs/2301.00001v1</id>"
        "<published>2023-01-01T00:00:00Z</published>"
        f"<title>{title}</title>"
        "<summary>Deep learning for sign language recognition and translation.</summary>"
        "<author><name>Alan Turing</name></author>"
        "</entry>"
        "</feed>"
    )
    return httpx.Response(200, text=xml_body, request=httpx.Request("GET", url))


def _make_s2_success_response(url: str, items: list[dict]) -> httpx.Response:
    return httpx.Response(
        200,
        json={"data": items},
        request=httpx.Request("GET", url),
    )


@pytest.mark.asyncio
async def test_s2_success_with_results_and_genuine_zero_results(monkeypatch):
    scholarly.reset_s2_rate_limiter()
    monkeypatch.setenv("SEMANTIC_SCHOLAR_API_KEY", "s2-secret-test-key")
    monkeypatch.setenv("EGRAV_S2_MIN_INTERVAL_SECONDS", "0.01")
    seen_headers = []

    class MockClient:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return False

        async def get(self, url, params=None, headers=None):
            if "api.semanticscholar.org" in url:
                seen_headers.append(headers or {})
                if params and "empty" in params.get("query", ""):
                    return _make_s2_success_response(url, [])
                return _make_s2_success_response(
                    url,
                    [
                        {
                            "title": "Gloss-Free Sign Language Translation",
                            "abstract": "End-to-end sign translation without gloss supervision.",
                            "year": 2024,
                            "authors": [{"name": "Grace Hopper"}],
                            "citationCount": 25,
                            "venue": "CVPR",
                            "externalIds": {"DOI": "10.1000/s2.1"},
                            "url": "https://semanticscholar.org/paper/1",
                        }
                    ],
                )
            if "api.openalex.org" in url:
                return _make_oa_response(url)
            return _make_arxiv_response(url)

    monkeypatch.setattr(httpx, "AsyncClient", MockClient)

    # 1. Success with results
    papers, _raw, _dupes, counts, statuses, _rej, _elig, details = await scholarly.discover_papers(
        queries=["sign language translation"],
        max_results=5,
        return_detailed_status=True,
    )
    assert seen_headers[0]["x-api-key"] == "s2-secret-test-key"
    assert counts["semantic_scholar"] == 1
    assert statuses["semantic_scholar"] == "ok"
    assert details["semantic_scholar"]["state"] == "SUCCESS_WITH_RESULTS"
    assert len(papers) >= 1

    # 2. Genuine zero results
    scholarly.reset_s2_rate_limiter()
    _p2, _raw2, _d2, counts2, statuses2, _r2, _e2, details2 = await scholarly.discover_papers(
        queries=["empty query zero hits"],
        max_results=5,
        return_detailed_status=True,
    )
    assert counts2["semantic_scholar"] == 0
    assert statuses2["semantic_scholar"] == "ok"
    assert details2["semantic_scholar"]["state"] == "SUCCESS_ZERO_RESULTS"
    scholarly.reset_s2_rate_limiter()


@pytest.mark.asyncio
async def test_s2_429_respects_retry_after_and_without_retry_after(monkeypatch):
    scholarly.reset_s2_rate_limiter()
    monkeypatch.delenv("SEMANTIC_SCHOLAR_API_KEY", raising=False)
    sleep_calls: list[float] = []

    async def fake_sleep(delay: float):
        sleep_calls.append(delay)

    monkeypatch.setattr(asyncio, "sleep", fake_sleep)

    # Case A: 429 with explicit Retry-After: 27 -> cooldown must be >= 25s ahead
    class Mock429RetryAfter:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return False

        async def get(self, url, params=None, headers=None):
            if "api.semanticscholar.org" in url:
                return httpx.Response(
                    429,
                    headers={"Retry-After": "27"},
                    request=httpx.Request("GET", url),
                )
            if "api.openalex.org" in url:
                return _make_oa_response(url)
            return _make_arxiv_response(url)

    monkeypatch.setattr(httpx, "AsyncClient", Mock429RetryAfter)
    t_before = time.monotonic()
    papers, _raw, _dupes, counts, statuses, _rej, _elig, details = await scholarly.discover_papers(
        queries=["sign language", "gloss free"],
        max_results=5,
        return_detailed_status=True,
    )
    cooldown_remaining = scholarly._S2_COOLDOWN_UNTIL - t_before
    assert cooldown_remaining >= 26.0
    assert details["semantic_scholar"]["state"] == "RATE_LIMITED"
    assert details["semantic_scholar"]["retry_after_seconds"] == 27.0
    assert statuses["semantic_scholar"] == "http_429"
    assert details["openalex"]["state"] == "SUCCESS_WITH_RESULTS"
    assert details["arxiv"]["state"] == "SUCCESS_WITH_RESULTS"
    assert len(papers) >= 1

    # Case B: 429 without Retry-After -> controlled default cooldown (15s) and short-circuit
    scholarly.reset_s2_rate_limiter()
    sleep_calls.clear()
    s2_calls = 0

    class Mock429NoHeader:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return False

        async def get(self, url, params=None, headers=None):
            nonlocal s2_calls
            if "api.semanticscholar.org" in url:
                s2_calls += 1
                return httpx.Response(429, request=httpx.Request("GET", url))
            if "api.openalex.org" in url:
                return _make_oa_response(url)
            return _make_arxiv_response(url)

    monkeypatch.setattr(httpx, "AsyncClient", Mock429NoHeader)
    t_b = time.monotonic()
    _p_b, _r_b, _d_b, _c_b, st_b, _rj, _el, det_b = await scholarly.discover_papers(
        queries=["query one", "query two", "query three"],
        max_results=5,
        return_detailed_status=True,
    )
    assert s2_calls == 3  # Only first query retried; remaining 2 short-circuited
    assert scholarly._S2_COOLDOWN_UNTIL - t_b >= 14.0
    assert det_b["semantic_scholar"]["state"] == "RATE_LIMITED"
    assert st_b["semantic_scholar"] == "http_429"
    scholarly.reset_s2_rate_limiter()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "status_code,expected_state,expected_legacy",
    [
        (401, "AUTHENTICATION_ERROR", "http_401"),
        (403, "AUTHENTICATION_ERROR", "http_403"),
        (500, "API_ERROR", "http_500"),
        (503, "API_ERROR", "http_503"),
    ],
)
async def test_s2_http_errors_distinguished_from_zero_results(
    monkeypatch, status_code: int, expected_state: str, expected_legacy: str
):
    scholarly.reset_s2_rate_limiter()
    monkeypatch.setenv("EGRAV_S2_MIN_INTERVAL_SECONDS", "0.01")

    async def fast_sleep(_d: float):
        return None

    monkeypatch.setattr(asyncio, "sleep", fast_sleep)

    s2_attempts = 0

    class MockHttpError:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return False

        async def get(self, url, params=None, headers=None):
            nonlocal s2_attempts
            if "api.semanticscholar.org" in url:
                s2_attempts += 1
                return httpx.Response(status_code, request=httpx.Request("GET", url))
            if "api.openalex.org" in url:
                return _make_oa_response(url)
            return _make_arxiv_response(url)

    monkeypatch.setattr(httpx, "AsyncClient", MockHttpError)
    papers, _raw, _dupes, counts, statuses, _r, _e, details = await scholarly.discover_papers(
        queries=["sign language recognition"],
        max_results=5,
        return_detailed_status=True,
    )
    if status_code in {401, 403}:
        assert s2_attempts == 1  # Auth errors must not retry
    assert counts["semantic_scholar"] == 0
    assert statuses["semantic_scholar"] == expected_legacy
    assert details["semantic_scholar"]["state"] == expected_state
    assert details["semantic_scholar"]["state"] != "SUCCESS_ZERO_RESULTS"
    assert len(papers) >= 1  # OpenAlex and arXiv unaffected
    scholarly.reset_s2_rate_limiter()


@pytest.mark.asyncio
async def test_s2_network_timeout_malformed_json_and_mixed_queries(monkeypatch):
    scholarly.reset_s2_rate_limiter()
    monkeypatch.setenv("EGRAV_S2_MIN_INTERVAL_SECONDS", "0.01")

    async def fast_sleep(_d: float):
        return None

    monkeypatch.setattr(asyncio, "sleep", fast_sleep)

    # 1. Timeout
    class MockTimeout:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return False

        async def get(self, url, params=None, headers=None):
            if "api.semanticscholar.org" in url:
                raise httpx.TimeoutException("read timeout")
            if "api.openalex.org" in url:
                return _make_oa_response(url)
            return _make_arxiv_response(url)

    monkeypatch.setattr(httpx, "AsyncClient", MockTimeout)
    _p, _r, _d, _c, st_t, _rj, _el, det_t = await scholarly.discover_papers(
        queries=["sign language"], max_results=5, return_detailed_status=True
    )
    assert st_t["semantic_scholar"] == "timeout"
    assert det_t["semantic_scholar"]["state"] == "TIMEOUT"

    # 2. Network error
    scholarly.reset_s2_rate_limiter()

    class MockNetErr:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return False

        async def get(self, url, params=None, headers=None):
            if "api.semanticscholar.org" in url:
                raise httpx.ConnectError("dns fail", request=httpx.Request("GET", url))
            if "api.openalex.org" in url:
                return _make_oa_response(url)
            return _make_arxiv_response(url)

    monkeypatch.setattr(httpx, "AsyncClient", MockNetErr)
    _p, _r, _d, _c, st_n, _rj, _el, det_n = await scholarly.discover_papers(
        queries=["sign language"], max_results=5, return_detailed_status=True
    )
    assert st_n["semantic_scholar"] == "network_error"
    assert det_n["semantic_scholar"]["state"] == "NETWORK_ERROR"

    # 3. Malformed JSON
    scholarly.reset_s2_rate_limiter()

    class MockBadJson:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return False

        async def get(self, url, params=None, headers=None):
            if "api.semanticscholar.org" in url:
                return httpx.Response(200, text="<html>not json</html>", request=httpx.Request("GET", url))
            if "api.openalex.org" in url:
                return _make_oa_response(url)
            return _make_arxiv_response(url)

    monkeypatch.setattr(httpx, "AsyncClient", MockBadJson)
    _p, _r, _d, _c, st_j, _rj, _el, det_j = await scholarly.discover_papers(
        queries=["sign language"], max_results=5, return_detailed_status=True
    )
    assert st_j["semantic_scholar"] == "parse_error"
    assert det_j["semantic_scholar"]["state"] == "API_ERROR"

    # 4. Mixed successful and failed S2 queries: preserve results AND preserve failure status!
    scholarly.reset_s2_rate_limiter()

    class MockMixed:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return False

        async def get(self, url, params=None, headers=None):
            if "api.semanticscholar.org" in url:
                q = (params or {}).get("query", "")
                if "first" in q:
                    return _make_s2_success_response(
                        url,
                        [
                            {
                                "title": "Mixed Query S2 Paper",
                                "abstract": "Returned before rate limit hit.",
                                "year": 2024,
                                "authors": [{"name": "Linus Torvalds"}],
                                "citationCount": 4,
                                "externalIds": {},
                                "url": "https://semanticscholar.org/paper/mixed",
                            }
                        ],
                    )
                return httpx.Response(
                    429,
                    headers={"Retry-After": "12"},
                    request=httpx.Request("GET", url),
                )
            if "api.openalex.org" in url:
                return _make_oa_response(url)
            return _make_arxiv_response(url)

    monkeypatch.setattr(httpx, "AsyncClient", MockMixed)
    papers_m, _raw_m, _d_m, counts_m, st_m, _rj_m, _el_m, det_m = await scholarly.discover_papers(
        queries=["first s2 query", "second failing query"],
        max_results=10,
        return_detailed_status=True,
    )
    assert counts_m["semantic_scholar"] == 1
    assert any(p.title == "Mixed Query S2 Paper" for p in papers_m)
    assert st_m["semantic_scholar"] == "http_429"
    assert det_m["semantic_scholar"]["state"] == "RATE_LIMITED"
    assert det_m["semantic_scholar"]["partial_results"] is True
    assert det_m["semantic_scholar"]["queries_succeeded"] == 1
    assert det_m["semantic_scholar"]["queries_failed"] == 1

    # 5. Unauthenticated vs authenticated throttling & no stale Retry-After on subsequent 503
    scholarly.reset_s2_rate_limiter()
    monkeypatch.delenv("EGRAV_S2_MIN_INTERVAL_SECONDS", raising=False)
    monkeypatch.delenv("SEMANTIC_SCHOLAR_API_KEY", raising=False)
    unauth_sleeps: list[float] = []

    async def record_sleep(d: float):
        unauth_sleeps.append(d)

    monkeypatch.setattr(asyncio, "sleep", record_sleep)

    class MockOkAnd503:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return False

        async def get(self, url, params=None, headers=None):
            if "api.semanticscholar.org" in url:
                q = (params or {}).get("query", "")
                if "ok_first" in q:
                    return _make_s2_success_response(url, [])
                return httpx.Response(503, request=httpx.Request("GET", url))
            if "api.openalex.org" in url:
                return _make_oa_response(url)
            return _make_arxiv_response(url)

    monkeypatch.setattr(httpx, "AsyncClient", MockOkAnd503)
    await scholarly.discover_papers(queries=["ok_first"], max_results=5, return_detailed_status=True)
    # Second unauthenticated call within 1.15s triggers pacing sleep
    _p5, _r5, _d5, _c5, st5, _rj5, _el5, det5 = await scholarly.discover_papers(
        queries=["second_503"], max_results=5, return_detailed_status=True
    )
    assert any(0.5 <= s <= 1.2 for s in unauth_sleeps)
    assert st5["semantic_scholar"] == "http_503"
    assert det5["semantic_scholar"]["state"] == "API_ERROR"
    assert "retry_after_seconds" not in det5["semantic_scholar"]
    scholarly.reset_s2_rate_limiter()
