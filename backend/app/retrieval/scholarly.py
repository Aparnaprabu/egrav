from __future__ import annotations

import asyncio
import logging
import math
import random
import re
import time
import xml.etree.ElementTree as ET
from difflib import SequenceMatcher
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import quote_plus

import httpx
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from app.config import settings
from app.llm.client import parse_retry_after
from app.schemas import PaperRecord

logger = logging.getLogger("egrav.scholarly")

_S2_SEMAPHORE = asyncio.Semaphore(1)
_S2_LAST_REQUEST_AT: float = 0.0
_S2_COOLDOWN_UNTIL: float = 0.0
_S2_LAST_RETRY_AFTER: Optional[float] = None
_CROSSREF_CACHE: Dict[str, Dict[str, Any]] = {}
_SCHOLARLY_QUERY_CACHE: Dict[Tuple[str, str, int, Optional[int]], Tuple[float, List[PaperRecord], str]] = {}
_SCHOLARLY_CACHE_TTL_SECONDS = 300.0


def reset_s2_rate_limiter() -> None:
    """Reset Semantic Scholar pacing, cooldown, and query cache state (primarily for tests)."""
    global _S2_LAST_REQUEST_AT, _S2_COOLDOWN_UNTIL, _S2_LAST_RETRY_AFTER
    _S2_LAST_REQUEST_AT = 0.0
    _S2_COOLDOWN_UNTIL = 0.0
    _S2_LAST_RETRY_AFTER = None
    _CROSSREF_CACHE.clear()
    _SCHOLARLY_QUERY_CACHE.clear()


def classify_source_state(raw_status: str, result_count: int) -> str:
    """Map an internal HTTP/transport status string + result count to an explicit 7-state code."""
    st = (raw_status or "").strip().lower()
    if st == "ok":
        return "SUCCESS_WITH_RESULTS" if result_count > 0 else "SUCCESS_ZERO_RESULTS"
    if st == "http_429":
        return "RATE_LIMITED"
    if st in {"http_401", "http_403"}:
        return "AUTHENTICATION_ERROR"
    if st == "timeout":
        return "TIMEOUT"
    if st == "network_error":
        return "NETWORK_ERROR"
    return "API_ERROR"

_GENERIC_DISCOVERY_WORDS = {
    "ai", "based", "using", "via", "for", "with", "under", "and", "the", "from",
    "deep", "learning", "machine", "neural", "network", "networks", "model", "models",
    "framework", "system", "approach", "method", "methods", "detection", "classification",
    "recognition", "prediction", "analysis", "evaluation", "study", "studies", "survey",
    "review", "automated", "intelligent",
}


def _normalize_title(title: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", (title or "").lower())


def _normalize_doi(doi: Optional[str]) -> Optional[str]:
    if not doi:
        return None
    cleaned = doi.strip().lower()
    cleaned = re.sub(r"^https?://(dx\.)?doi\.org/", "", cleaned)
    return cleaned or None


def _titles_similar(norm_a: str, norm_b: str) -> bool:
    if not norm_a or not norm_b:
        return False
    if norm_a == norm_b:
        return True
    if abs(len(norm_a) - len(norm_b)) > max(8, int(0.15 * max(len(norm_a), len(norm_b)))):
        return False
    return SequenceMatcher(None, norm_a, norm_b).ratio() >= 0.92


def _reconstruct_openalex_abstract(inverted_index: Optional[Dict[str, List[int]]]) -> str:
    if not inverted_index:
        return ""
    max_pos = 0
    for positions in inverted_index.values():
        if positions:
            max_pos = max(max_pos, max(positions))
    words = [""] * (max_pos + 1)
    for token, positions in inverted_index.items():
        for pos in positions:
            if 0 <= pos < len(words):
                words[pos] = token
    return " ".join(w for w in words if w).strip()


async def _get_with_backoff_meta(
    url: str,
    params: Optional[Dict[str, str]] = None,
    headers: Optional[Dict[str, str]] = None,
    timeout: float = 20.0,
    max_attempts: int = 3,
    source_name: str = "scholarly",
    max_retry_after: float = 30.0,
) -> Tuple[Optional[httpx.Response], str, Dict[str, Any]]:
    last_status = "request_failed"
    meta: Dict[str, Any] = {"retry_after": None, "status_code": None}
    async with httpx.AsyncClient(timeout=timeout, follow_redirects=True) as client:
        for attempt in range(max_attempts):
            try:
                resp = await client.get(url, params=params, headers=headers)
            except httpx.TimeoutException:
                last_status = "timeout"
                if attempt < max_attempts - 1:
                    delay = round(1.0 * (2**attempt) + random.uniform(0.1, 0.45), 2)
                    logger.warning(
                        "Scholarly timeout | source=%s attempt=%s/%s delay_s=%s",
                        source_name,
                        attempt + 1,
                        max_attempts,
                        delay,
                    )
                    await asyncio.sleep(delay)
                    continue
                logger.warning("Scholarly timeout exhausted | source=%s status=%s", source_name, last_status)
                return None, last_status, meta
            except httpx.TransportError as exc:
                last_status = "network_error"
                if attempt < max_attempts - 1:
                    delay = round(1.0 * (2**attempt) + random.uniform(0.1, 0.45), 2)
                    logger.warning(
                        "Scholarly network error | source=%s attempt=%s/%s delay_s=%s err=%s",
                        source_name,
                        attempt + 1,
                        max_attempts,
                        delay,
                        str(exc)[:100],
                    )
                    await asyncio.sleep(delay)
                    continue
                return None, last_status, meta
            except Exception:
                return None, "request_failed", meta

            meta["status_code"] = resp.status_code
            if resp.status_code == 200:
                return resp, "ok", meta
            last_status = f"http_{resp.status_code}"
            if resp.status_code in {401, 403}:
                logger.warning(
                    "Scholarly auth error | source=%s status=%s (not retrying)",
                    source_name,
                    last_status,
                )
                return None, last_status, meta

            resp_headers = getattr(resp, "headers", None) or {}
            ra_raw = resp_headers.get("Retry-After") or resp_headers.get("retry-after")
            ra_secs = parse_retry_after(ra_raw, max_delay=max_retry_after)
            if ra_secs is not None:
                meta["retry_after"] = ra_secs

            if resp.status_code in {429, 500, 502, 503, 504} and attempt < max_attempts - 1:
                base_delay = 1.2 * (2**attempt) + random.uniform(0.1, 0.45)
                capped_ra = min(ra_secs, 15.0) if ra_secs is not None else None
                delay = round(max(base_delay, capped_ra) if capped_ra is not None else base_delay, 2)
                logger.warning(
                    "Scholarly transient error | source=%s status=%s attempt=%s/%s delay_s=%s retry_after=%s",
                    source_name,
                    last_status,
                    attempt + 1,
                    max_attempts,
                    delay,
                    ra_secs,
                )
                await asyncio.sleep(delay)
                continue
            logger.warning(
                "Scholarly request failed | source=%s status=%s attempt=%s retry_after=%s",
                source_name,
                last_status,
                attempt + 1,
                ra_secs,
            )
            return None, last_status, meta
    return None, last_status, meta


async def _get_with_backoff(
    url: str,
    params: Optional[Dict[str, str]] = None,
    headers: Optional[Dict[str, str]] = None,
    timeout: float = 20.0,
    max_attempts: int = 3,
    source_name: str = "scholarly",
) -> Tuple[Optional[httpx.Response], str]:
    resp, status, _meta = await _get_with_backoff_meta(
        url=url,
        params=params,
        headers=headers,
        timeout=timeout,
        max_attempts=max_attempts,
        source_name=source_name,
    )
    return resp, status


async def search_openalex(
    query: str, limit: int = 12, year_from: Optional[int] = None
) -> Tuple[List[PaperRecord], str]:
    params: Dict[str, str] = {
        "search": query,
        "per-page": str(min(limit, 25)),
        "select": (
            "id,doi,title,publication_year,cited_by_count,authorships,"
            "primary_location,best_oa_location,open_access,abstract_inverted_index"
        ),
    }
    if year_from:
        params["filter"] = f"from_publication_date:{year_from}-01-01"
    if settings.openalex_email:
        params["mailto"] = settings.openalex_email

    resp, status = await _get_with_backoff(
        "https://api.openalex.org/works", params=params, source_name="openalex"
    )
    if not resp:
        return [], status
    try:
        data = resp.json()
    except Exception:
        return [], "parse_error"
    if not isinstance(data, dict):
        return [], "parse_error"

    papers: List[PaperRecord] = []
    for item in data.get("results", []):
        title = (item.get("title") or "").strip()
        if not title:
            continue
        abstract = _reconstruct_openalex_abstract(item.get("abstract_inverted_index"))
        doi = _normalize_doi(item.get("doi"))
        primary_loc = item.get("primary_location") or {}
        best_oa = item.get("best_oa_location") or {}
        oa = item.get("open_access") or {}

        candidate_pdfs = []
        for u in (
            primary_loc.get("pdf_url"),
            best_oa.get("pdf_url"),
            oa.get("oa_url"),
        ):
            if u and isinstance(u, str) and u not in candidate_pdfs:
                candidate_pdfs.append(u)

        pdf_url = candidate_pdfs[0] if candidate_pdfs else None
        landing = primary_loc.get("landing_page_url") or item.get("id") or ""
        if doi and (not landing or "openalex.org" in landing):
            landing = f"https://doi.org/{doi}"
        source_obj = primary_loc.get("source") or {}
        venue = source_obj.get("display_name")
        authors = [
            (a.get("author") or {}).get("display_name", "")
            for a in (item.get("authorships") or [])[:8]
            if (a.get("author") or {}).get("display_name")
        ]
        papers.append(
            PaperRecord(
                paper_id="",
                title=title,
                authors=authors,
                year=item.get("publication_year"),
                venue=venue,
                doi=doi,
                url=landing,
                pdf_url=pdf_url,
                candidate_pdf_urls=candidate_pdfs,
                abstract=abstract,
                source="openalex",
                sources_merged=["openalex"],
                citation_count=int(item.get("cited_by_count") or 0),
            )
        )
    return papers, "ok"


async def search_semantic_scholar(
    query: str, limit: int = 12, year_from: Optional[int] = None
) -> Tuple[List[PaperRecord], str]:
    cache_key = ("semantic_scholar", query.strip().lower(), min(limit, 25), year_from)
    cached = _SCHOLARLY_QUERY_CACHE.get(cache_key)
    if cached and (time.monotonic() - cached[0]) < _SCHOLARLY_CACHE_TTL_SECONDS:
        return [p.model_copy(deep=True) for p in cached[1]], cached[2]

    params: Dict[str, str] = {
        "query": query,
        "limit": str(min(limit, 25)),
        "fields": "title,abstract,year,authors,citationCount,venue,externalIds,openAccessPdf,url",
    }
    if year_from:
        params["year"] = f"{year_from}-"
    headers = {}
    if settings.semantic_scholar_api_key:
        headers["x-api-key"] = settings.semantic_scholar_api_key

    async with _S2_SEMAPHORE:
        global _S2_LAST_REQUEST_AT, _S2_COOLDOWN_UNTIL, _S2_LAST_RETRY_AFTER
        now = time.monotonic()
        if now < _S2_COOLDOWN_UNTIL:
            return [], "http_429"
        configured_interval = settings.s2_min_interval_seconds
        min_interval = (
            configured_interval
            if configured_interval > 0
            else (0.25 if settings.semantic_scholar_api_key else 1.15)
        )
        elapsed = now - _S2_LAST_REQUEST_AT
        if elapsed < min_interval:
            await asyncio.sleep(min_interval - elapsed)
        _S2_LAST_REQUEST_AT = time.monotonic()
        resp, status, meta = await _get_with_backoff_meta(
            "https://api.semanticscholar.org/graph/v1/paper/search",
            params=params,
            headers=headers,
            source_name="semantic_scholar",
            max_retry_after=60.0,
        )
        if status == "http_429":
            ra = meta.get("retry_after")
            _S2_LAST_RETRY_AFTER = ra
            cooldown = float(ra) if ra is not None else 15.0
            _S2_COOLDOWN_UNTIL = time.monotonic() + cooldown
        elif status == "ok":
            _S2_LAST_RETRY_AFTER = None

    if not resp:
        return [], status
    try:
        data = resp.json()
    except Exception:
        return [], "parse_error"
    if not isinstance(data, dict) or not isinstance(data.get("data"), list):
        return [], "parse_error"

    papers: List[PaperRecord] = []
    for item in data.get("data", []):
        title = (item.get("title") or "").strip()
        if not title:
            continue
        ext = item.get("externalIds") or {}
        doi = _normalize_doi(ext.get("DOI"))
        arxiv_id = ext.get("ArXiv")
        oa_pdf = item.get("openAccessPdf") or {}
        candidate_pdfs: List[str] = []
        if oa_pdf.get("url"):
            candidate_pdfs.append(oa_pdf["url"])
        if arxiv_id:
            ax_pdf = f"https://arxiv.org/pdf/{arxiv_id}.pdf"
            if ax_pdf not in candidate_pdfs:
                candidate_pdfs.append(ax_pdf)
        pdf_url = candidate_pdfs[0] if candidate_pdfs else None
        url = item.get("url") or (f"https://doi.org/{doi}" if doi else "")
        authors = [a.get("name", "") for a in (item.get("authors") or [])[:8] if a.get("name")]
        papers.append(
            PaperRecord(
                paper_id="",
                title=title,
                authors=authors,
                year=item.get("year"),
                venue=item.get("venue") or None,
                doi=doi,
                arxiv_id=arxiv_id,
                url=url,
                pdf_url=pdf_url,
                candidate_pdf_urls=candidate_pdfs,
                abstract=(item.get("abstract") or "").strip(),
                source="semantic_scholar",
                sources_merged=["semantic_scholar"],
                citation_count=int(item.get("citationCount") or 0),
            )
        )
    _SCHOLARLY_QUERY_CACHE[cache_key] = (
        time.monotonic(),
        [p.model_copy(deep=True) for p in papers],
        "ok",
    )
    return papers, "ok"


async def search_arxiv(
    query: str, limit: int = 12, year_from: Optional[int] = None
) -> Tuple[List[PaperRecord], str]:
    encoded = quote_plus(query)
    url = (
        f"https://export.arxiv.org/api/query?search_query=all:{encoded}"
        f"&start=0&max_results={min(limit, 25)}&sortBy=relevance&sortOrder=descending"
    )
    resp, status = await _get_with_backoff(url, source_name="arxiv")
    if not resp:
        return [], status
    xml_text = resp.text

    ns = {"atom": "http://www.w3.org/2005/Atom"}
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError:
        return [], "parse_error"

    papers: List[PaperRecord] = []
    for entry in root.findall("atom:entry", ns):
        title = re.sub(r"\s+", " ", (entry.findtext("atom:title", "", ns) or "")).strip()
        if not title:
            continue
        abstract = re.sub(r"\s+", " ", (entry.findtext("atom:summary", "", ns) or "")).strip()
        published = entry.findtext("atom:published", "", ns) or ""
        year = int(published[:4]) if len(published) >= 4 and published[:4].isdigit() else None
        if year_from and year and year < year_from:
            continue
        entry_id = (entry.findtext("atom:id", "", ns) or "").strip()
        arxiv_id = entry_id.split("/abs/")[-1].split("v")[0] if "/abs/" in entry_id else None
        pdf_url = f"https://arxiv.org/pdf/{arxiv_id}.pdf" if arxiv_id else None
        authors = [
            (a.findtext("atom:name", "", ns) or "").strip()
            for a in entry.findall("atom:author", ns)[:8]
            if (a.findtext("atom:name", "", ns) or "").strip()
        ]
        papers.append(
            PaperRecord(
                paper_id="",
                title=title,
                authors=authors,
                year=year,
                venue="arXiv",
                arxiv_id=arxiv_id,
                url=entry_id,
                pdf_url=pdf_url,
                candidate_pdf_urls=[pdf_url] if pdf_url else [],
                abstract=abstract,
                source="arxiv",
                sources_merged=["arxiv"],
                citation_count=0,
            )
        )
    return papers, "ok"


def _is_topic_relevant(paper: PaperRecord, query: str, tfidf_sim: float) -> bool:
    """Reject blatantly off-topic records so irrelevant papers aren't selected just to fill quota."""
    q_tokens = {
        t for t in re.findall(r"[a-z]{3,}", query.lower()) if t not in _GENERIC_DISCOVERY_WORDS
    }
    p_text = f"{paper.title}. {paper.abstract}".lower()
    p_tokens = set(re.findall(r"[a-z]{3,}", p_text))
    if not q_tokens:
        return True
    overlap = len(q_tokens & p_tokens) / len(q_tokens)
    return overlap > 0.0 or tfidf_sim >= 0.12


def deduplicate_and_rank(
    raw_papers: List[PaperRecord],
    query: str,
    max_results: int = 10,
    id_prefix: str = "P",
    filter_irrelevant: bool = False,
    return_counts: bool = False,
):
    """Merge duplicate records across sources (DOI, arXiv ID, fuzzy title), filter irrelevant, and rank."""
    merged: List[PaperRecord] = []
    merged_norm_titles: List[str] = []
    seen_doi: Dict[str, int] = {}
    seen_arxiv: Dict[str, int] = {}
    seen_title: Dict[str, int] = {}
    duplicates_removed = 0

    for paper in raw_papers:
        norm_title = _normalize_title(paper.title)
        if not norm_title:
            continue

        match_idx: Optional[int] = None
        if paper.doi and paper.doi in seen_doi:
            match_idx = seen_doi[paper.doi]
        elif paper.arxiv_id and paper.arxiv_id in seen_arxiv:
            match_idx = seen_arxiv[paper.arxiv_id]
        elif norm_title in seen_title:
            match_idx = seen_title[norm_title]
        else:
            for existing_idx, existing_norm in enumerate(merged_norm_titles):
                if _titles_similar(norm_title, existing_norm):
                    match_idx = existing_idx
                    break

        if match_idx is not None:
            duplicates_removed += 1
            existing = merged[match_idx]
            if paper.source not in existing.sources_merged:
                existing.sources_merged.append(paper.source)
            if len(paper.abstract) > len(existing.abstract):
                existing.abstract = paper.abstract
            for cand in ([paper.pdf_url] if paper.pdf_url else []) + paper.candidate_pdf_urls:
                if cand and cand not in existing.candidate_pdf_urls:
                    existing.candidate_pdf_urls.append(cand)
            if not existing.pdf_url and existing.candidate_pdf_urls:
                existing.pdf_url = existing.candidate_pdf_urls[0]
            if not existing.doi and paper.doi:
                existing.doi = paper.doi
            if not existing.arxiv_id and paper.arxiv_id:
                existing.arxiv_id = paper.arxiv_id
            if not existing.venue and paper.venue:
                existing.venue = paper.venue
            existing.citation_count = max(existing.citation_count, paper.citation_count)
            if len(paper.authors) > len(existing.authors):
                existing.authors = paper.authors
        else:
            idx = len(merged)
            copy = paper.model_copy(deep=True)
            if copy.pdf_url and copy.pdf_url not in copy.candidate_pdf_urls:
                copy.candidate_pdf_urls.insert(0, copy.pdf_url)
            if copy.arxiv_id:
                ax_pdf = f"https://arxiv.org/pdf/{copy.arxiv_id}.pdf"
                if ax_pdf not in copy.candidate_pdf_urls:
                    copy.candidate_pdf_urls.append(ax_pdf)
            merged.append(copy)
            merged_norm_titles.append(norm_title)
            if paper.doi:
                seen_doi[paper.doi] = idx
            if paper.arxiv_id:
                seen_arxiv[paper.arxiv_id] = idx
            seen_title[norm_title] = idx

    if not merged:
        if return_counts:
            return [], duplicates_removed, 0, 0
        return [], duplicates_removed

    docs = [f"{p.title}. {p.abstract}" for p in merged]
    try:
        vec = TfidfVectorizer(stop_words="english", max_features=5000, ngram_range=(1, 2))
        tfidf = vec.fit_transform([query] + docs)
        sims = cosine_similarity(tfidf[0:1], tfidf[1:]).flatten()
    except Exception:
        sims = [0.2] * len(merged)

    eligible: List[PaperRecord] = []
    rejected_count = 0
    for i, paper in enumerate(merged):
        text_sim = float(sims[i])
        if filter_irrelevant and not _is_topic_relevant(paper, query, text_sim):
            rejected_count += 1
            continue
        cite_boost = min(0.16, math.log1p(paper.citation_count) / 45.0)
        has_abstract = len(paper.abstract) > 80
        abstract_boost = 0.14 if has_abstract else (-0.25 if not paper.pdf_url else 0.0)
        pdf_boost = 0.08 if (paper.pdf_url or paper.candidate_pdf_urls) else 0.0
        multi_source_boost = 0.04 * (len(paper.sources_merged) - 1)
        paper.relevance_score = round(
            text_sim + cite_boost + abstract_boost + pdf_boost + multi_source_boost, 4
        )
        eligible.append(paper)

    eligible.sort(key=lambda p: p.relevance_score, reverse=True)
    selected = eligible[:max_results]
    for idx, paper in enumerate(selected, start=1):
        paper.paper_id = f"{id_prefix}{idx}"
        if paper.doi and (not paper.url or "openalex.org" in paper.url):
            paper.url = f"https://doi.org/{paper.doi}"
        paper.metadata_sources = list(paper.sources_merged)
        paper.metadata_verified = bool(
            paper.title and paper.authors and paper.year and paper.url
        )

    if return_counts:
        return selected, duplicates_removed, rejected_count, len(eligible)
    return selected, duplicates_removed


async def verify_paper_metadata(papers: List[PaperRecord]) -> List[PaperRecord]:
    """Verify & fill missing authors, year, venue, or OA PDF links from Crossref when a DOI is present."""
    sem = asyncio.Semaphore(3)

    async def _enrich_one(paper: PaperRecord) -> None:
        if paper.metadata_verified and paper.authors and paper.abstract and paper.candidate_pdf_urls:
            return
        if not paper.doi:
            paper.metadata_verified = bool(
                paper.title and paper.authors and paper.year and paper.url
            )
            return

        async with sem:
            doi_key = paper.doi.lower().strip()
            msg = _CROSSREF_CACHE.get(doi_key)
            if msg is None:
                try:
                    async with httpx.AsyncClient(timeout=8.0) as client:
                        resp = await client.get(
                            f"https://api.crossref.org/works/{doi_key}",
                            headers={"User-Agent": "EGRAV-Research-Assistant/1.0"},
                        )
                    if resp.status_code != 200:
                        return
                    msg = resp.json().get("message") or {}
                    _CROSSREF_CACHE[doi_key] = msg
                except Exception:
                    return

        if not paper.authors:
            cr_authors = []
            for a in (msg.get("author") or [])[:10]:
                full = f"{a.get('given', '')} {a.get('family', '')}".strip()
                if full:
                    cr_authors.append(full)
            if cr_authors:
                paper.authors = cr_authors
                if "crossref" not in paper.metadata_sources:
                    paper.metadata_sources.append("crossref")

        if not paper.year:
            parts = (
                (msg.get("published-print") or {}).get("date-parts")
                or (msg.get("published-online") or {}).get("date-parts")
                or (msg.get("created") or {}).get("date-parts")
            )
            if parts and parts[0]:
                paper.year = int(parts[0][0])

        if not paper.venue:
            titles = msg.get("container-title") or []
            if titles:
                paper.venue = str(titles[0])

        if not paper.abstract and msg.get("abstract"):
            cleaned_abs = re.sub(r"<[^>]+>", " ", str(msg["abstract"]))
            paper.abstract = re.sub(r"\s+", " ", cleaned_abs).strip()

        for link in msg.get("link") or []:
            if (
                isinstance(link, dict)
                and "pdf" in str(link.get("content-type", "")).lower()
                and link.get("URL")
            ):
                pdf_link = str(link["URL"])
                if pdf_link not in paper.candidate_pdf_urls:
                    paper.candidate_pdf_urls.append(pdf_link)
                if not paper.pdf_url:
                    paper.pdf_url = pdf_link

        if paper.doi and not paper.url:
            paper.url = f"https://doi.org/{paper.doi}"

        paper.metadata_verified = bool(
            paper.title and paper.authors and paper.year and paper.url
        )

    await asyncio.gather(*[_enrich_one(p) for p in papers])
    return papers


async def discover_papers(
    queries: List[str],
    year_from: Optional[int] = None,
    per_source_limit: int = 12,
    max_results: int = 10,
    ranking_query: Optional[str] = None,
    id_prefix: str = "P",
    return_status: bool = False,
    filter_irrelevant: bool = False,
    return_detailed_status: bool = False,
):
    """Run multi-source search across OpenAlex, Semantic Scholar, and arXiv."""
    dedup_queries: List[str] = []
    seen_q: set[str] = set()
    for q in queries:
        qn = re.sub(r"\s+", " ", (q or "").strip())
        if qn and qn.lower() not in seen_q:
            seen_q.add(qn.lower())
            dedup_queries.append(qn)
    if not dedup_queries:
        dedup_queries = queries[:1]

    tasks = []
    task_sources: List[str] = []
    for q in dedup_queries:
        tasks.append(search_openalex(q, limit=per_source_limit, year_from=year_from))
        task_sources.append("openalex")
        tasks.append(search_semantic_scholar(q, limit=per_source_limit, year_from=year_from))
        task_sources.append("semantic_scholar")
        tasks.append(search_arxiv(q, limit=per_source_limit, year_from=year_from))
        task_sources.append("arxiv")

    results = await asyncio.gather(*tasks, return_exceptions=True)
    raw_papers: List[PaperRecord] = []
    source_counts: Dict[str, int] = {"openalex": 0, "semantic_scholar": 0, "arxiv": 0}
    source_statuses: Dict[str, str] = {}
    source_query_stats: Dict[str, Dict[str, Any]] = {
        src: {
            "queries_total": 0,
            "queries_succeeded": 0,
            "queries_failed": 0,
            "failed_statuses": [],
            "results_count": 0,
        }
        for src in ("openalex", "semantic_scholar", "arxiv")
    }

    for src, res in zip(task_sources, results):
        qstat = source_query_stats[src]
        qstat["queries_total"] += 1
        if isinstance(res, tuple):
            items, status = res
            for p in items:
                raw_papers.append(p)
                source_counts[p.source] = source_counts.get(p.source, 0) + 1
                qstat["results_count"] += 1
            if status == "ok":
                qstat["queries_succeeded"] += 1
            else:
                qstat["queries_failed"] += 1
                if status not in qstat["failed_statuses"]:
                    qstat["failed_statuses"].append(status)
        else:
            qstat["queries_failed"] += 1
            if "error" not in qstat["failed_statuses"]:
                qstat["failed_statuses"].append("error")

    source_detailed_status: Dict[str, Dict[str, Any]] = {}
    for src, qstat in source_query_stats.items():
        if qstat["queries_failed"] > 0:
            primary_fail = qstat["failed_statuses"][0]
            for preferred in ("http_401", "http_403", "http_429", "timeout", "network_error"):
                if preferred in qstat["failed_statuses"]:
                    primary_fail = preferred
                    break
            source_statuses[src] = primary_fail
            state_code = classify_source_state(primary_fail, qstat["results_count"])
        else:
            source_statuses[src] = "ok"
            state_code = classify_source_state("ok", qstat["results_count"])

        detail_entry: Dict[str, Any] = {
            "state": state_code,
            "legacy_status": source_statuses[src],
            "results_count": qstat["results_count"],
            "queries_total": qstat["queries_total"],
            "queries_succeeded": qstat["queries_succeeded"],
            "queries_failed": qstat["queries_failed"],
            "failed_statuses": list(qstat["failed_statuses"]),
            "partial_results": bool(qstat["queries_failed"] > 0 and qstat["results_count"] > 0),
        }
        if (
            src == "semantic_scholar"
            and _S2_LAST_RETRY_AFTER is not None
            and "http_429" in qstat["failed_statuses"]
        ):
            detail_entry["retry_after_seconds"] = _S2_LAST_RETRY_AFTER
        source_detailed_status[src] = detail_entry

    for src, st in source_statuses.items():
        dstate = source_detailed_status[src]["state"]
        if st != "ok":
            logger.warning(
                "Scholarly source degraded | source=%s state=%s status=%s count=%s failed_queries=%s/%s",
                src,
                dstate,
                st,
                source_counts.get(src, 0),
                source_detailed_status[src]["queries_failed"],
                source_detailed_status[src]["queries_total"],
            )
        else:
            logger.info(
                "Scholarly source completed | source=%s state=%s count=%s",
                src,
                dstate,
                source_counts.get(src, 0),
            )

    ranked, dupes, rejected_cnt, eligible_cnt = deduplicate_and_rank(
        raw_papers,
        query=ranking_query or queries[0],
        max_results=max_results,
        id_prefix=id_prefix,
        filter_irrelevant=filter_irrelevant,
        return_counts=True,
    )
    if return_detailed_status:
        return (
            ranked,
            len(raw_papers),
            dupes,
            source_counts,
            source_statuses,
            rejected_cnt,
            eligible_cnt,
            source_detailed_status,
        )
    if return_status:
        return (
            ranked,
            len(raw_papers),
            dupes,
            source_counts,
            source_statuses,
            rejected_cnt,
            eligible_cnt,
        )
    return ranked, len(raw_papers), dupes, source_counts
