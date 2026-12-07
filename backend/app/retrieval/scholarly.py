from __future__ import annotations

import asyncio
import math
import re
import xml.etree.ElementTree as ET
from typing import Dict, List, Optional, Tuple
from urllib.parse import quote_plus

import httpx
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from app.config import settings
from app.schemas import PaperRecord


def _normalize_title(title: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", (title or "").lower())


def _normalize_doi(doi: Optional[str]) -> Optional[str]:
    if not doi:
        return None
    cleaned = doi.strip().lower()
    cleaned = re.sub(r"^https?://(dx\.)?doi\.org/", "", cleaned)
    return cleaned or None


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


async def search_openalex(
    query: str, limit: int = 12, year_from: Optional[int] = None
) -> List[PaperRecord]:
    params: Dict[str, str] = {
        "search": query,
        "per-page": str(min(limit, 25)),
        "select": (
            "id,doi,title,publication_year,cited_by_count,authorships,"
            "primary_location,open_access,abstract_inverted_index"
        ),
    }
    if year_from:
        params["filter"] = f"from_publication_date:{year_from}-01-01"
    if settings.openalex_email:
        params["mailto"] = settings.openalex_email

    try:
        async with httpx.AsyncClient(timeout=20.0) as client:
            resp = await client.get("https://api.openalex.org/works", params=params)
            if resp.status_code != 200:
                return []
            data = resp.json()
    except Exception:
        return []

    papers: List[PaperRecord] = []
    for item in data.get("results", []):
        title = (item.get("title") or "").strip()
        if not title:
            continue
        abstract = _reconstruct_openalex_abstract(item.get("abstract_inverted_index"))
        doi = _normalize_doi(item.get("doi"))
        primary_loc = item.get("primary_location") or {}
        oa = item.get("open_access") or {}
        pdf_url = primary_loc.get("pdf_url") or oa.get("oa_url")
        landing = primary_loc.get("landing_page_url") or item.get("id") or ""
        if doi and not landing:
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
                abstract=abstract,
                source="openalex",
                sources_merged=["openalex"],
                citation_count=int(item.get("cited_by_count") or 0),
            )
        )
    return papers


async def search_semantic_scholar(
    query: str, limit: int = 12, year_from: Optional[int] = None
) -> List[PaperRecord]:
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

    try:
        async with httpx.AsyncClient(timeout=20.0) as client:
            resp = await client.get(
                "https://api.semanticscholar.org/graph/v1/paper/search",
                params=params,
                headers=headers,
            )
            if resp.status_code != 200:
                return []
            data = resp.json()
    except Exception:
        return []

    papers: List[PaperRecord] = []
    for item in data.get("data", []):
        title = (item.get("title") or "").strip()
        if not title:
            continue
        ext = item.get("externalIds") or {}
        doi = _normalize_doi(ext.get("DOI"))
        arxiv_id = ext.get("ArXiv")
        oa_pdf = item.get("openAccessPdf") or {}
        pdf_url = oa_pdf.get("url")
        if not pdf_url and arxiv_id:
            pdf_url = f"https://arxiv.org/pdf/{arxiv_id}.pdf"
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
                abstract=(item.get("abstract") or "").strip(),
                source="semantic_scholar",
                sources_merged=["semantic_scholar"],
                citation_count=int(item.get("citationCount") or 0),
            )
        )
    return papers


async def search_arxiv(
    query: str, limit: int = 12, year_from: Optional[int] = None
) -> List[PaperRecord]:
    encoded = quote_plus(query)
    url = (
        f"https://export.arxiv.org/api/query?search_query=all:{encoded}"
        f"&start=0&max_results={min(limit, 25)}&sortBy=relevance&sortOrder=descending"
    )
    try:
        async with httpx.AsyncClient(timeout=20.0) as client:
            resp = await client.get(url)
            if resp.status_code != 200:
                return []
            xml_text = resp.text
    except Exception:
        return []

    ns = {"atom": "http://www.w3.org/2005/Atom"}
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError:
        return []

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
                abstract=abstract,
                source="arxiv",
                sources_merged=["arxiv"],
                citation_count=0,
            )
        )
    return papers


def deduplicate_and_rank(
    raw_papers: List[PaperRecord],
    query: str,
    max_results: int = 10,
    id_prefix: str = "P",
) -> Tuple[List[PaperRecord], int]:
    """Merge duplicate records across OpenAlex, Semantic Scholar, and arXiv, then rank by relevance."""
    merged: List[PaperRecord] = []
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

        if match_idx is not None:
            duplicates_removed += 1
            existing = merged[match_idx]
            if paper.source not in existing.sources_merged:
                existing.sources_merged.append(paper.source)
            if len(paper.abstract) > len(existing.abstract):
                existing.abstract = paper.abstract
            if not existing.pdf_url and paper.pdf_url:
                existing.pdf_url = paper.pdf_url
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
            merged.append(paper.model_copy(deep=True))
            if paper.doi:
                seen_doi[paper.doi] = idx
            if paper.arxiv_id:
                seen_arxiv[paper.arxiv_id] = idx
            seen_title[norm_title] = idx

    if not merged:
        return [], duplicates_removed

    # Compute TF-IDF semantic relevance + metadata quality score
    docs = [f"{p.title}. {p.abstract}" for p in merged]
    try:
        vec = TfidfVectorizer(stop_words="english", max_features=5000)
        tfidf = vec.fit_transform([query] + docs)
        sims = cosine_similarity(tfidf[0:1], tfidf[1:]).flatten()
    except Exception:
        sims = [0.2] * len(merged)

    for i, paper in enumerate(merged):
        text_sim = float(sims[i])
        cite_boost = min(0.18, math.log1p(paper.citation_count) / 40.0)
        abstract_boost = 0.12 if len(paper.abstract) > 80 else 0.0
        pdf_boost = 0.06 if paper.pdf_url else 0.0
        multi_source_boost = 0.04 * (len(paper.sources_merged) - 1)
        paper.relevance_score = round(
            text_sim + cite_boost + abstract_boost + pdf_boost + multi_source_boost, 4
        )

    merged.sort(key=lambda p: p.relevance_score, reverse=True)
    selected = merged[:max_results]
    for idx, paper in enumerate(selected, start=1):
        paper.paper_id = f"{id_prefix}{idx}"

    return selected, duplicates_removed


async def discover_papers(
    queries: List[str],
    year_from: Optional[int] = None,
    per_source_limit: int = 10,
    max_results: int = 10,
    ranking_query: Optional[str] = None,
    id_prefix: str = "P",
) -> Tuple[List[PaperRecord], int, int, Dict[str, int]]:
    """Run parallel multi-source search across OpenAlex, Semantic Scholar, and arXiv."""
    tasks = []
    for q in queries:
        tasks.append(search_openalex(q, limit=per_source_limit, year_from=year_from))
        tasks.append(search_semantic_scholar(q, limit=per_source_limit, year_from=year_from))
        tasks.append(search_arxiv(q, limit=per_source_limit, year_from=year_from))

    results = await asyncio.gather(*tasks, return_exceptions=True)
    raw_papers: List[PaperRecord] = []
    source_counts: Dict[str, int] = {"openalex": 0, "semantic_scholar": 0, "arxiv": 0}
    for res in results:
        if isinstance(res, list):
            for p in res:
                raw_papers.append(p)
                source_counts[p.source] = source_counts.get(p.source, 0) + 1

    ranked, dupes = deduplicate_and_rank(
        raw_papers,
        query=ranking_query or queries[0],
        max_results=max_results,
        id_prefix=id_prefix,
    )
    return ranked, len(raw_papers), dupes, source_counts
