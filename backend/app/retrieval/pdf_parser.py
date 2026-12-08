from __future__ import annotations

import asyncio
import re
from typing import List, Optional, Tuple

import pymupdf
import httpx

from app.schemas import PaperRecord, Passage


SECTION_HEADINGS = [
    ("abstract", "Abstract"),
    ("introduction", "Introduction"),
    ("related work", "Related Work"),
    ("background", "Related Work"),
    ("literature review", "Related Work"),
    ("method", "Methodology"),
    ("methodology", "Methodology"),
    ("proposed", "Methodology"),
    ("architecture", "Methodology"),
    ("dataset", "Datasets"),
    ("experimental results", "Experimental Results"),
    ("experiment", "Experiments"),
    ("evaluation", "Experiments"),
    ("result", "Experimental Results"),
    ("discussion", "Discussion"),
    ("limitation", "Limitations"),
    ("future work", "Future Work"),
    ("future research", "Future Work"),
    ("conclusion", "Conclusion"),
]

BIBLIOGRAPHY_MARKERS = ("references", "bibliography", "works cited")


def _detect_section(line: str, current_section: str) -> str:
    clean = re.sub(r"^[\d\.\s]+", "", line.strip()).lower()
    if len(clean) > 60 or len(clean) < 4:
        return current_section
    for key, label in SECTION_HEADINGS:
        if clean.startswith(key) or clean == key:
            return label
    return current_section


def _is_bibliography_heading(line: str) -> bool:
    clean = re.sub(r"^[\d\.\s]+", "", line.strip()).lower().rstrip(":")
    return clean in BIBLIOGRAPHY_MARKERS or (
        len(clean) <= 25 and any(clean.startswith(m) for m in BIBLIOGRAPHY_MARKERS)
    )


def chunk_text_into_passages(
    paper_id: str,
    text: str,
    default_section: str = "Abstract",
    page_number: int | None = None,
    start_idx: int = 1,
    chunk_chars: int = 850,
) -> List[Passage]:
    text = re.sub(r"\s+", " ", (text or "")).strip()
    if not text:
        return []

    sentences = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9])", text)
    passages: List[Passage] = []
    buffer = ""
    idx = start_idx

    for sent in sentences:
        sent = sent.strip()
        if not sent:
            continue
        if len(buffer) + len(sent) + 1 <= chunk_chars:
            buffer = f"{buffer} {sent}".strip()
        else:
            if buffer:
                passages.append(
                    Passage(
                        passage_id=f"{paper_id}_S{idx}",
                        paper_id=paper_id,
                        section=default_section,
                        text=buffer,
                        page_number=page_number,
                    )
                )
                idx += 1
            buffer = sent[: chunk_chars + 250]

    if buffer:
        passages.append(
            Passage(
                passage_id=f"{paper_id}_S{idx}",
                paper_id=paper_id,
                section=default_section,
                text=buffer,
                page_number=page_number,
            )
        )

    return passages


def _clean_author_candidate(line: str) -> List[str]:
    """Extract clean author name(s) from a PDF page-1 header line."""
    cleaned = re.sub(r"\*\s*\d+", "", line)
    cleaned = re.sub(r"\[\d+\]", "", cleaned)
    cleaned = re.sub(r"(?<=[a-zA-Z])\d+(?=(\s|,|$))", "", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip(" ,;*·|")
    if not cleaned:
        return []

    lower = cleaned.lower()
    noise_tokens = (
        "abstract", "introduction", "department", "college", "university",
        "institute", "school of", "faculty", "journal", "volume", "issue",
        "issn", "impact factor", "www.", "http", "doi:", "@", "india", "usa",
        "china", "uk", "email", "correspond", "peer-reviewed", "refereed",
        "international", "research", "technology", "engineering", "science",
        "page ", "keywords", "received", "accepted", "published",
    )
    if any(tok in lower for tok in noise_tokens):
        return []

    parts = re.split(r"\s*,\s*|\s+and\s+", cleaned)
    authors: List[str] = []
    for part in parts:
        part = part.strip(" .,*1234567890")
        words = part.split()
        if (
            2 <= len(words) <= 5
            and not part.isupper()
            and all(re.match(r"^[A-Za-zÀ-ÖØ-öø-ÿ.\-']+$", w) for w in words)
        ):
            authors.append(part)
    return authors


def extract_authors_from_pdf(doc: pymupdf.Document, paper_title: str = "") -> List[str]:
    """Extract author names from PDF metadata or page 1 header block."""
    meta_author = (doc.metadata or {}).get("author", "").strip()
    junk_meta = {"admin", "user", "author", "unknown", "irjmets", "editor", "latex", "microsoft"}
    if meta_author and meta_author.lower() not in junk_meta and len(meta_author) > 3:
        parsed_meta = _clean_author_candidate(meta_author)
        if parsed_meta:
            return parsed_meta

    if len(doc) == 0:
        return []

    page1 = doc[0].get_text("text") or ""
    lines = [ln.strip() for ln in page1.splitlines() if ln.strip()]

    header_lines: List[str] = []
    norm_title = re.sub(r"[^a-z0-9]+", "", paper_title.lower())
    for ln in lines[:30]:
        low = ln.lower()
        if low.startswith("abstract") or low.startswith("1. introduction") or low == "introduction":
            break
        if norm_title and re.sub(r"[^a-z0-9]+", "", low) == norm_title:
            continue
        header_lines.append(ln)

    extracted: List[str] = []
    for ln in header_lines:
        if "DOI:" in ln:
            ln = ln.split("DOI:")[0]
        if paper_title and paper_title.lower() in ln.lower():
            idx = ln.lower().find(paper_title.lower())
            ln = ln[idx + len(paper_title) :]
        for candidate in _clean_author_candidate(ln):
            if candidate not in extracted:
                extracted.append(candidate)

    return extracted[:10]


def parse_pdf_bytes_to_passages(
    paper_id: str, pdf_bytes: bytes, max_pages: int = 12, paper_title: str = ""
) -> Tuple[List[Passage], List[str]]:
    doc = pymupdf.open(stream=pdf_bytes, filetype="pdf")
    passages: List[Passage] = []
    extracted_authors: List[str] = []
    current_section = "Abstract"
    idx = 1

    try:
        if doc.page_count == 0:
            return [], []
        extracted_authors = extract_authors_from_pdf(doc, paper_title=paper_title)
        for page_idx in range(min(len(doc), max_pages)):
            page = doc[page_idx]
            raw_text = page.get_text("text") or ""
            lines = [ln.strip() for ln in raw_text.splitlines() if ln.strip()]
            section_blocks: List[Tuple[str, List[str]]] = []

            for ln in lines:
                if page_idx >= 1 and _is_bibliography_heading(ln):
                    # Flush current section and stop before bibliography/references
                    for sec_name, sec_lines in section_blocks:
                        sec_text = " ".join(sec_lines)
                        if len(sec_text) >= 60:
                            new_psgs = chunk_text_into_passages(
                                paper_id=paper_id,
                                text=sec_text,
                                default_section=sec_name,
                                page_number=page_idx + 1,
                                start_idx=idx,
                            )
                            passages.extend(new_psgs)
                            idx += len(new_psgs)
                    return passages, extracted_authors

                detected = _detect_section(ln, current_section)
                if detected != current_section:
                    current_section = detected
                    section_blocks.append((current_section, []))
                else:
                    if not section_blocks:
                        section_blocks.append((current_section, []))
                    section_blocks[-1][1].append(ln)

            for sec_name, sec_lines in section_blocks:
                sec_text = " ".join(sec_lines)
                if len(sec_text) < 60:
                    continue
                new_passages = chunk_text_into_passages(
                    paper_id=paper_id,
                    text=sec_text,
                    default_section=sec_name,
                    page_number=page_idx + 1,
                    start_idx=idx,
                )
                passages.extend(new_passages)
                idx += len(new_passages)
    finally:
        doc.close()

    return passages, extracted_authors


def _collect_candidate_pdf_urls(paper: PaperRecord) -> List[str]:
    urls: List[str] = []
    for u in ([paper.pdf_url] if paper.pdf_url else []) + list(paper.candidate_pdf_urls):
        if u and u not in urls:
            urls.append(u)
    if paper.arxiv_id:
        ax = f"https://arxiv.org/pdf/{paper.arxiv_id}.pdf"
        if ax not in urls:
            urls.append(ax)
    return urls


async def _try_download_pdf(url: str) -> Tuple[Optional[bytes], str]:
    try:
        async with httpx.AsyncClient(timeout=15.0, follow_redirects=True) as client:
            resp = await client.get(
                url,
                headers={
                    "User-Agent": "EGRAV-Research-Assistant/1.0",
                    "Accept": "application/pdf,*/*;q=0.8",
                },
            )
    except httpx.TimeoutException:
        return None, f"Timeout fetching {url}"
    except Exception:
        return None, f"Network error fetching {url}"

    if resp.status_code in {401, 403}:
        return None, f"Access denied / paywalled (HTTP {resp.status_code})"
    if resp.status_code >= 400:
        return None, f"HTTP {resp.status_code} from PDF URL"

    content_type = resp.headers.get("content-type", "").lower()
    is_pdf = "pdf" in content_type or resp.content[:4] == b"%PDF"
    if not is_pdf:
        return None, f"Returned non-PDF content ({content_type or 'unknown'})"
    if len(resp.content) <= 5_000 or len(resp.content) >= 12_000_000:
        return None, f"PDF size out of valid bounds ({len(resp.content)} bytes)"
    return resp.content, "ok"


async def enrich_paper_passages(
    papers: List[PaperRecord],
    fetch_pdfs: bool = True,
    max_pdf_papers: int = 6,
) -> List[PaperRecord]:
    """Fetch open-access PDFs with alternative URL fallbacks, validate PDFs, and build passages."""
    semaphore = asyncio.Semaphore(3)
    pdf_budget = max_pdf_papers if fetch_pdfs else 0

    async def process_one(paper: PaperRecord, allow_pdf: bool) -> None:
        candidate_urls = _collect_candidate_pdf_urls(paper)
        failure_reasons: List[str] = []

        if allow_pdf and candidate_urls:
            async with semaphore:
                for pdf_url in candidate_urls:
                    pdf_bytes, reason = await _try_download_pdf(pdf_url)
                    if not pdf_bytes:
                        failure_reasons.append(reason)
                        continue
                    try:
                        passages, pdf_authors = await asyncio.to_thread(
                            parse_pdf_bytes_to_passages,
                            paper.paper_id,
                            pdf_bytes,
                            12,
                            paper.title,
                        )
                    except Exception:
                        failure_reasons.append(f"Corrupt or unreadable PDF at {pdf_url}")
                        continue

                    if not paper.authors and pdf_authors:
                        paper.authors = pdf_authors
                        if "pdf_page1" not in paper.metadata_sources:
                            paper.metadata_sources.append("pdf_page1")
                        paper.metadata_verified = bool(
                            paper.title and paper.authors and paper.url
                        )

                    if len(passages) >= 6 or (
                        len(passages) >= 3
                        and len({psg.section for psg in passages}) >= 2
                    ):
                        paper.pdf_url = pdf_url
                        paper.passages = passages[:45]
                        paper.access_type = "full_text_pdf"
                        paper.full_text_failure_reason = None
                        return
                    if len(passages) >= 1:
                        paper.pdf_url = pdf_url
                        paper.passages = passages[:45]
                        paper.access_type = "partial_text"
                        paper.full_text_failure_reason = (
                            "Partial PDF text extracted (<6 passages or limited sections)."
                        )
                        return
                    failure_reasons.append(f"Parsed 0 readable passages from {pdf_url}")
        elif not fetch_pdfs:
            failure_reasons.append("PDF fetching disabled in request settings")
        elif not candidate_urls:
            failure_reasons.append("No open-access PDF URL found in OpenAlex, Semantic Scholar, arXiv, or Crossref")

        base_text = paper.abstract.strip()
        paper.passages = (
            chunk_text_into_passages(
                paper_id=paper.paper_id,
                text=base_text,
                default_section="Abstract",
                page_number=None,
                start_idx=1,
                chunk_chars=650,
            )
            if base_text
            else []
        )
        paper.access_type = "abstract_only"
        paper.full_text_failure_reason = "; ".join(failure_reasons[:2]) if failure_reasons else "Full text unavailable"

    tasks = []
    pdf_used = 0
    for p in papers:
        has_urls = bool(_collect_candidate_pdf_urls(p))
        can_pdf = has_urls and pdf_used < pdf_budget
        if can_pdf:
            pdf_used += 1
        tasks.append(process_one(p, can_pdf))

    await asyncio.gather(*tasks)
    return papers
