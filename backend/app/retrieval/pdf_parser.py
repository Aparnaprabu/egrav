from __future__ import annotations

import asyncio
import re
from typing import List, Tuple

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
    ("experiment", "Experiments"),
    ("evaluation", "Experiments"),
    ("dataset", "Datasets"),
    ("result", "Results"),
    ("discussion", "Discussion"),
    ("limitation", "Limitations"),
    ("future work", "Future Work"),
    ("conclusion", "Conclusion"),
]


def _detect_section(line: str, current_section: str) -> str:
    clean = re.sub(r"^[\d\.\s]+", "", line.strip()).lower()
    if len(clean) > 60 or len(clean) < 4:
        return current_section
    for key, label in SECTION_HEADINGS:
        if clean.startswith(key) or clean == key:
            return label
    return current_section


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


def parse_pdf_bytes_to_passages(
    paper_id: str, pdf_bytes: bytes, max_pages: int = 12
) -> List[Passage]:
    doc = pymupdf.open(stream=pdf_bytes, filetype="pdf")
    passages: List[Passage] = []
    current_section = "Abstract"
    idx = 1

    try:
        for page_idx in range(min(len(doc), max_pages)):
            page = doc[page_idx]
            raw_text = page.get_text("text") or ""
            lines = [ln.strip() for ln in raw_text.splitlines() if ln.strip()]
            section_blocks: List[Tuple[str, List[str]]] = []

            for ln in lines:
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
                # Stop after References to avoid noisy bibliography chunks
                if "references" in sec_text[:40].lower() and page_idx >= 3:
                    return passages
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

    return passages


async def enrich_paper_passages(
    papers: List[PaperRecord],
    fetch_pdfs: bool = True,
    max_pdf_papers: int = 6,
) -> List[PaperRecord]:
    """Fetch open-access PDFs where available (via PyMuPDF) and build evidence passages."""
    semaphore = asyncio.Semaphore(3)
    pdf_budget = max_pdf_papers if fetch_pdfs else 0

    async def process_one(paper: PaperRecord, allow_pdf: bool) -> None:
        if allow_pdf and paper.pdf_url:
            async with semaphore:
                try:
                    async with httpx.AsyncClient(
                        timeout=15.0, follow_redirects=True
                    ) as client:
                        resp = await client.get(
                            paper.pdf_url,
                            headers={"User-Agent": "EGRAV-Research-Assistant/1.0"},
                        )
                        content_type = resp.headers.get("content-type", "").lower()
                        if (
                            resp.status_code == 200
                            and len(resp.content) > 5_000
                            and len(resp.content) < 12_000_000
                            and ("pdf" in content_type or resp.content[:4] == b"%PDF")
                        ):
                            passages = await asyncio.to_thread(
                                parse_pdf_bytes_to_passages, paper.paper_id, resp.content
                            )
                            if len(passages) >= 3:
                                paper.passages = passages[:45]
                                paper.access_type = "full_text_pdf"
                                return
                except Exception:
                    pass

        # Fallback: chunk abstract (and title context) into grounded passages
        base_text = paper.abstract or paper.title
        paper.passages = chunk_text_into_passages(
            paper_id=paper.paper_id,
            text=base_text,
            default_section="Abstract",
            page_number=None,
            start_idx=1,
            chunk_chars=650,
        )
        paper.access_type = "abstract_only"

    tasks = []
    pdf_used = 0
    for p in papers:
        can_pdf = bool(p.pdf_url) and pdf_used < pdf_budget
        if can_pdf:
            pdf_used += 1
        tasks.append(process_one(p, can_pdf))

    await asyncio.gather(*tasks)
    return papers
