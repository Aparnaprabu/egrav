from __future__ import annotations

import asyncio
import logging
import os
import re
import shutil
import unicodedata
from collections import Counter
from typing import Any, Dict, List, Optional, Tuple

import httpx
import pymupdf

from app.schemas import BlockType, PaperRecord, Passage, QuoteVerification

logger = logging.getLogger("egrav.pdf_parser")

# Ordered from more specific phrases to general ones
SECTION_KEYWORDS: List[Tuple[str, str]] = [
    ("abstract", "Abstract"),
    ("introduction", "Introduction"),
    ("related work", "Related Work"),
    ("literature review", "Related Work"),
    ("background", "Background"),
    ("proposed method", "Methodology"),
    ("proposed approach", "Methodology"),
    ("methodology", "Methodology"),
    ("materials and methods", "Methodology"),
    ("methods", "Methodology"),
    ("method", "Methodology"),
    ("approach", "Methodology"),
    ("approaches", "Methodology"),
    ("architecture", "Methodology"),
    ("training criteria", "Methodology"),
    ("sequence learning", "Methodology"),
    ("dataset", "Datasets"),
    ("datasets", "Datasets"),
    ("experimental setup", "Experimental Setup"),
    ("experimental evaluation", "Experimental Results"),
    ("experimental results", "Experimental Results"),
    ("quantitative results", "Experimental Results"),
    ("qualitative results", "Experimental Results"),
    ("experiments", "Experiments"),
    ("experiment", "Experiments"),
    ("evaluation", "Experiments"),
    ("results", "Experimental Results"),
    ("result", "Experimental Results"),
    ("discussion", "Discussion"),
    ("limitations", "Limitations"),
    ("limitation", "Limitations"),
    ("future work", "Future Work"),
    ("future research", "Future Work"),
    ("conclusions and future work", "Conclusion"),
    ("conclusion and future work", "Conclusion"),
    ("conclusion", "Conclusion"),
    ("conclusions", "Conclusion"),
    ("acknowledgement", "Acknowledgements"),
    ("acknowledgements", "Acknowledgements"),
    ("acknowledgment", "Acknowledgements"),
    ("acknowledgments", "Acknowledgements"),
]

BIBLIOGRAPHY_MARKERS = ("references", "bibliography", "works cited")

_NUMBERED_HEADING_RE = re.compile(
    r"^(?:(\d+(?:\.\d+)*)\.?|([IVXLCDM]+)\.|([A-Z])\.)\s+([A-Za-z][A-Za-z0-9\s\-:&,/()+]+)$"
)
_TOP_NUMBERED_RE = re.compile(r"^(\d+|[IVXLCDM]+)\.\s+")
_FIGURE_CAPTION_RE = re.compile(r"^(?:Fig\.?|Figure)\s*\d+[a-zA-Z]?\s*[:.\-]", re.IGNORECASE)
_TABLE_CAPTION_RE = re.compile(r"^Table\s+(?:[IVXLCDM]+|\d+)[a-zA-Z]?\s*[:.\-]", re.IGNORECASE)


def _map_heading_label(heading_text: str, current_section: str, numbered: bool = False) -> str:
    clean = re.sub(r"^(?:(?:\d+(?:\.\d+)*)\.?|(?:[IVXLCDM]+)\.|(?:[A-Z])\.)\s*", "", heading_text.strip())
    clean_low = clean.lower().strip(" .:")
    for key, label in SECTION_KEYWORDS:
        if clean_low == key or clean_low.startswith(key + " "):
            return label
    if numbered:
        for key, label in SECTION_KEYWORDS:
            if re.search(rf"\b{re.escape(key)}\b", clean_low):
                return label
        if _TOP_NUMBERED_RE.match(heading_text.strip()):
            if any(tok in clean_low for tok in ("transformer", "framework", "model", "system", "algorithm")):
                return "Methodology"
            if any(tok in clean_low for tok in ("protocol", "benchmark", "corpus", "data")):
                return "Datasets"
            if any(tok in clean_low for tok in ("ablation", "comparison", "empirical", "performance")):
                return "Experimental Results"
    return current_section


def _detect_section(line: str, current_section: str) -> str:
    """Detect section headings safely from standalone heading lines without matching ordinary prose."""
    raw = line.strip()
    if not raw or len(raw) > 95 or len(raw) < 4:
        return current_section
    if _FIGURE_CAPTION_RE.match(raw) or _TABLE_CAPTION_RE.match(raw):
        return current_section
    # Reject lines that look like full sentences or inline label-colon descriptions
    if raw.endswith((",", ";")) or (":" in raw and len(raw.split()) > 6):
        return current_section
    if raw.endswith(".") and not _NUMBERED_HEADING_RE.match(raw) and len(raw.split()) > 3:
        return current_section

    m = _NUMBERED_HEADING_RE.match(raw)
    if m:
        body = m.group(4).strip()
        words = body.split()
        if len(words) <= 10 and not body[0].islower():
            return _map_heading_label(raw, current_section)

    clean_low = raw.lower().strip(" .:")
    # Unnumbered standalone headings must start uppercase, never a wrapped lowercase body word
    if raw[0].isupper():
        for key, label in SECTION_KEYWORDS:
            if clean_low == key:
                return label
    return current_section


def _is_bibliography_heading(line: str) -> bool:
    raw = line.strip()
    if not raw or len(raw) > 45:
        return False
    clean = re.sub(r"^(?:[\d\.]+|[IVXLCDM]+\.)\s*", "", raw).lower().rstrip(":.")
    return clean in BIBLIOGRAPHY_MARKERS


def _normalize_for_quote(text: str) -> str:
    """Documented normalization for mechanical quotation verification:
    1. Unicode NFKC normalization (expands ligatures such as fi/fl/ff).
    2. Smart-quote and dash normalization.
    3. Line-break de-hyphenation (e.g. 'trans- lation' -> 'translation').
    4. Whitespace collapse and lowercase case folding.
    """
    t = unicodedata.normalize("NFKC", text or "")
    t = (
        t.replace("\u201c", '"')
        .replace("\u201d", '"')
        .replace("\u2018", "'")
        .replace("\u2019", "'")
        .replace("\u2013", "-")
        .replace("\u2014", "-")
        .replace("\u00ad", "")
    )
    t = re.sub(r"([A-Za-z])-\s+([A-Za-z])", r"\1\2", t)
    t = re.sub(r"\s+", " ", t).strip().lower()
    return t


def _is_numerical_evidence_quote(norm_quote: str) -> bool:
    """Return True if a short quote contains legitimate numerical metric evidence (not a bare integer)."""
    if not norm_quote:
        return False
    if re.search(r"\d+\.\d+|\d+(?:\.\d+)?%|[<>≤≥]=?\s*\d+(?:\.\d+)?", norm_quote):
        return True
    if re.search(r"\d", norm_quote) and re.search(r"[a-z]{2,}", norm_quote) and len(norm_quote) >= 5:
        return True
    return False


def _find_quote_span(haystack: str, needle: str, boundary_check: bool = False) -> Optional[Tuple[int, int]]:
    if not needle or not haystack:
        return None
    if not boundary_check:
        pos = haystack.find(needle)
        return (pos, pos + len(needle)) if pos >= 0 else None
    prefix = r"(?<![0-9A-Za-z.])" if needle[0].isalnum() else ""
    suffix = r"(?![0-9A-Za-z.])" if needle[-1].isalnum() else ""
    m = re.search(prefix + re.escape(needle) + suffix, haystack)
    return (m.start(), m.end()) if m else None


def _extract_context_snippet(text: str, start: int, end: int, radius: int = 80) -> str:
    clean = re.sub(r"\s+", " ", text).strip()
    if len(clean) <= radius * 2 + (end - start):
        return clean
    lo = max(0, start - radius)
    hi = min(len(text), end + radius)
    snippet = re.sub(r"\s+", " ", text[lo:hi]).strip()
    if lo > 0:
        snippet = "..." + snippet
    if hi < len(text):
        snippet = snippet + "..."
    return snippet


def verify_quote_against_passages(
    quote: str,
    passages: List[Passage],
    preferred_passage_ids: Optional[List[str]] = None,
) -> QuoteVerification:
    """Mechanically verify whether a quotation is a genuine substring of the extracted source text.

    Never uses semantic similarity and never rewrites or fabricates replacements.
    Preserves short numerical metric evidence (e.g. '21.80', '94.5%') with boundary checks and context snippets.
    """
    raw_quote = (quote or "").strip()
    norm_quote = _normalize_for_quote(raw_quote)
    is_num_evidence = _is_numerical_evidence_quote(norm_quote)
    if not raw_quote or (len(norm_quote) < 6 and not is_num_evidence):
        return QuoteVerification(
            original_quote=raw_quote,
            normalized_quote=norm_quote,
            verification_status="unverified_rejected",
        )

    psg_by_id = {p.passage_id: p for p in passages}
    ordered: List[Passage] = []
    seen_ids: set[str] = set()
    for pid in preferred_passage_ids or []:
        if pid in psg_by_id and pid not in seen_ids:
            ordered.append(psg_by_id[pid])
            seen_ids.add(pid)
    for p in passages:
        if p.passage_id not in seen_ids:
            ordered.append(p)
            seen_ids.add(p.passage_id)

    use_boundary = is_num_evidence and len(norm_quote) < 10

    # 1. Exact substring check
    for p in ordered:
        span = _find_quote_span(p.text, raw_quote, boundary_check=use_boundary)
        if span is not None:
            return QuoteVerification(
                original_quote=raw_quote,
                normalized_quote=norm_quote,
                verification_status="verified_exact",
                matched_passage_id=p.passage_id,
                page_number=p.page_number,
                section=p.section,
                block_type=p.block_type,
                context_snippet=_extract_context_snippet(p.text, span[0], span[1]),
            )

    # 2. Documented normalized substring check
    if len(norm_quote) >= 10 or len(norm_quote.split()) >= 2 or is_num_evidence:
        for p in ordered:
            norm_psg = _normalize_for_quote(p.text)
            span = _find_quote_span(norm_psg, norm_quote, boundary_check=use_boundary)
            if span is not None:
                return QuoteVerification(
                    original_quote=raw_quote,
                    normalized_quote=norm_quote,
                    verification_status="verified_normalized",
                    matched_passage_id=p.passage_id,
                    page_number=p.page_number,
                    section=p.section,
                    block_type=p.block_type,
                    context_snippet=_extract_context_snippet(norm_psg, span[0], span[1]),
                )

    return QuoteVerification(
        original_quote=raw_quote,
        normalized_quote=norm_quote,
        verification_status="unverified_rejected",
    )


def chunk_text_into_passages(
    paper_id: str,
    text: str,
    default_section: str = "Abstract",
    page_number: int | None = None,
    page_end: int | None = None,
    start_idx: int = 1,
    chunk_chars: int = 850,
    block_type: BlockType = "narrative",
    extraction_source: str = "selectable_text",
) -> List[Passage]:
    text = re.sub(r"\s+", " ", (text or "")).strip()
    if not text:
        return []

    sentences = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\[(])", text)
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
                        page_end=page_end,
                        block_type=block_type,
                        extraction_source=extraction_source,  # type: ignore[arg-type]
                    )
                )
                idx += 1
            buffer = sent[: chunk_chars + 350]

    if buffer:
        passages.append(
            Passage(
                passage_id=f"{paper_id}_S{idx}",
                paper_id=paper_id,
                section=default_section,
                text=buffer,
                page_number=page_number,
                page_end=page_end,
                block_type=block_type,
                extraction_source=extraction_source,  # type: ignore[arg-type]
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


def _estimate_body_font_size(doc: pymupdf.Document, sample_pages: int = 4) -> float:
    counts: Counter[float] = Counter()
    for p_idx in range(min(len(doc), sample_pages)):
        d = doc[p_idx].get_text("dict")
        for b in d.get("blocks", []):
            if b.get("type") != 0:
                continue
            for ln in b.get("lines", []):
                for sp in ln.get("spans", []):
                    txt = (sp.get("text") or "").strip()
                    sz = round(float(sp.get("size") or 0.0), 1)
                    if txt and sz >= 6.0:
                        counts[sz] += len(txt)
    if not counts:
        return 10.0
    return counts.most_common(1)[0][0]


def _is_heading_line_layout(
    text: str,
    max_size: float,
    is_bold: bool,
    body_size: float,
    current_section: str,
) -> Optional[str]:
    """Layout + pattern-aware section heading detector."""
    raw = text.strip()
    if not raw or len(raw) > 95 or len(raw) < 4:
        return None
    if _FIGURE_CAPTION_RE.match(raw) or _TABLE_CAPTION_RE.match(raw):
        return None
    if _is_bibliography_heading(raw):
        return "References"
    if raw.endswith((",", ";")):
        return None
    if ":" in raw and len(raw.split()) > 6:
        return None

    m = _NUMBERED_HEADING_RE.match(raw)
    if m:
        body = m.group(4).strip()
        words = body.split()
        # Exclude numbered items or prose lines starting with a number unless formatted as a section title
        if len(words) <= 10 and not body[0].islower() and (is_bold or max_size >= body_size - 0.2):
            mapped = _map_heading_label(raw, current_section, numbered=True)
            if mapped != current_section or _TOP_NUMBERED_RE.match(raw):
                return mapped

    clean_low = raw.lower().strip(" .:")
    # Unnumbered standalone headings must start uppercase, never a wrapped lowercase body word
    if raw[0].isupper():
        for key, label in SECTION_KEYWORDS:
            if clean_low == key:
                return label

    # Font-emphasized standalone short heading (exclude giant page-1 title lines)
    words = raw.split()
    if (
        len(words) <= 6
        and not raw.endswith(".")
        and body_size + 0.5 <= max_size < body_size + 4.5
    ):
        mapped = _map_heading_label(raw, current_section, numbered=False)
        if mapped != current_section:
            return mapped

    return None


def _is_diagram_or_garbled_block(
    text: str,
    page_has_images: bool,
    *,
    page_num: int = 1,
    max_font_size: float = 10.0,
    body_font_size: float = 10.0,
    line_count: int = 1,
) -> bool:
    """Detect fragmented diagram/flowchart box labels or garbled OCR blocks."""
    t = re.sub(r"\s+", " ", text).strip()
    if not t:
        return False
    if _FIGURE_CAPTION_RE.match(t) or _TABLE_CAPTION_RE.match(t):
        return False
    # Never treat page-1 title/author/abstract header blocks (with real email/affiliation) as diagram OCR
    has_email = bool(re.search(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}", t))
    if page_num == 1 and (max_font_size >= body_font_size + 0.8 or has_email or "university" in t.lower()):
        return False

    # Garbled OCR detection: excessive non-alphanumeric noise
    non_ascii_garbage = len(re.findall(r"[^\w\s.,;:()\[\]%+\-/=\"'<>°±×÷≤≥α-ωΑ-Ω]", t))
    if len(t) >= 20 and non_ascii_garbage / len(t) > 0.18:
        return True

    words = t.split()
    punct_count = len(re.findall(r"[.!?]", t))

    # Tiny diagram/figure label text inside vector/raster diagrams (much smaller than body text, not a footnote)
    is_footnote = bool(re.match(r"^\d+[A-Za-z]", t)) and punct_count >= 1
    if page_has_images and max_font_size <= max(6.5, body_font_size - 2.5) and not is_footnote and punct_count == 0:
        return True

    if len(words) < 4:
        return False

    # Ignore standard equations
    if any(sym in t for sym in ("=", "∈", "∑", "∏", "≜", "≤", "≥")) and len(words) <= 18:
        return False

    avg_words_per_line = len(words) / max(1, line_count)

    # Fragmented multi-line box/flowchart labels
    if page_has_images and punct_count == 0 and line_count >= 3 and avg_words_per_line <= 4.5:
        cap_or_sym = sum(1 for w in words if w[:1].isupper() or len(w) <= 2)
        if cap_or_sym / len(words) >= 0.60:
            return True

    # Repetitive capitalized diagram labels without sentence verbs
    if page_has_images and punct_count == 0 and len(words) >= 8:
        cap_or_sym = sum(1 for w in words if w[:1].isupper() or len(w) <= 2)
        if cap_or_sym / len(words) >= 0.72:
            return True

    return False


def _order_blocks_for_columns(
    blocks: List[Dict[str, Any]],
    page_width: float,
) -> List[Dict[str, Any]]:
    """Order PyMuPDF text blocks into natural reading order, preserving multi-column flow."""
    text_blocks = [b for b in blocks if b.get("type") == 0 and b.get("lines")]
    if len(text_blocks) <= 1 or page_width <= 0:
        return sorted(text_blocks, key=lambda b: (round(b["bbox"][1], 1), round(b["bbox"][0], 1)))

    mid_x = page_width / 2.0
    left_col: List[Dict[str, Any]] = []
    right_col: List[Dict[str, Any]] = []
    wide_blocks: List[Dict[str, Any]] = []

    for b in text_blocks:
        x0, _y0, x1, _y1 = b["bbox"]
        width = x1 - x0
        if x0 < mid_x - 24 and x1 > mid_x + 24 and width > page_width * 0.48:
            wide_blocks.append(b)
        elif x0 >= mid_x - 24:
            right_col.append(b)
        else:
            left_col.append(b)

    # Single-column page if almost all blocks sit on one side or are wide
    if len(left_col) < 2 or len(right_col) < 2:
        return sorted(text_blocks, key=lambda b: (round(b["bbox"][1], 1), round(b["bbox"][0], 1)))

    # Partition vertically around wide spanning blocks (titles, abstracts, spanning figures/tables)
    wide_blocks.sort(key=lambda b: b["bbox"][1])
    ordered: List[Dict[str, Any]] = []
    y_cursor = -1e9

    for wb in wide_blocks:
        wy0, wy1 = wb["bbox"][1], wb["bbox"][3]
        band_left = sorted(
            [b for b in left_col if y_cursor <= b["bbox"][1] < wy0],
            key=lambda b: b["bbox"][1],
        )
        band_right = sorted(
            [b for b in right_col if y_cursor <= b["bbox"][1] < wy0],
            key=lambda b: b["bbox"][1],
        )
        ordered.extend(band_left)
        ordered.extend(band_right)
        ordered.append(wb)
        y_cursor = wy1

    tail_left = sorted([b for b in left_col if b["bbox"][1] >= y_cursor], key=lambda b: b["bbox"][1])
    tail_right = sorted([b for b in right_col if b["bbox"][1] >= y_cursor], key=lambda b: b["bbox"][1])
    ordered.extend(tail_left)
    ordered.extend(tail_right)
    return ordered


def _bbox_inside_any(bbox: Tuple[float, float, float, float], regions: List[Tuple[float, float, float, float]]) -> bool:
    cx = (bbox[0] + bbox[2]) / 2.0
    cy = (bbox[1] + bbox[3]) / 2.0
    for rx0, ry0, rx1, ry1 in regions:
        if rx0 - 4 <= cx <= rx1 + 4 and ry0 - 4 <= cy <= ry1 + 4:
            return True
    return False


def _extract_tables_from_page(
    page: pymupdf.Page,
    page_num: int,
    paper_id: str,
    current_section: str,
    start_idx: int,
    blocks: List[Dict[str, Any]],
    max_table_chars: int = 2200,
) -> Tuple[List[Passage], List[Tuple[float, float, float, float]], bool, int]:
    """Extract structured tables via PyMuPDF find_tables(), splitting oversized tables without silent truncation.

    Returns (passages, excluded_bboxes, had_failure, tables_extracted_count).
    """
    passages: List[Passage] = []
    excluded_bboxes: List[Tuple[float, float, float, float]] = []
    had_failure = False
    tables_count = 0

    # Collect Table captions on the page so we can attach them to extracted tables
    captions: List[Tuple[Tuple[float, float, float, float], str]] = []
    for b in blocks:
        if b.get("type") != 0:
            continue
        b_txt = " ".join(
            "".join(s.get("text", "") for s in ln.get("spans", [])).strip()
            for ln in b.get("lines", [])
        ).strip()
        if _TABLE_CAPTION_RE.match(b_txt):
            captions.append((tuple(b["bbox"]), re.sub(r"\s+", " ", b_txt)))

    try:
        finder = page.find_tables()
        tables = getattr(finder, "tables", []) or []
    except Exception:
        return [], [], bool(captions), 0

    idx = start_idx
    for tab in tables:
        try:
            rows = tab.extract() or []
        except Exception:
            had_failure = True
            continue
        cleaned_rows: List[List[str]] = []
        for row in rows:
            cells = [re.sub(r"\s+", " ", str(c or "")).strip() for c in row]
            if any(cells):
                cleaned_rows.append(cells)

        # Require >= 2 rows and >= 2 columns with meaningful content to avoid diagram-box false positives
        max_cols = max((len(r) for r in cleaned_rows), default=0)
        non_empty_cells = sum(1 for r in cleaned_rows for c in r if c)
        if len(cleaned_rows) < 2 or max_cols < 2 or non_empty_cells < 4:
            continue

        tb = tuple(tab.bbox)
        excluded_bboxes.append(tb)

        # Find nearest caption in the same horizontal column/band within ~95pt vertically
        matched_cap = ""
        matched_cap_box: Optional[Tuple[float, float, float, float]] = None
        best_dist = 95.0
        for cap_box, cap_txt in captions:
            h_overlap = min(tb[2], cap_box[2]) - max(tb[0], cap_box[0])
            if h_overlap < 20.0:
                continue
            dist = min(abs(tb[1] - cap_box[3]), abs(cap_box[1] - tb[3]))
            if dist < best_dist:
                best_dist = dist
                matched_cap = cap_txt
                matched_cap_box = cap_box
        if matched_cap_box is not None:
            excluded_bboxes.append(matched_cap_box)

        header_line = " | ".join(cleaned_rows[0])
        body_lines = [" | ".join(r) for r in cleaned_rows[1:]]
        sec_label = current_section
        if matched_cap and sec_label in {"Abstract", "Introduction", "Related Work"}:
            sec_label = "Experimental Results"

        # Reserve space for caption + part label + column header so every chunk keeps full headers & intact rows
        base_header_len = (len(matched_cap) + 18 if matched_cap else 20) + len(f"Columns: {header_line}\n")
        row_budget = max(400, max_table_chars - base_header_len)

        row_chunks: List[List[str]] = []
        cur_rows: List[str] = []
        cur_len = 0
        for rline in body_lines:
            line_cost = len(rline) + 1
            if cur_rows and cur_len + line_cost > row_budget:
                row_chunks.append(cur_rows)
                cur_rows = [rline]
                cur_len = line_cost
            else:
                cur_rows.append(rline)
                cur_len += line_cost
        if cur_rows:
            row_chunks.append(cur_rows)
        if not row_chunks:
            row_chunks = [[]]

        tables_count += 1
        total_parts = len(row_chunks)
        for part_no, rchunk in enumerate(row_chunks, start=1):
            parts: List[str] = []
            if matched_cap:
                if total_parts > 1:
                    parts.append(f"[Part {part_no}/{total_parts}] {matched_cap}")
                else:
                    parts.append(matched_cap)
            elif total_parts > 1:
                parts.append(f"[Table Part {part_no}/{total_parts}]")
            parts.append(f"Columns: {header_line}")
            parts.extend(rchunk)
            chunk_text = "\n".join(parts).strip()

            passages.append(
                Passage(
                    passage_id=f"{paper_id}_S{idx}",
                    paper_id=paper_id,
                    section=sec_label,
                    text=chunk_text,
                    page_number=page_num,
                    block_type="table",
                    extraction_source="selectable_text",
                )
            )
            idx += 1

    if captions and not passages:
        had_failure = True

    return passages, excluded_bboxes, had_failure, tables_count


def _append_diagram_ocr_passage(
    passages: List[Passage],
    paper_id: str,
    idx: int,
    section: str,
    text: str,
    page_number: int,
    extraction_source: str,
) -> int:
    """Coalesce adjacent diagram/figure OCR labels on the same page & section to avoid passage bloat."""
    cleaned = re.sub(r"\s+", " ", text).strip()
    if not cleaned:
        return idx
    if (
        passages
        and passages[-1].block_type == "diagram_ocr"
        and passages[-1].page_number == page_number
        and passages[-1].section == section
        and len(passages[-1].text) + len(cleaned) + 3 <= 900
    ):
        passages[-1].text = f"{passages[-1].text} | {cleaned}"
        return idx
    passages.append(
        Passage(
            passage_id=f"{paper_id}_S{idx}",
            paper_id=paper_id,
            section=section,
            text=cleaned,
            page_number=page_number,
            block_type="diagram_ocr",
            extraction_source=extraction_source,  # type: ignore[arg-type]
        )
    )
    return idx + 1


def parse_pdf_bytes_to_passages(
    paper_id: str,
    pdf_bytes: bytes,
    max_pages: Optional[int] = None,
    paper_title: str = "",
    return_metadata: bool = False,
) -> Any:
    """Parse complete PDF text with column order, section awareness, tables, figures, and OCR handling."""
    doc = pymupdf.open(stream=pdf_bytes, filetype="pdf")
    passages: List[Passage] = []
    extracted_authors: List[str] = []

    env_cap = int(os.getenv("EGRAV_MAX_PDF_PAGES", "0") or "0")
    effective_cap: Optional[int] = max_pages if max_pages is not None else (env_cap if env_cap > 0 else None)

    meta: Dict[str, Any] = {
        "total_pages": 0,
        "pages_processed": 0,
        "content_pages_processed": 0,
        "reference_pages_excluded": 0,
        "pages_not_processed": 0,
        "content_pages": [],
        "reference_pages": [],
        "unprocessed_pages": [],
        "references_start_page": None,
        "extraction_complete": True,
        "truncation_reason": None,
        "ocr_pages": [],
        "ocr_unavailable_pages": [],
        "tables_extracted": 0,
        "tables_failed_pages": [],
        "references_reached": False,
    }

    try:
        total_pages = doc.page_count
        meta["total_pages"] = total_pages
        if total_pages == 0:
            meta["extraction_complete"] = False
            meta["truncation_reason"] = "PDF has 0 pages"
            return ([], [], meta) if return_metadata else ([], [])

        extracted_authors = extract_authors_from_pdf(doc, paper_title=paper_title)
        body_size = _estimate_body_font_size(doc)
        has_tesseract = shutil.which("tesseract") is not None

        pages_to_read = total_pages if effective_cap is None else min(total_pages, effective_cap)
        if pages_to_read < total_pages:
            meta["extraction_complete"] = False
            meta["unprocessed_pages"] = list(range(pages_to_read + 1, total_pages + 1))
            meta["pages_not_processed"] = len(meta["unprocessed_pages"])
            meta["truncation_reason"] = (
                f"Processed {pages_to_read} of {total_pages} pages "
                f"({meta['pages_not_processed']} page(s) not processed; page cap applied)"
            )

        current_section = "Abstract"
        idx = 1

        # Accumulate narrative prose across page boundaries per section
        pending_sec: Optional[str] = None
        pending_lines: List[str] = []
        pending_start_page: Optional[int] = None
        pending_end_page: Optional[int] = None
        pending_source: str = "selectable_text"

        def flush_pending() -> None:
            nonlocal idx, pending_sec, pending_lines, pending_start_page, pending_end_page, pending_source
            if not pending_lines or not pending_sec:
                pending_sec = None
                pending_lines = []
                pending_start_page = None
                pending_end_page = None
                return
            joined = " ".join(pending_lines)
            joined = re.sub(r"([A-Za-z])-\s+([A-Za-z])", r"\1\2", joined)
            joined = re.sub(r"\s+", " ", joined).strip()
            if len(joined) >= 20:
                new_psgs = chunk_text_into_passages(
                    paper_id=paper_id,
                    text=joined,
                    default_section=pending_sec,
                    page_number=pending_start_page,
                    page_end=pending_end_page if pending_end_page != pending_start_page else None,
                    start_idx=idx,
                    block_type="narrative",
                    extraction_source=pending_source,
                )
                passages.extend(new_psgs)
                idx += len(new_psgs)
            pending_sec = None
            pending_lines = []
            pending_start_page = None
            pending_end_page = None

        in_references = False

        for page_idx in range(pages_to_read):
            page = doc[page_idx]
            page_num = page_idx + 1
            meta["pages_processed"] = page_num

            if in_references:
                # Trailing bibliography pages intentionally excluded from content passages
                meta["reference_pages"].append(page_num)
                continue

            raw_text = page.get_text("text") or ""
            page_images = page.get_images()
            page_source = "selectable_text"

            # Scanned / image-only page detection
            if len(raw_text.strip()) < 40 and len(page_images) > 0:
                if has_tesseract:
                    try:
                        tp = page.get_textpage_ocr(flags=0, full=True)
                        raw_text = page.get_text("text", textpage=tp) or ""
                        page_source = "ocr"
                        meta["ocr_pages"].append(page_num)
                        page_dict = page.get_text("dict", textpage=tp)
                    except Exception:
                        meta["ocr_unavailable_pages"].append(page_num)
                        meta["unprocessed_pages"].append(page_num)
                        meta["extraction_complete"] = False
                        continue
                else:
                    meta["ocr_unavailable_pages"].append(page_num)
                    meta["unprocessed_pages"].append(page_num)
                    meta["extraction_complete"] = False
                    continue
            else:
                page_dict = page.get_text("dict")

            blocks = page_dict.get("blocks", [])
            table_psgs, table_bboxes, table_failed, page_tables_count = _extract_tables_from_page(
                page=page,
                page_num=page_num,
                paper_id=paper_id,
                current_section=current_section,
                start_idx=idx,
                blocks=blocks,
            )
            page_had_content = False
            if table_psgs:
                flush_pending()
                for tp in table_psgs:
                    tp.passage_id = f"{paper_id}_S{idx}"
                    idx += 1
                passages.extend(table_psgs)
                meta["tables_extracted"] += page_tables_count
                page_had_content = True
            if table_failed:
                meta["tables_failed_pages"].append(page_num)

            ordered_blocks = _order_blocks_for_columns(blocks, page.rect.width)

            for b in ordered_blocks:
                if _bbox_inside_any(tuple(b["bbox"]), table_bboxes):
                    continue

                block_line_texts: List[str] = []
                caption_lines: List[str] = []

                def flush_caption_lines() -> None:
                    nonlocal idx, caption_lines, page_had_content
                    if not caption_lines:
                        return
                    cap_text = " ".join(caption_lines)
                    cap_text = re.sub(r"([A-Za-z])-\s+([A-Za-z])", r"\1\2", cap_text)
                    cap_text = re.sub(r"\s+", " ", cap_text).strip()
                    if cap_text:
                        passages.append(
                            Passage(
                                passage_id=f"{paper_id}_S{idx}",
                                paper_id=paper_id,
                                section=current_section,
                                text=cap_text,
                                page_number=page_num,
                                block_type="figure_caption",
                                extraction_source=page_source,  # type: ignore[arg-type]
                            )
                        )
                        idx += 1
                        page_had_content = True
                    caption_lines = []

                for ln in b.get("lines", []):
                    spans = ln.get("spans", [])
                    ln_txt = "".join(s.get("text", "") for s in spans).strip()
                    if not ln_txt:
                        continue

                    if page_idx >= 1 and _is_bibliography_heading(ln_txt):
                        flush_caption_lines()
                        if block_line_texts:
                            block_str = " ".join(block_line_texts)
                            if pending_sec is None:
                                pending_sec = current_section
                            if pending_start_page is None:
                                pending_start_page = page_num
                            pending_end_page = page_num
                            pending_source = page_source
                            pending_lines.append(block_str)
                            block_line_texts = []
                            page_had_content = True
                        flush_pending()
                        meta["references_reached"] = True
                        if meta["references_start_page"] is None:
                            meta["references_start_page"] = page_num
                        in_references = True
                        break

                    sizes = [float(s.get("size") or 0.0) for s in spans if (s.get("text") or "").strip()]
                    flags = [int(s.get("flags") or 0) for s in spans if (s.get("text") or "").strip()]
                    fonts = [str(s.get("font") or "") for s in spans if (s.get("text") or "").strip()]
                    max_sz = max(sizes, default=0.0)
                    is_bold = any(
                        (fl & 16) or "Bold" in fn or "Medi" in fn or "BX" in fn
                        for fl, fn in zip(flags, fonts)
                    )

                    detected = _is_heading_line_layout(ln_txt, max_sz, is_bold, body_size, current_section)
                    if detected and detected != current_section:
                        flush_caption_lines()
                        # Flush buffered narrative lines up to this heading
                        if block_line_texts:
                            block_str = " ".join(block_line_texts)
                            if pending_sec is None:
                                pending_sec = current_section
                            if pending_start_page is None:
                                pending_start_page = page_num
                            pending_end_page = page_num
                            pending_source = page_source
                            pending_lines.append(block_str)
                            block_line_texts = []
                            page_had_content = True
                        flush_pending()
                        current_section = detected
                        continue

                    if caption_lines:
                        if _FIGURE_CAPTION_RE.match(ln_txt):
                            flush_caption_lines()
                            caption_lines.append(ln_txt)
                        else:
                            caption_lines.append(ln_txt)
                        continue

                    # Separate tiny diagram/figure labels even when PyMuPDF groups them above a caption block
                    if (
                        page_images
                        and max_sz > 0
                        and max_sz <= max(6.5, body_size - 2.5)
                        and not re.fullmatch(r"\d{1,4}", ln_txt)
                        and not re.match(r"^\d+[A-Za-z]", ln_txt)
                        and not re.search(r"[.!?]$", ln_txt)
                    ):
                        if block_line_texts:
                            block_str = re.sub(r"\s+", " ", " ".join(block_line_texts)).strip()
                            if pending_sec is None:
                                pending_sec = current_section
                            if pending_start_page is None:
                                pending_start_page = page_num
                            pending_end_page = page_num
                            pending_source = page_source
                            pending_lines.append(block_str)
                            block_line_texts = []
                            page_had_content = True
                        flush_pending()
                        idx = _append_diagram_ocr_passage(
                            passages, paper_id, idx, current_section, ln_txt, page_num, page_source
                        )
                        page_had_content = True
                        continue

                    if _FIGURE_CAPTION_RE.match(ln_txt):
                        if block_line_texts:
                            block_str = re.sub(r"\s+", " ", " ".join(block_line_texts)).strip()
                            if _is_diagram_or_garbled_block(
                                block_str,
                                page_has_images=bool(page_images),
                                page_num=page_num,
                                max_font_size=body_size,
                                body_font_size=body_size,
                                line_count=len(block_line_texts),
                            ):
                                flush_pending()
                                idx = _append_diagram_ocr_passage(
                                    passages, paper_id, idx, current_section, block_str, page_num, page_source
                                )
                                page_had_content = True
                            else:
                                if pending_sec is None:
                                    pending_sec = current_section
                                if pending_start_page is None:
                                    pending_start_page = page_num
                                pending_end_page = page_num
                                pending_source = page_source
                                pending_lines.append(block_str)
                                page_had_content = True
                            block_line_texts = []
                        flush_pending()
                        caption_lines.append(ln_txt)
                        continue

                    block_line_texts.append(ln_txt)

                flush_caption_lines()
                if in_references:
                    break

                if not block_line_texts:
                    continue

                block_text = re.sub(r"\s+", " ", " ".join(block_line_texts)).strip()
                if not block_text:
                    continue

                # Separate figure captions
                if _FIGURE_CAPTION_RE.match(block_text):
                    flush_pending()
                    passages.append(
                        Passage(
                            passage_id=f"{paper_id}_S{idx}",
                            paper_id=paper_id,
                            section=current_section,
                            text=block_text,
                            page_number=page_num,
                            block_type="figure_caption",
                            extraction_source=page_source,  # type: ignore[arg-type]
                        )
                    )
                    idx += 1
                    page_had_content = True
                    continue

                # Separate diagram labels or garbled OCR blocks
                block_sizes = [
                    float(s.get("size") or 0.0)
                    for ln in b.get("lines", [])
                    for s in ln.get("spans", [])
                    if (s.get("text") or "").strip()
                ]
                if _is_diagram_or_garbled_block(
                    block_text,
                    page_has_images=bool(page_images),
                    page_num=page_num,
                    max_font_size=max(block_sizes, default=body_size),
                    body_font_size=body_size,
                    line_count=len(b.get("lines", [])),
                ):
                    flush_pending()
                    diag_src = "ocr" if page_source == "ocr" else page_source
                    idx = _append_diagram_ocr_passage(
                        passages, paper_id, idx, current_section, block_text, page_num, diag_src
                    )
                    page_had_content = True
                    continue

                # Buffer normal narrative block
                if pending_sec != current_section and pending_lines:
                    flush_pending()
                if pending_sec is None:
                    pending_sec = current_section
                if pending_start_page is None:
                    pending_start_page = page_num
                pending_end_page = page_num
                pending_source = page_source
                pending_lines.append(block_text)
                page_had_content = True

                # Flush at complete sentence paragraph boundary so page-spanning paragraphs merge cleanly
                if len(" ".join(pending_lines)) >= 650 and block_text.endswith((".", "!", "?")):
                    flush_pending()

            if in_references and not page_had_content:
                meta["reference_pages"].append(page_num)
            elif page_had_content or not in_references:
                meta["content_pages"].append(page_num)

        flush_pending()
        meta["content_pages_processed"] = len(meta["content_pages"])
        meta["reference_pages_excluded"] = len(meta["reference_pages"])
        meta["pages_not_processed"] = len(meta["unprocessed_pages"])
        if meta["ocr_unavailable_pages"]:
            reason = f"Scanned page(s) {meta['ocr_unavailable_pages']} require OCR (Tesseract unavailable)"
            meta["truncation_reason"] = (
                f"{meta['truncation_reason']}; {reason}" if meta["truncation_reason"] else reason
            )
    finally:
        doc.close()

    return (passages, extracted_authors, meta) if return_metadata else (passages, extracted_authors)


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
        async with httpx.AsyncClient(timeout=20.0, follow_redirects=True) as client:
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
    if len(resp.content) <= 5_000 or len(resp.content) >= 25_000_000:
        return None, f"PDF size out of valid bounds ({len(resp.content)} bytes)"
    return resp.content, "ok"


async def enrich_paper_passages(
    papers: List[PaperRecord],
    fetch_pdfs: bool = True,
    max_pdf_papers: int = 6,
) -> List[PaperRecord]:
    """Fetch open-access PDFs with alternative URL fallbacks, validate PDFs, and build full passages."""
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
                        passages, pdf_authors, meta = await asyncio.to_thread(
                            parse_pdf_bytes_to_passages,
                            paper.paper_id,
                            pdf_bytes,
                            None,
                            paper.title,
                            True,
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

                    paper.total_pages = meta.get("total_pages")
                    paper.pages_processed = meta.get("pages_processed")
                    paper.content_pages_processed = meta.get("content_pages_processed")
                    paper.reference_pages_excluded = meta.get("reference_pages_excluded")
                    paper.pages_not_processed = meta.get("pages_not_processed")
                    paper.references_start_page = meta.get("references_start_page")
                    paper.extraction_complete = meta.get("extraction_complete", True)
                    paper.truncation_reason = meta.get("truncation_reason")

                    narrative_or_table = [
                        psg for psg in passages if psg.block_type in {"narrative", "table", "figure_caption"}
                    ]
                    if (
                        len(narrative_or_table) >= 6
                        or (
                            len(narrative_or_table) >= 3
                            and len({psg.section for psg in narrative_or_table}) >= 2
                        )
                    ) and meta.get("extraction_complete", True):
                        paper.pdf_url = pdf_url
                        paper.passages = passages
                        paper.access_type = "full_text_pdf"
                        paper.full_text_failure_reason = meta.get("truncation_reason")
                        return
                    if len(passages) >= 1:
                        paper.pdf_url = pdf_url
                        paper.passages = passages
                        paper.access_type = "partial_text"
                        paper.full_text_failure_reason = (
                            meta.get("truncation_reason")
                            or "Partial PDF text extracted (<6 passages or incomplete pages)."
                        )
                        return
                    if meta.get("ocr_unavailable_pages"):
                        failure_reasons.append(
                            f"Scanned PDF ({len(meta['ocr_unavailable_pages'])} image-only page(s); Tesseract OCR unavailable)"
                        )
                    else:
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
                block_type="narrative",
                extraction_source="abstract",
            )
            if base_text
            else []
        )
        paper.access_type = "abstract_only"
        paper.extraction_complete = False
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
