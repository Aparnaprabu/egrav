from __future__ import annotations

import sqlite3
from pathlib import Path

import pymupdf
import pytest

from app.agents.analysis import _build_paper_batches, _format_paper_passages, run_analysis_agent
from app.llm.client import LLMClient
from app.retrieval.pdf_parser import (
    parse_pdf_bytes_to_passages,
    verify_quote_against_passages,
)
from app.schemas import EGRAVReport, LLMConfig, PaperRecord, Passage


def _make_long_16_page_pdf() -> bytes:
    doc = pymupdf.open()
    for pno in range(1, 17):
        page = doc.new_page()
        if pno == 1:
            page.insert_text(
                (72, 72),
                "Abstract\n"
                "We study multilingual transformers for low-resource translation tasks.\n"
                "1. Introduction\n"
                "Low-resource machine translation suffers from scarce parallel corpora.\n",
                fontsize=11,
            )
        elif pno < 14:
            page.insert_text(
                (72, 72),
                f"3. Methodology (Page {pno})\n"
                f"On page {pno}, our encoder applies layer normalization and shared subword embeddings across domains.\n",
                fontsize=11,
            )
        elif pno == 14:
            page.insert_text(
                (72, 72),
                "5. Experimental Results\n"
                "Our model achieves 31.4 BLEU and 12.8 WER on the held-out test benchmark, outperforming LSTM baselines.\n",
                fontsize=11,
            )
        elif pno == 15:
            page.insert_text(
                (72, 72),
                "6. Limitations and Future Work\n"
                "Performance degrades on noisy domain shifts and code-switched inputs.\n",
                fontsize=11,
            )
        else:
            page.insert_text(
                (72, 72),
                "References\n"
                "[1] Previous Benchmark et al., 2020.\n",
                fontsize=11,
            )
    data = doc.tobytes()
    doc.close()
    return data


def test_long_pdf_exceeding_12_pages_not_truncated_and_cap_disclosed(monkeypatch):
    pdf_bytes = _make_long_16_page_pdf()
    psgs, _authors, meta = parse_pdf_bytes_to_passages("P1", pdf_bytes, return_metadata=True)
    assert meta["total_pages"] == 16
    assert meta["pages_processed"] == 16
    assert meta["content_pages_processed"] == 15
    assert meta["reference_pages_excluded"] == 1
    assert meta["pages_not_processed"] == 0
    assert meta["extraction_complete"] is True
    assert any(p.page_number == 14 and "31.4 BLEU" in p.text for p in psgs)
    assert any(p.page_number == 15 and "code-switched" in p.text for p in psgs)
    assert all("Previous Benchmark" not in p.text for p in psgs)

    # Configurable safety cap must explicitly disclose incomplete coverage
    monkeypatch.setenv("EGRAV_MAX_PDF_PAGES", "10")
    psgs_cap, _a2, meta_cap = parse_pdf_bytes_to_passages("P1", pdf_bytes, return_metadata=True)
    assert meta_cap["total_pages"] == 16
    assert meta_cap["pages_processed"] == 10
    assert meta_cap["content_pages_processed"] == 10
    assert meta_cap["pages_not_processed"] == 6
    assert meta_cap["extraction_complete"] is False
    assert "10 of 16" in (meta_cap["truncation_reason"] or "")
    assert all((p.page_number or 0) <= 10 for p in psgs_cap)


def test_multicolumn_reading_order_and_page_boundary_paragraph():
    doc = pymupdf.open()
    p1 = doc.new_page(width=600, height=800)
    # Left column blocks (x ~ 50)
    p1.insert_text((50, 80), "I. INTRODUCTION\nLeft column paragraph one starts here cleanly.", fontsize=10)
    p1.insert_text((50, 200), "Left column paragraph two explains the encoder design in detail.", fontsize=10)
    # Right column blocks (x ~ 320)
    p1.insert_text((320, 80), "II. RELATED WORK\nRight column paragraph discusses prior work.", fontsize=10)
    p1.insert_text((320, 200), "Continuing sentence across page boundary without final period", fontsize=10)

    p2 = doc.new_page(width=600, height=800)
    p2.insert_text((50, 80), "and concludes cleanly on page two with experimental details.", fontsize=10)
    p2.insert_text((50, 180), "VI. EXPERIMENTAL EVALUATION\nThe test accuracy reaches 94.5%.", fontsize=10)

    pdf_bytes = doc.tobytes()
    doc.close()

    psgs, _a, _m = parse_pdf_bytes_to_passages("P1", pdf_bytes, return_metadata=True)
    joined_all = " ".join(p.text for p in psgs)
    # Left column must precede right column
    assert joined_all.find("Left column paragraph two") < joined_all.find("Right column paragraph")
    # Page-boundary continuation merged
    assert "without final period and concludes cleanly on page two" in joined_all
    assert any(p.section == "Experimental Results" and "94.5%" in p.text for p in psgs)


def test_table_figure_caption_diagram_and_prose_heading_guard():
    doc = pymupdf.open()
    page = doc.new_page(width=600, height=800)
    page.insert_text((50, 60), "1. Introduction", fontsize=12)
    page.insert_text(
        (50, 90),
        "conclusions about prior models are discussed later.\n"
        "approach differences matter in evaluation.",
        fontsize=10,
    )
    # Draw a real 3x3 bordered table so PyMuPDF find_tables() detects it
    x0, y0, col_w, row_h = 50, 160, 120, 25
    for r in range(4):
        page.draw_line((x0, y0 + r * row_h), (x0 + 3 * col_w, y0 + r * row_h))
    for c in range(4):
        page.draw_line((x0 + c * col_w, y0), (x0 + c * col_w, y0 + 3 * row_h))
    page.insert_text((50, 148), "Table 1: Benchmark F1 and WER Comparison", fontsize=10)
    headers = ["Model", "Dataset", "F1"]
    row1 = ["Transformer", "PHOENIX14T", "89.4"]
    row2 = ["BiLSTM", "PHOENIX14T", "81.2"]
    for ci, h in enumerate(headers):
        page.insert_text((x0 + ci * col_w + 8, y0 + 17), h, fontsize=9)
    for ci, v in enumerate(row1):
        page.insert_text((x0 + ci * col_w + 8, y0 + row_h + 17), v, fontsize=9)
    for ci, v in enumerate(row2):
        page.insert_text((x0 + ci * col_w + 8, y0 + 2 * row_h + 17), v, fontsize=9)

    # Embedded tiny image + diagram box labels + Figure caption
    pix = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 20, 20), False)
    pix.clear_with(200)
    page.insert_image(pymupdf.Rect(50, 290, 150, 340), pixmap=pix)
    page.insert_text((50, 360), "Encoder", fontsize=5.5)
    page.insert_text((110, 360), "Decoder", fontsize=5.5)
    page.insert_text((50, 380), "Figure 1: Overview of the model pipeline.", fontsize=10)

    pdf_bytes = doc.tobytes()
    doc.close()

    psgs, _a, meta = parse_pdf_bytes_to_passages("P1", pdf_bytes, return_metadata=True)
    assert meta["tables_extracted"] == 1
    table_psgs = [p for p in psgs if p.block_type == "table"]
    assert len(table_psgs) == 1
    assert "Table 1:" in table_psgs[0].text
    assert "89.4" in table_psgs[0].text
    assert any(p.block_type == "figure_caption" and "Figure 1:" in p.text for p in psgs)
    assert any(p.block_type == "diagram_ocr" and "Encoder" in p.text and "Decoder" in p.text for p in psgs)
    # Wrapped prose lines starting with 'conclusions' or 'approach' must NOT switch section
    assert all(p.section != "Conclusion" for p in psgs)
    assert all(p.section != "Methodology" for p in psgs)

    from app.retrieval.pdf_parser import _detect_section

    assert _detect_section("conclusions about prior models", "Introduction") == "Introduction"
    assert _detect_section("approach differences matter", "Introduction") == "Introduction"


def test_scanned_image_only_pdf_and_garbled_ocr_and_corrupt_pdf(monkeypatch):
    doc = pymupdf.open()
    page = doc.new_page()
    pix = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 40, 40), False)
    pix.clear_with(128)
    page.insert_image(pymupdf.Rect(50, 50, 300, 300), pixmap=pix)
    scanned_bytes = doc.tobytes()
    doc.close()

    # 1. Tesseract unavailable -> no crash, marks incomplete extraction
    monkeypatch.setattr("shutil.which", lambda _cmd: None)
    psgs_no_ocr, _a, meta_no_ocr = parse_pdf_bytes_to_passages("P1", scanned_bytes, return_metadata=True)
    assert psgs_no_ocr == []
    assert meta_no_ocr["extraction_complete"] is False
    assert meta_no_ocr["ocr_unavailable_pages"] == [1]
    assert "Tesseract unavailable" in (meta_no_ocr["truncation_reason"] or "")

    # 2. Garbled OCR text detection
    from app.retrieval.pdf_parser import _is_diagram_or_garbled_block

    assert _is_diagram_or_garbled_block("@@@ ### $$$ %%% ^^^ &&& *** ~~~ ```", page_has_images=True) is True

    # 3. Corrupt PDF raises cleanly in parser and is caught by enrich_paper_passages
    with pytest.raises(Exception):
        parse_pdf_bytes_to_passages("P1", b"%PDF-corrupt-bytes")


def test_mechanical_quotation_verification():
    psgs = [
        Passage(
            passage_id="P1_S1",
            paper_id="P1",
            section="Experimental Results",
            text="Our transformer model achieves 21.80 BLEU-4 on PHOENIX14T test set. Sign language trans- lation is evaluated.",
            page_number=7,
            block_type="narrative",
        ),
        Passage(
            passage_id="P1_S2",
            paper_id="P1",
            section="Methodology",
            text="Classiﬁcation accuracy improves with CTC supervision.",
            page_number=4,
            block_type="narrative",
        ),
    ]

    v_exact = verify_quote_against_passages("21.80 BLEU-4 on PHOENIX14T test set", psgs, ["P1_S1"])
    assert v_exact.verification_status == "verified_exact"
    assert v_exact.matched_passage_id == "P1_S1"
    assert v_exact.page_number == 7

    # Normalized: ligature fi + de-hyphenated 'translation' + case folding
    v_norm1 = verify_quote_against_passages("sign language translation is evaluated", psgs)
    assert v_norm1.verification_status == "verified_normalized"
    assert v_norm1.matched_passage_id == "P1_S1"

    v_norm2 = verify_quote_against_passages("Classification accuracy improves with CTC", psgs)
    assert v_norm2.verification_status == "verified_normalized"
    assert v_norm2.matched_passage_id == "P1_S2"

    # Unverified: fabricated or altered quote must be rejected, never semantically matched
    v_rej = verify_quote_against_passages(
        "Our model achieved 99.9% accuracy on ImageNet dataset", psgs
    )
    assert v_rej.verification_status == "unverified_rejected"
    assert v_rej.matched_passage_id is None

    # Legitimate short numerical evidence must NOT be rejected merely for length, and must keep context & provenance
    v_num = verify_quote_against_passages("21.80", psgs, ["P1_S1"])
    assert v_num.verification_status == "verified_exact"
    assert v_num.matched_passage_id == "P1_S1"
    assert v_num.page_number == 7
    assert v_num.section == "Experimental Results"
    assert v_num.context_snippet and "PHOENIX14T" in v_num.context_snippet

    # Boundary safety: '21.80' must NOT falsely match '121.805', and bare integer '21' must stay rejected
    psgs_boundary = [
        Passage(
            passage_id="P1_S9",
            paper_id="P1",
            section="Experimental Results",
            text="Baseline score is 121.805 BLEU-4.",
            page_number=7,
            block_type="narrative",
        )
    ]
    assert verify_quote_against_passages("21.80", psgs_boundary).verification_status == "unverified_rejected"
    assert verify_quote_against_passages("21", psgs).verification_status == "unverified_rejected"


@pytest.mark.asyncio
async def test_agent2_natural_order_batching_and_quote_rejection(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-batching")

    # Build a long paper (>18k chars) with Experimental Results at P1_S30
    psgs = [
        Passage(
            passage_id=f"P1_S{i}",
            paper_id="P1",
            section="Methodology" if i < 25 else "Experimental Results",
            text=(
                f"Passage {i} explains model layers and training procedures in substantial detail. " * 14
                if i < 25
                else f"Passage {i} reports our Sign2(Gloss+Text) model achieved 21.80 BLEU-4 and 24.49 WER on PHOENIX14T."
            ),
            page_number=1 if i < 25 else 8,
            block_type="narrative",
        )
        for i in range(1, 32)
    ]
    paper = PaperRecord(
        paper_id="P1",
        title="Long Empirical Paper",
        url="https://example.org/p1",
        source="arxiv",
        access_type="full_text_pdf",
        total_pages=11,
        pages_processed=11,
        extraction_complete=True,
        passages=psgs,
    )

    # Check natural numeric ordering (P1_S2 before P1_S10, and Experimental Results prioritized)
    formatted = _format_paper_passages(paper)
    assert formatted.find("[P1_S25 |") < formatted.find("[P1_S30 |")
    assert "21.80 BLEU-4" in formatted

    batches = _build_paper_batches(paper, max_batch_chars=16_000)
    assert len(batches) >= 2
    assert any("21.80 BLEU-4" in b for b in batches)

    seen_prompts: list[str] = []

    async def fake_complete(self, system_prompt, user_prompt, json_mode=False, max_tokens=4096):
        seen_prompts.append(user_prompt)
        if "Experimental Results" in user_prompt and "21.80 BLEU-4" in user_prompt:
            return (
                '{"paper_type": "empirical_study", "problem_addressed": "Joint recognition and translation", '
                '"research_objectives": ["Joint SLT"], "methodologies": ["Transformer + CTC"], '
                '"models_and_algorithms": ["SLRT", "SLTT"], "datasets_used": ["PHOENIX14T"], '
                '"evaluation_metrics": ["BLEU-4", "WER"], '
                '"own_experimental_results": ["Sign2(Gloss+Text) achieved 21.80 BLEU-4 and 24.49 WER on PHOENIX14T"], '
                '"quoted_literature_results": [], '
                '"limitations": [{"claim": "Gloss bottleneck", "passage_ids": ["P1_S30"], '
                '"evidence_quotes": ["21.80 BLEU-4 and 24.49 WER on PHOENIX14T", "Completely fabricated quote not in text"]}], '
                '"future_directions": [], "key_findings": []}'
            )
        return (
            '{"paper_type": "empirical_study", "problem_addressed": "Joint recognition and translation", '
            '"research_objectives": ["Joint SLT"], "methodologies": ["Transformer + CTC"], '
            '"models_and_algorithms": ["SLRT"], "datasets_used": [], "evaluation_metrics": [], '
            '"own_experimental_results": [], "quoted_literature_results": [], '
            '"limitations": [], "future_directions": [], "key_findings": []}'
        )

    monkeypatch.setattr(LLMClient, "complete", fake_complete)

    async def noop_emit(_ev, _pl):
        return None

    res = await run_analysis_agent(
        {
            "run_id": "batchtest1",
            "papers": [paper],
            "llm_client": LLMClient(LLMConfig(provider="openai", model="gpt-4o-mini")),
            "emit": noop_emit,
            "agent_timings": {},
        }
    )
    assert len(seen_prompts) == len(batches)
    ex = res["extractions"][0]
    assert any("21.80 BLEU-4" in r for r in ex.own_experimental_results)
    # Verified quote kept, fabricated quote rejected
    lim = ex.limitations[0]
    assert lim.evidence_quotes == ["21.80 BLEU-4 and 24.49 WER on PHOENIX14T"]
    statuses = [qv.verification_status for qv in lim.quote_verifications]
    assert "verified_exact" in statuses
    assert "unverified_rejected" in statuses
    # Empty future_directions placeholder must NOT attach P1_S1
    assert ex.future_directions[0].passage_ids == []


_PAPERS_DIR = Path(__file__).resolve().parents[2] / "papers"
_P1_PATH = _PAPERS_DIR / "P1.pdf"
_P2_PATH = _PAPERS_DIR / "P2.pdf"


@pytest.mark.skipif(not (_P1_PATH.is_file() and _P2_PATH.is_file()), reason="Local P1/P2 PDFs not present")
def test_regression_original_p1_and_p2_full_extraction_and_verification():
    # P1: Sign Language Transformers (arXiv:2003.13830)
    p1_psgs, _p1_auth, p1_meta = parse_pdf_bytes_to_passages(
        "P1", _P1_PATH.read_bytes(), return_metadata=True
    )
    assert p1_meta["total_pages"] == 11
    assert p1_meta["pages_processed"] == 11
    assert p1_meta["content_pages_processed"] == 8
    assert p1_meta["reference_pages_excluded"] == 3
    assert p1_meta["pages_not_processed"] == 0
    assert p1_meta["references_start_page"] == 9
    assert p1_meta["extraction_complete"] is True
    assert p1_meta["references_reached"] is True
    assert p1_meta["tables_extracted"] == 5
    assert len(p1_psgs) > 45  # Previously truncated at 45!
    assert len({p.passage_id for p in p1_psgs}) == len(p1_psgs)
    p1_tables = [p for p in p1_psgs if p.block_type == "table"]
    assert len(p1_tables) >= 6  # Tables 1..4 + Table 5 split cleanly into 2 parts without truncation
    p1_all_text = "\n".join(p.text for p in p1_psgs if p.block_type != "diagram_ocr")
    assert "PHOENIX14T" in p1_all_text
    assert "21.80" in p1_all_text
    assert "24.54" in p1_all_text
    assert "just above zero degrees" in p1_all_text  # Previously truncated at 2,400 chars in Table 5!
    # Ensure Figure 1 full multi-line caption is intact and diagram box labels are isolated as diagram_ocr
    p1_fig1 = [p for p in p1_psgs if p.block_type == "figure_caption" and "Figure 1:" in p.text]
    assert p1_fig1 and "using transformers." in p1_fig1[0].text
    assert any(p.block_type == "diagram_ocr" and "SIGN LANGUAGE GLOSSES" in p.text for p in p1_psgs)

    p1_rec = PaperRecord(
        paper_id="P1",
        title="Sign Language Transformers",
        url="https://arxiv.org/abs/2003.13830",
        source="local",
        access_type="full_text_pdf",
        passages=p1_psgs,
    )
    p1_batches = _build_paper_batches(p1_rec)
    p1_batches_joined = "\n".join(p1_batches)
    assert any("Table 1:" in b and "24.54" in b for b in p1_batches)
    for num in ("21.80", "24.49", "25.35", "24.54", "26.70", "27.62", "just above zero degrees"):
        assert num in p1_batches_joined

    # P2: Comprehensive Study on Deep Learning-Based Methods for SLR (arXiv:2007.12530)
    p2_psgs, _p2_auth, p2_meta = parse_pdf_bytes_to_passages(
        "P2", _P2_PATH.read_bytes(), return_metadata=True
    )
    assert p2_meta["total_pages"] == 14
    assert p2_meta["pages_processed"] == 14
    assert p2_meta["content_pages_processed"] == 12
    assert p2_meta["reference_pages_excluded"] == 2
    assert p2_meta["pages_not_processed"] == 0
    assert p2_meta["references_start_page"] == 12
    assert p2_meta["extraction_complete"] is True
    assert p2_meta["references_reached"] is True
    assert p2_meta["tables_extracted"] == 7
    assert len(p2_psgs) > 45
    assert len({p.passage_id for p in p2_psgs}) == len(p2_psgs)
    p2_tables = [p for p in p2_psgs if p.block_type == "table"]
    assert len(p2_tables) >= 7  # Tables I..VII on pages 5-10
    p2_sections = {p.section for p in p2_psgs}
    assert {"Abstract", "Introduction", "Related Work", "Datasets", "Methodology", "Experimental Results", "Discussion", "Conclusion"}.issubset(p2_sections)
    # Fig. 1 caption must be figure_caption, not Conclusion narrative; Fig. 4 multi-line caption must be de-hyphenated & complete
    fig1_psgs = [p for p in p2_psgs if "overview of SLR categories" in p.text]
    assert fig1_psgs and fig1_psgs[0].block_type == "figure_caption"
    assert fig1_psgs[0].section != "Conclusion"
    fig4_psgs = [p for p in p2_psgs if "Comparison of validation WER of CTC and EnStimCTC" in p.text]
    assert fig4_psgs and fig4_psgs[0].block_type == "figure_caption"
    assert "Phoenix SD datasets." in fig4_psgs[0].text

    p2_rec = PaperRecord(
        paper_id="P2",
        title="A Comprehensive Study on Deep Learning-Based Methods for Sign Language Recognition",
        url="https://arxiv.org/abs/2007.12530",
        source="local",
        access_type="full_text_pdf",
        passages=p2_psgs,
    )
    p2_batches = _build_paper_batches(p2_rec)
    p2_batches_joined = "\n".join(p2_batches)
    assert all(len(b) <= 16_000 for b in p2_batches)
    assert any("TABLE V" in b and "TABLE VII" in b for b in p2_batches)
    for num in ("40.99", "95.68", "89.74", "8.62", "29.11", "46.41", "29.03", "64.98"):
        assert num in p2_batches_joined

    # Mechanical verification against real extracted P1 & P2 passages (text + short numerical evidence)
    qv = verify_quote_against_passages("Sign Language Transformers", p1_psgs, ["P1_S1"])
    assert qv.verification_status in {"verified_exact", "verified_normalized"}
    qv_p1_num = verify_quote_against_passages("21.80", p1_psgs)
    assert qv_p1_num.verification_status == "verified_exact"
    assert qv_p1_num.page_number in {1, 7, 8}
    assert qv_p1_num.context_snippet
    qv_p1_tab = verify_quote_against_passages("21.80", p1_psgs, [p1_tables[0].passage_id])
    assert qv_p1_tab.verification_status == "verified_exact"
    assert qv_p1_tab.page_number == 7
    assert qv_p1_tab.block_type == "table"
    qv_p2_num = verify_quote_against_passages("29.03", p2_psgs)
    assert qv_p2_num.verification_status == "verified_exact"
    assert qv_p2_num.page_number == 10
    assert qv_p2_num.context_snippet


def test_historical_sqlite_runs_remain_compatible():
    db_path = Path(__file__).resolve().parents[1] / "egrav.db"
    if not db_path.is_file():
        pytest.skip("egrav.db not present")
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        rows = conn.execute("SELECT run_id, report_json FROM runs").fetchall()
        assert len(rows) >= 1
        for run_id, report_json in rows:
            rep = EGRAVReport.model_validate_json(report_json)
            assert rep.run_id == run_id
    finally:
        conn.close()
