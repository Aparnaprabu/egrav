from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Dict, List, Literal, Optional

from app.agents.analysis import _assess_claim_support, _match_best_passages_for_text
from app.agents.comparative import run_comparative_agent
from app.agents.gap_identifier import run_gap_identifier_agent
from app.agents.gap_validator import run_gap_validator_agent
from app.llm.client import LLMClient
from app.nlp.vector_store import PassageVectorStore
from app.retrieval.pdf_parser import verify_quote_against_passages
from app.schemas import (
    AnalysisRequest,
    ClaimSupportStatus,
    ComparativeAnalysis,
    FailedPaperAnalysis,
    LLMConfig,
    PaperExtraction,
    PaperRecord,
    Passage,
    ProposedGap,
    ValidationStatus,
)


@dataclass(frozen=True)
class ClaimEvalExample:
    example_id: str
    category: str
    passage: Passage
    claim: str
    quote: str
    expected_supported: bool
    expected_status: ClaimSupportStatus
    reason: str
    human_evidence: str
    is_causal_overstatement: bool = False


def build_claim_verification_dataset() -> List[ClaimEvalExample]:
    """Manually authored, deterministic 30-item claim verification evaluation dataset across 10 categories."""
    p_slt = Passage(
        passage_id="P1_S60",
        paper_id="P1",
        section="Experimental Results",
        text=(
            "Table 1: Sign2(Gloss+Text) achieves 21.80 BLEU-4 and 24.49 WER on the PHOENIX14T test set, "
            "outperforming LSTM baselines at 16 ms inference latency."
        ),
        page_number=7,
        block_type="table",
    )
    p_occ = Passage(
        passage_id="P1_S75",
        paper_id="P1",
        section="Limitations",
        text="Performance degrades under severe occlusion and noisy backgrounds in uncontrolled outdoor scenes.",
        page_number=8,
        block_type="narrative",
    )
    p_crop = Passage(
        passage_id="P3_S12",
        paper_id="P3",
        section="Experimental Results",
        text="Our lightweight MobileNetV3 model achieves 91.4% macro F1 on PlantVillage under controlled studio illumination.",
        page_number=5,
        block_type="narrative",
    )
    p_ai_med = Passage(
        passage_id="P4_S4",
        paper_id="P4",
        section="Methodology",
        text="Generative AI summarization uses a clinical BART encoder trained on 1200 discharge notes with 4 attention heads.",
        page_number=3,
        block_type="narrative",
    )
    p_fed = Passage(
        passage_id="P5_S9",
        paper_id="P5",
        section="Limitations",
        text="Client drift under non-IID hospital partitions increases convergence rounds and degrades minority-class recall.",
        page_number=6,
        block_type="narrative",
    )
    p_f14 = Passage(
        passage_id="P6_S2",
        paper_id="P6",
        section="Datasets",
        text="Images were captured using an F14 optical camera sensor in laboratory trays without F1 evaluation.",
        page_number=2,
        block_type="narrative",
    )
    p_rem_open = Passage(
        passage_id="P7_S3",
        paper_id="P7",
        section="Discussion",
        text="We mention temporal attention as future work, while occlusion degradation remains open and untested.",
        page_number=7,
        block_type="narrative",
    )
    p_rem_red = Passage(
        passage_id="P7_S4",
        paper_id="P7",
        section="Experimental Results",
        text="Adding temporal attention reduces occlusion degradation by 12.4% on outdoor benchmarks.",
        page_number=8,
        block_type="narrative",
    )
    p_rem_elim = Passage(
        passage_id="P7_S5",
        paper_id="P7",
        section="Experimental Results",
        text="Temporal attention completely eliminates occlusion degradation across all test benchmarks.",
        page_number=8,
        block_type="narrative",
    )
    p_gloss = Passage(
        passage_id="P8_S2",
        paper_id="P8",
        section="Methodology",
        text="Frame-level gloss annotations improve alignment in continuous sign translation.",
        page_number=4,
        block_type="narrative",
    )

    return [
        # 1. Correct claim with exact quotation (3)
        ClaimEvalExample(
            example_id="CV-01",
            category="1_exact_quote_correct",
            passage=p_slt,
            claim="Sign2(Gloss+Text) achieves 21.80 BLEU-4 on the PHOENIX14T test set.",
            quote="Sign2(Gloss+Text) achieves 21.80 BLEU-4",
            expected_supported=True,
            expected_status="supported",
            reason="Claim directly states the exact model, metric (21.80 BLEU-4), and dataset from the passage.",
            human_evidence="Verbatim match in P1_S60: 'Sign2(Gloss+Text) achieves 21.80 BLEU-4 ... on the PHOENIX14T test set'.",
        ),
        ClaimEvalExample(
            example_id="CV-02",
            category="1_exact_quote_correct",
            passage=p_occ,
            claim="Performance degrades under severe occlusion and noisy backgrounds.",
            quote="Performance degrades under severe occlusion and noisy backgrounds",
            expected_supported=True,
            expected_status="supported",
            reason="Claim repeats the exact limitation reported in P1_S75.",
            human_evidence="Verbatim match in P1_S75.",
        ),
        ClaimEvalExample(
            example_id="CV-03",
            category="1_exact_quote_correct",
            passage=p_fed,
            claim="Client drift under non-IID hospital partitions degrades minority-class recall.",
            quote="Client drift under non-IID hospital partitions",
            expected_supported=True,
            expected_status="supported",
            reason="Claim accurately states the causal limitation in P5_S9.",
            human_evidence="Explicitly stated in P5_S9: 'Client drift under non-IID hospital partitions ... degrades minority-class recall'.",
        ),
        # 2. Correct claim with valid paraphrase (4)
        ClaimEvalExample(
            example_id="CV-04",
            category="2_valid_paraphrase",
            passage=p_slt,
            claim="Overall, the Sign2(Gloss+Text) model surpasses LSTM baselines with 21.80 BLEU-4 on PHOENIX14T at 16 ms latency.",
            quote="21.80 BLEU-4 and 24.49 WER on the PHOENIX14T test set",
            expected_supported=True,
            expected_status="supported",
            reason="Valid paraphrase replacing 'outperforming' with 'surpasses' and keeping exact metrics/dataset.",
            human_evidence="P1_S60 reports 21.80 BLEU-4 on PHOENIX14T, outperforming LSTM baselines at 16 ms latency.",
        ),
        ClaimEvalExample(
            example_id="CV-05",
            category="2_valid_paraphrase",
            passage=p_occ,
            claim="Accuracy drops when severe occlusion and background noise occur in outdoor scenes.",
            quote="severe occlusion and noisy backgrounds",
            expected_supported=True,
            expected_status="supported",
            reason="Valid paraphrase substituting 'Accuracy drops' for 'Performance degrades' and 'background noise' for 'noisy backgrounds'.",
            human_evidence="P1_S75 describes degradation under severe occlusion and noisy backgrounds in uncontrolled outdoor scenes.",
        ),
        ClaimEvalExample(
            example_id="CV-06",
            category="2_valid_paraphrase",
            passage=p_crop,
            claim="MobileNetV3 reaches 91.4% macro F1 on studio-lit PlantVillage images.",
            quote="91.4% macro F1 on PlantVillage",
            expected_supported=True,
            expected_status="supported",
            reason="Valid paraphrase compressing 'controlled studio illumination' into 'studio-lit'.",
            human_evidence="P3_S12 states 91.4% macro F1 on PlantVillage under controlled studio illumination.",
        ),
        ClaimEvalExample(
            example_id="CV-07",
            category="2_valid_paraphrase",
            passage=p_fed,
            claim="Non-IID client partitions across hospitals slow down convergence and hurt minority-class recall.",
            quote="degrades minority-class recall",
            expected_supported=True,
            expected_status="supported",
            reason="Valid paraphrase rewording 'increases convergence rounds and degrades' as 'slow down convergence and hurt'.",
            human_evidence="P5_S9 states non-IID hospital partitions increase convergence rounds and degrade minority-class recall.",
        ),
        # 3. Incorrect claim with genuine but unrelated quotation (3)
        ClaimEvalExample(
            example_id="CV-08",
            category="3_unrelated_quote",
            passage=p_slt,
            claim="The model was trained on chest X-ray radiographs for tuberculosis screening.",
            quote="21.80 BLEU-4",
            expected_supported=False,
            expected_status="quote_verified_claim_unverified",
            reason="Quote exists in P1_S60, but claim describes medical X-ray screening completely absent from passage.",
            human_evidence="P1_S60 is about PHOENIX14T sign language translation, not chest X-rays.",
        ),
        ClaimEvalExample(
            example_id="CV-09",
            category="3_unrelated_quote",
            passage=p_crop,
            claim="Satellite hyperspectral imagery enables automated vineyard irrigation scheduling.",
            quote="controlled studio illumination",
            expected_supported=False,
            expected_status="quote_verified_claim_unverified",
            reason="Quote exists in P3_S12, but claim talks about satellite irrigation scheduling.",
            human_evidence="P3_S12 evaluates MobileNetV3 on PlantVillage studio images.",
        ),
        ClaimEvalExample(
            example_id="CV-10",
            category="3_unrelated_quote",
            passage=p_ai_med,
            claim="Reinforcement learning agents control robotic surgical arms during cardiac bypass.",
            quote="4 attention heads",
            expected_supported=False,
            expected_status="quote_verified_claim_unverified",
            reason="Quote '4 attention heads' exists in P4_S4, but claim describes robotic surgery.",
            human_evidence="P4_S4 describes clinical BART summarization of discharge notes.",
        ),
        # 4. Contradictory polarity (3)
        ClaimEvalExample(
            example_id="CV-11",
            category="4_contradictory_polarity",
            passage=p_slt,
            claim="Sign2(Gloss+Text) degrades BLEU-4 performance and is inferior to LSTM baselines on PHOENIX14T.",
            quote="21.80 BLEU-4 and 24.49 WER on the PHOENIX14T test set",
            expected_supported=False,
            expected_status="quote_verified_claim_unverified",
            reason="Positive benchmark passage paired with negative claim asserting degradation and inferiority.",
            human_evidence="P1_S60 explicitly states 'outperforming LSTM baselines'.",
        ),
        ClaimEvalExample(
            example_id="CV-12",
            category="4_contradictory_polarity",
            passage=p_occ,
            claim="The model improves recognition accuracy under severe occlusion and noisy outdoor backgrounds.",
            quote="severe occlusion and noisy backgrounds",
            expected_supported=False,
            expected_status="quote_verified_claim_unverified",
            reason="Negative limitation passage paired with positive claim asserting improvement under occlusion.",
            human_evidence="P1_S75 explicitly states 'Performance degrades under severe occlusion'.",
        ),
        ClaimEvalExample(
            example_id="CV-13",
            category="4_contradictory_polarity",
            passage=p_fed,
            claim="Non-IID hospital partitions enhance minority-class recall and reduce convergence rounds.",
            quote="non-IID hospital partitions",
            expected_supported=False,
            expected_status="quote_verified_claim_unverified",
            reason="Passage states non-IID partitions increase rounds and degrade recall; claim inverts both.",
            human_evidence="P5_S9 reports increased rounds and degraded recall.",
        ),
        # 5. Incorrect numerical value / unit (3)
        ClaimEvalExample(
            example_id="CV-14",
            category="5_incorrect_number",
            passage=p_slt,
            claim="Sign2(Gloss+Text) achieves 29.50 BLEU-4 on the PHOENIX14T test set.",
            quote="Sign2(Gloss+Text) achieves",
            expected_supported=False,
            expected_status="quote_verified_claim_unverified",
            reason="Passage reports 21.80 BLEU-4, not 29.50 BLEU-4.",
            human_evidence="P1_S60 states 21.80 BLEU-4.",
        ),
        ClaimEvalExample(
            example_id="CV-15",
            category="5_incorrect_number",
            passage=p_ai_med,
            claim="Generative AI summarization trains BART on 5000 discharge notes with 12 attention heads.",
            quote="Generative AI summarization uses a clinical BART encoder",
            expected_supported=False,
            expected_status="quote_verified_claim_unverified",
            reason="Bare integers 5000 and 12 contradict 1200 notes and 4 attention heads.",
            human_evidence="P4_S4 states 1200 discharge notes and 4 attention heads.",
        ),
        ClaimEvalExample(
            example_id="CV-16",
            category="5_incorrect_number",
            passage=p_slt,
            claim="Sign2(Gloss+Text) runs on PHOENIX14T using 16 GB GPU memory.",
            quote="PHOENIX14T test set",
            expected_supported=False,
            expected_status="quote_verified_claim_unverified",
            reason="Passage states '16 ms' latency, not '16 GB' GPU memory.",
            human_evidence="Unit mismatch in P1_S60 ('16 ms' vs '16 GB').",
        ),
        # 6. Fabricated quotation (3)
        ClaimEvalExample(
            example_id="CV-17",
            category="6_fabricated_quote",
            passage=p_slt,
            claim="Sign2(Gloss+Text) achieves 21.80 BLEU-4 on PHOENIX14T.",
            quote="Our sign model achieved 99.1% accuracy on ImageNet",
            expected_supported=False,
            expected_status="unverified_rejected",
            reason="Quotation is completely fabricated and absent from P1_S60.",
            human_evidence="String does not occur in P1_S60.",
        ),
        ClaimEvalExample(
            example_id="CV-18",
            category="6_fabricated_quote",
            passage=p_crop,
            claim="MobileNetV3 achieves 91.4% macro F1 on PlantVillage.",
            quote="Tested across 14 outdoor farms in Kenya",
            expected_supported=False,
            expected_status="unverified_rejected",
            reason="Quotation is fabricated and contradicts P3_S12 studio-only setting.",
            human_evidence="String does not occur in P3_S12.",
        ),
        ClaimEvalExample(
            example_id="CV-19",
            category="6_fabricated_quote",
            passage=p_fed,
            claim="Client drift degrades minority-class recall.",
            quote="",
            expected_supported=False,
            expected_status="unverified_rejected",
            reason="No quotation was supplied at all.",
            human_evidence="Empty quotation string fails mechanical quote verification.",
        ),
        # 7. Supported only by generic domain-word overlap (3)
        ClaimEvalExample(
            example_id="CV-20",
            category="7_generic_overlap_only",
            passage=p_slt,
            claim="Sign language recognition and translation networks use reinforcement learning over audio spectrograms.",
            quote="Sign2(Gloss+Text) achieves 21.80 BLEU-4",
            expected_supported=False,
            expected_status="quote_verified_claim_unverified",
            reason="Claim shares generic words ('sign', 'language', 'translation', 'networks') while introducing unsupported concepts (reinforcement, audio, spectrograms).",
            human_evidence="P1_S60 never mentions reinforcement learning or audio spectrograms.",
        ),
        ClaimEvalExample(
            example_id="CV-21",
            category="7_generic_overlap_only",
            passage=p_crop,
            claim="Crop disease classification networks employ adversarial diffusion augmentation for root rot.",
            quote="controlled studio illumination",
            expected_supported=False,
            expected_status="quote_verified_claim_unverified",
            reason="Shares generic crop/disease/classification terms without supporting adversarial diffusion or root rot.",
            human_evidence="P3_S12 discusses MobileNetV3 on PlantVillage only.",
        ),
        ClaimEvalExample(
            example_id="CV-22",
            category="7_generic_overlap_only",
            passage=p_ai_med,
            claim="Clinical neural language models perform federated genomic sequence alignment.",
            quote="clinical BART encoder",
            expected_supported=False,
            expected_status="quote_verified_claim_unverified",
            reason="Shares generic clinical/language/model cues while inventing federated genomic alignment.",
            human_evidence="P4_S4 discusses discharge note summarization only.",
        ),
        # 8. Insufficient source information (3)
        ClaimEvalExample(
            example_id="CV-23",
            category="8_insufficient_source_info",
            passage=p_crop,
            claim="MobileNetV3 generalizes robustly to cloudy outdoor orchard fields across seasons.",
            quote="91.4% macro F1 on PlantVillage",
            expected_supported=False,
            expected_status="quote_verified_claim_unverified",
            reason="Passage reports only studio illumination; it provides no evidence about outdoor orchards or seasons.",
            human_evidence="P3_S12 reports controlled studio illumination only.",
        ),
        ClaimEvalExample(
            example_id="CV-24",
            category="8_insufficient_source_info",
            passage=p_ai_med,
            claim="The BART summarizer satisfies HIPAA privacy audits with zero hallucinated medications.",
            quote="trained on 1200 discharge notes",
            expected_supported=False,
            expected_status="quote_verified_claim_unverified",
            reason="Passage describes dataset size and architecture, giving no evidence on HIPAA audits or hallucination rates.",
            human_evidence="P4_S4 mentions neither HIPAA nor hallucinations.",
        ),
        ClaimEvalExample(
            example_id="CV-25",
            category="8_insufficient_source_info",
            passage=p_occ,
            claim="Adding temporal attention removes occlusion degradation completely.",
            quote="Performance degrades under severe occlusion",
            expected_supported=False,
            expected_status="quote_verified_claim_unverified",
            reason="Passage states the occlusion limitation without testing or reporting temporal attention as a remedy.",
            human_evidence="P1_S75 states only the limitation.",
            is_causal_overstatement=True,
        ),
        # 9. Technical acronyms (AI, F1, WER, BLEU-4) (3)
        ClaimEvalExample(
            example_id="CV-26",
            category="9_technical_acronyms",
            passage=p_crop,
            claim="MobileNetV3 reports 91.4% macro F1 on PlantVillage.",
            quote="91.4% macro F1 on PlantVillage",
            expected_supported=True,
            expected_status="supported",
            reason="Valid claim grounded on short technical metric acronym 'F1'.",
            human_evidence="P3_S12 states '91.4% macro F1 on PlantVillage'.",
        ),
        ClaimEvalExample(
            example_id="CV-27",
            category="9_technical_acronyms",
            passage=p_ai_med,
            claim="Generative AI summarization relies on a clinical BART encoder.",
            quote="Generative AI summarization uses a clinical BART encoder",
            expected_supported=True,
            expected_status="supported",
            reason="Valid claim grounded on short technical acronym 'AI'.",
            human_evidence="P4_S4 states 'Generative AI summarization uses a clinical BART encoder'.",
        ),
        ClaimEvalExample(
            example_id="CV-28",
            category="9_technical_acronyms",
            passage=p_f14,
            claim="Laboratory tray capture reports F1 evaluation alongside optical imaging.",
            quote="F14 optical camera sensor",
            expected_supported=False,
            expected_status="quote_verified_claim_unverified",
            reason="Passage explicitly says 'without F1 evaluation' and uses 'F14' camera sensor; claiming F1 evaluation is false.",
            human_evidence="P6_S2 states 'without F1 evaluation'.",
        ),
        # 10. Compound multi-statement claim where passage supports only one part (2)
        ClaimEvalExample(
            example_id="CV-29",
            category="10_compound_partial_support",
            passage=p_slt,
            claim="Sign2(Gloss+Text) achieves 21.80 BLEU-4 on PHOENIX14T and eliminates gloss annotations via diffusion pretraining.",
            quote="Sign2(Gloss+Text) achieves 21.80 BLEU-4",
            expected_supported=False,
            expected_status="quote_verified_claim_unverified",
            reason="First clause is supported, but second clause ('eliminates gloss annotations via diffusion pretraining') is unsupported.",
            human_evidence="P1_S60 does not mention gloss elimination or diffusion pretraining.",
        ),
        ClaimEvalExample(
            example_id="CV-30",
            category="10_compound_partial_support",
            passage=p_crop,
            claim="MobileNetV3 achieves 91.4% macro F1 on PlantVillage and surpasses ViT on multi-country field benchmarks.",
            quote="91.4% macro F1 on PlantVillage",
            expected_supported=False,
            expected_status="quote_verified_claim_unverified",
            reason="First clause is supported, but second clause ('surpasses ViT on multi-country field benchmarks') is fabricated.",
            human_evidence="P3_S12 covers studio PlantVillage only; no ViT or multi-country benchmark.",
        ),
        # Step 1C.1 additional causal overstatement, valid causal paraphrase, partial clause, and token-collision cases
        ClaimEvalExample(
            example_id="CV-31",
            category="8_insufficient_source_info",
            passage=p_rem_open,
            claim="Adding temporal attention removes occlusion degradation in outdoor scenes.",
            quote="temporal attention",
            expected_supported=False,
            expected_status="quote_verified_claim_unverified",
            reason="Remedy is mentioned only as untested future work while occlusion degradation remains open.",
            human_evidence="P7_S3 explicitly states 'remains open and untested'.",
            is_causal_overstatement=True,
        ),
        ClaimEvalExample(
            example_id="CV-32",
            category="8_insufficient_source_info",
            passage=p_rem_red,
            claim="Adding temporal attention completely eliminates occlusion degradation on outdoor benchmarks.",
            quote="Adding temporal attention reduces occlusion degradation by 12.4%",
            expected_supported=False,
            expected_status="quote_verified_claim_unverified",
            reason="Passage reports 12.4% reduction, not complete elimination.",
            human_evidence="P7_S4 states 'reduces occlusion degradation by 12.4%'.",
            is_causal_overstatement=True,
        ),
        ClaimEvalExample(
            example_id="CV-33",
            category="2_valid_paraphrase",
            passage=p_rem_red,
            claim="Incorporating temporal attention mitigates accuracy loss from occlusion by 12.4% in outdoor tests.",
            quote="reduces occlusion degradation by 12.4% on outdoor benchmarks",
            expected_supported=True,
            expected_status="supported",
            reason="Valid paraphrase of partial causal reduction preserving 12.4% and temporal attention.",
            human_evidence="P7_S4 demonstrates 12.4% reduction with temporal attention.",
        ),
        ClaimEvalExample(
            example_id="CV-34",
            category="1_exact_quote_correct",
            passage=p_rem_elim,
            claim="Adding temporal attention removes occlusion degradation completely across test benchmarks.",
            quote="Temporal attention completely eliminates occlusion degradation",
            expected_supported=True,
            expected_status="supported",
            reason="Source genuinely establishes complete elimination of occlusion degradation.",
            human_evidence="P7_S5 explicitly states 'completely eliminates occlusion degradation'.",
        ),
        ClaimEvalExample(
            example_id="CV-35",
            category="10_compound_partial_support",
            passage=p_crop,
            claim="MobileNetV3 achieves 91.4% macro F1 on PlantVillage and cuts drone battery drain by half.",
            quote="91.4% macro F1 on PlantVillage",
            expected_supported=False,
            expected_status="quote_verified_claim_unverified",
            reason="First clause is supported, but second clause about drone battery drain is unsupported.",
            human_evidence="P3_S12 never mentions drones or battery drain.",
        ),
        ClaimEvalExample(
            example_id="CV-36",
            category="9_technical_acronyms",
            passage=p_slt,
            claim="Frame-level gloss annotations are required by Sign2(Gloss+Text).",
            quote="Sign2(Gloss+Text) achieves 21.80 BLEU-4",
            expected_supported=False,
            expected_status="quote_verified_claim_unverified",
            reason="'Gloss' appears only inside composite identifier 'Sign2(Gloss+Text)', not as standalone requirement for gloss annotations.",
            human_evidence="P1_S60 only names the model identifier Sign2(Gloss+Text).",
        ),
        ClaimEvalExample(
            example_id="CV-37",
            category="9_technical_acronyms",
            passage=p_gloss,
            claim="Gloss annotations improve sign translation alignment.",
            quote="gloss annotations improve alignment",
            expected_supported=True,
            expected_status="supported",
            reason="Genuine standalone gloss-annotation finding in P8_S2.",
            human_evidence="P8_S2 explicitly states 'Frame-level gloss annotations improve alignment'.",
        ),
    ]


def evaluate_claim_verification(
    examples: Optional[List[ClaimEvalExample]] = None,
) -> Dict[str, Any]:
    """Run EGRAV's actual quote + claim verification against the manually labelled dataset."""
    dataset = examples if examples is not None else build_claim_verification_dataset()
    per_example: List[Dict[str, Any]] = []
    cat_stats: Dict[str, Dict[str, int]] = {}

    tp = fp = tn = fn = 0
    for ex in dataset:
        qv = verify_quote_against_passages(ex.quote, [ex.passage], [ex.passage.passage_id])
        matched_psgs = [ex.passage] if qv.matched_passage_id == ex.passage.passage_id else []
        status, reason = _assess_claim_support(ex.claim, matched_psgs, [qv], had_passages=True)
        pred_supported = status == "supported"

        # Also check short-token provenance matching for Cat 9 examples
        token_match_ids: List[str] = []
        if ex.category == "9_technical_acronyms":
            short_q = "F1" if "F1" in ex.claim else ("AI" if "AI" in ex.claim else ex.claim)
            token_match_ids = [p.passage_id for p in _match_best_passages_for_text(short_q, [ex.passage])]

        if ex.expected_supported and pred_supported:
            tp += 1
            outcome = "TP"
        elif (not ex.expected_supported) and pred_supported:
            fp += 1
            outcome = "FP"
        elif (not ex.expected_supported) and (not pred_supported):
            tn += 1
            outcome = "TN"
        else:
            fn += 1
            outcome = "FN"

        cs = cat_stats.setdefault(ex.category, {"total": 0, "TP": 0, "FP": 0, "TN": 0, "FN": 0, "status_exact": 0})
        cs["total"] += 1
        cs[outcome] += 1
        if status == ex.expected_status:
            cs["status_exact"] += 1

        per_example.append(
            {
                "example_id": ex.example_id,
                "category": ex.category,
                "expected_supported": ex.expected_supported,
                "expected_status": ex.expected_status,
                "predicted_status": status,
                "predicted_supported": pred_supported,
                "outcome": outcome,
                "verification_reason": reason,
                "quote_status": qv.verification_status,
                "short_token_matched_ids": token_match_ids,
            }
        )

    precision = round(tp / (tp + fp), 4) if (tp + fp) > 0 else 0.0
    recall = round(tp / (tp + fn), 4) if (tp + fn) > 0 else 0.0
    f1 = round((2 * precision * recall) / (precision + recall), 4) if (precision + recall) > 0 else 0.0
    false_support_rate = round(fp / (fp + tn), 4) if (fp + tn) > 0 else 0.0

    cat2 = cat_stats.get("2_valid_paraphrase", {"total": 0, "FN": 0})
    valid_paraphrase_rejection_rate = (
        round(cat2["FN"] / cat2["total"], 4) if cat2["total"] > 0 else 0.0
    )

    causal_neg = [
        ex for ex, res in zip(dataset, per_example)
        if ex.is_causal_overstatement and not ex.expected_supported
    ]
    causal_fp = sum(
        1 for ex, res in zip(dataset, per_example)
        if ex.is_causal_overstatement and not ex.expected_supported and res["outcome"] == "FP"
    )
    causal_den = len(causal_neg)
    causal_rate = round(causal_fp / causal_den, 4) if causal_den > 0 else 0.0

    return {
        "dataset_size": len(dataset),
        "positive_examples": tp + fn,
        "negative_examples": fp + tn,
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "false_support_rate": {
            "numerator": fp,
            "denominator": fp + tn,
            "rate": false_support_rate,
        },
        "valid_paraphrase_rejection_rate": {
            "numerator": cat2["FN"],
            "denominator": cat2["total"],
            "rate": valid_paraphrase_rejection_rate,
        },
        "causal_overstatement_fp_rate": {
            "numerator": causal_fp,
            "denominator": causal_den,
            "rate": causal_rate,
        },
        "per_category": cat_stats,
        "failures": [r for r in per_example if r["outcome"] in {"FP", "FN"}],
        "results": per_example,
    }


async def evaluate_comparative_scenarios(monkeypatch: Any) -> Dict[str, Any]:
    """Run Agent 3 across all 8 comparative fixture scenarios using deterministic mocked LLM outputs."""
    from app.schemas import AttributedItem, EvidenceClaim, ProvenanceRef

    async def noop_emit(_e, _p):
        return None

    def _p(pid: str, title: str, sec: str, text: str, page: int = 1, access: str = "full_text_pdf", complete: bool = True) -> PaperRecord:
        return PaperRecord(
            paper_id=pid,
            title=title,
            url=f"https://example.org/{pid.lower()}",
            source="arxiv",
            access_type=access,  # type: ignore[arg-type]
            extraction_complete=complete,
            passages=[Passage(passage_id=f"{pid}_S1", paper_id=pid, section=sec, text=text, page_number=page)],
        )

    def _ref(pid: str, sec: str, page: int = 1) -> ProvenanceRef:
        return ProvenanceRef(paper_id=pid, passage_id=f"{pid}_S1", page_number=page, section=sec, block_type="narrative", valid=True)

    # Fixture papers covering all 8 required scenarios
    papers = [
        _p("P1", "Transformer SLT on PHOENIX14T", "Experimental Results", "Objective: continuous SLT using Transformer+CTC on PHOENIX14T measuring BLEU-4 achieving +4.2 BLEU gain with pretraining.", 7),
        _p("P2", "Transformer SLT on CSL-Daily", "Experimental Results", "Objective: continuous SLT using Transformer+CTC on CSL-Daily measuring BLEU-4 showing -1.8 BLEU drop with cross-domain pretraining.", 6),
        _p("P3", "Transformer Medical Image Segmentation", "Methodology", "Objective: 3D Transformer-UNet tumor segmentation using Diffusion+GNN on BraTS measuring Dice.", 4),
        _p("P4", "Conceptual Review Without Experimental Settings", "Abstract", "Conceptual discussion of clinical NLP challenges without experimental setup or datasets.", 1),
        _p("P5", "Incomplete Coverage Sign Paper", "Abstract", "Partial abstract-only note on sign classification.", 1, access="partial_text", complete=False),
        _p("P6", "Failed Extraction Paper", "Abstract", "Abstract for failed paper.", 1, access="abstract_only", complete=False),
    ]

    extractions = [
        PaperExtraction(
            paper_id="P1",
            title=papers[0].title,
            url=papers[0].url,
            access_type="full_text_pdf",
            problem_addressed="Continuous sign language translation",
            research_objectives=["Continuous SLT on PHOENIX14T"],
            methodologies=["Transformer+CTC"],
            models_and_algorithms=["Transformer+CTC"],
            datasets_used=["PHOENIX14T"],
            evaluation_metrics=["BLEU-4"],
            own_experimental_results=["+4.2 BLEU gain with pretraining"],
            attributed_methodologies=[AttributedItem(text="Transformer+CTC", attribution="own_finding", passage_ids=["P1_S1"], provenance_refs=[_ref("P1", "Experimental Results", 7)])],
            attributed_datasets=[AttributedItem(text="PHOENIX14T", attribution="own_finding", passage_ids=["P1_S1"], provenance_refs=[_ref("P1", "Experimental Results", 7)])],
            attributed_metrics=[AttributedItem(text="BLEU-4", attribution="own_finding", passage_ids=["P1_S1"], provenance_refs=[_ref("P1", "Experimental Results", 7)])],
            attributed_results=[AttributedItem(text="+4.2 BLEU gain with pretraining", attribution="own_finding", passage_ids=["P1_S1"], provenance_refs=[_ref("P1", "Experimental Results", 7)])],
            limitations=[EvidenceClaim(claim="Limited to German sign", passage_ids=["P1_S1"], provenance_refs=[_ref("P1", "Experimental Results", 7)])],
            future_directions=[EvidenceClaim(claim="Evaluate multilingual sign", passage_ids=["P1_S1"], provenance_refs=[_ref("P1", "Experimental Results", 7)])],
            field_statuses={k: "reported" for k in ("research_objectives", "methodologies", "models_and_algorithms", "datasets_used", "evaluation_metrics", "own_experimental_results", "limitations", "future_directions")},
        ),
        PaperExtraction(
            paper_id="P2",
            title=papers[1].title,
            url=papers[1].url,
            access_type="full_text_pdf",
            problem_addressed="Continuous sign language translation",
            research_objectives=["Continuous SLT on CSL-Daily"],
            methodologies=["Transformer+CTC"],
            models_and_algorithms=["Transformer+CTC"],
            datasets_used=["CSL-Daily"],
            evaluation_metrics=["BLEU-4"],
            own_experimental_results=["-1.8 BLEU drop with cross-domain pretraining"],
            attributed_methodologies=[AttributedItem(text="Transformer+CTC", attribution="own_finding", passage_ids=["P2_S1"], provenance_refs=[_ref("P2", "Experimental Results", 6)])],
            attributed_datasets=[AttributedItem(text="CSL-Daily", attribution="own_finding", passage_ids=["P2_S1"], provenance_refs=[_ref("P2", "Experimental Results", 6)])],
            attributed_metrics=[AttributedItem(text="BLEU-4", attribution="own_finding", passage_ids=["P2_S1"], provenance_refs=[_ref("P2", "Experimental Results", 6)])],
            attributed_results=[AttributedItem(text="-1.8 BLEU drop with cross-domain pretraining", attribution="own_finding", passage_ids=["P2_S1"], provenance_refs=[_ref("P2", "Experimental Results", 6)])],
            limitations=[EvidenceClaim(claim="Cross-domain pretraining hurt score", passage_ids=["P2_S1"], provenance_refs=[_ref("P2", "Experimental Results", 6)])],
            future_directions=[EvidenceClaim(claim="Inspect domain alignment", passage_ids=["P2_S1"], provenance_refs=[_ref("P2", "Experimental Results", 6)])],
            field_statuses={k: "reported" for k in ("research_objectives", "methodologies", "models_and_algorithms", "datasets_used", "evaluation_metrics", "own_experimental_results", "limitations", "future_directions")},
        ),
        PaperExtraction(
            paper_id="P3",
            title=papers[2].title,
            url=papers[2].url,
            access_type="full_text_pdf",
            problem_addressed="3D medical tumor segmentation",
            research_objectives=["3D tumor segmentation"],
            methodologies=["Diffusion+GNN"],
            models_and_algorithms=["Transformer-UNet"],
            datasets_used=["BraTS"],
            evaluation_metrics=["Dice"],
            own_experimental_results=["88.2% Dice on BraTS"],
            attributed_methodologies=[AttributedItem(text="Diffusion+GNN", attribution="own_finding", passage_ids=["P3_S1"], provenance_refs=[_ref("P3", "Methodology", 4)])],
            attributed_datasets=[AttributedItem(text="BraTS", attribution="own_finding", passage_ids=["P3_S1"], provenance_refs=[_ref("P3", "Methodology", 4)])],
            attributed_metrics=[AttributedItem(text="Dice", attribution="own_finding", passage_ids=["P3_S1"], provenance_refs=[_ref("P3", "Methodology", 4)])],
            attributed_results=[AttributedItem(text="88.2% Dice on BraTS", attribution="own_finding", passage_ids=["P3_S1"], provenance_refs=[_ref("P3", "Methodology", 4)])],
            limitations=[EvidenceClaim(claim="High VRAM cost", passage_ids=["P3_S1"], provenance_refs=[_ref("P3", "Methodology", 4)])],
            future_directions=[EvidenceClaim(claim="Prune GNN layers", passage_ids=["P3_S1"], provenance_refs=[_ref("P3", "Methodology", 4)])],
            field_statuses={k: "reported" for k in ("research_objectives", "methodologies", "models_and_algorithms", "datasets_used", "evaluation_metrics", "own_experimental_results", "limitations", "future_directions")},
        ),
        PaperExtraction(
            paper_id="P4",
            title=papers[3].title,
            url=papers[3].url,
            access_type="full_text_pdf",
            problem_addressed="Clinical NLP challenges",
            research_objectives=["Survey clinical NLP challenges"],
            methodologies=["Not reported in available text"],
            models_and_algorithms=["Not reported in available text"],
            datasets_used=["Not reported in available text"],
            evaluation_metrics=["Not reported in available text"],
            own_experimental_results=["Not reported in available text"],
            limitations=[EvidenceClaim(claim="Not reported in available text", passage_ids=[])],
            future_directions=[EvidenceClaim(claim="Not reported in available text", passage_ids=[])],
            field_statuses={
                "research_objectives": "reported",
                "methodologies": "not_reported_in_paper",
                "models_and_algorithms": "not_reported_in_paper",
                "datasets_used": "not_reported_in_paper",
                "evaluation_metrics": "not_reported_in_paper",
                "own_experimental_results": "not_reported_in_paper",
                "limitations": "not_reported_in_paper",
                "future_directions": "not_reported_in_paper",
            },
        ),
        PaperExtraction(
            paper_id="P5",
            title=papers[4].title,
            url=papers[4].url,
            access_type="partial_text",
            problem_addressed="Sign classification",
            research_objectives=["Not reported in available text"],
            methodologies=["Not reported in available text"],
            models_and_algorithms=["Not reported in available text"],
            datasets_used=["Not reported in available text"],
            evaluation_metrics=["Not reported in available text"],
            own_experimental_results=["Not reported in available text"],
            limitations=[EvidenceClaim(claim="Not reported in available text", passage_ids=[])],
            future_directions=[EvidenceClaim(claim="Not reported in available text", passage_ids=[])],
            field_statuses={k: "incomplete_paper_coverage" for k in ("research_objectives", "methodologies", "models_and_algorithms", "datasets_used", "evaluation_metrics", "own_experimental_results", "limitations", "future_directions")},
        ),
    ]
    failed_papers = [
        FailedPaperAnalysis(
            paper_id="P6",
            title=papers[5].title,
            error_type="timeout",
            reason="LLM timeout",
            provider="openai",
            model="gpt-4o-mini",
        )
    ]

    # Mock LLM includes: genuine similarity (P1/P2), distinct objective despite shared 'Transformer' keyword (P3),
    # contradictory finding (P1 vs P2), valid + fabricated citations, AND a deliberately hallucinated note for P4 & P6
    async def fake_complete(self, system_prompt, user_prompt, json_mode=False, max_tokens=4096):
        return json.dumps(
            {
                "common_methodologies": ["P1 and P2 share Transformer+CTC for continuous SLT (P1_S1, P2_S1)"],
                "approach_differences": ["P1/P2 perform SLT whereas P3 performs 3D medical segmentation despite shared Transformer keyword; P3 uses Diffusion+GNN"],
                "shared_limitations": [{"theme": "Domain shift", "description": "Cross-domain generalization issues", "paper_ids": ["P1", "P2"]}],
                "underexplored_areas": ["Cross-corpus SLT generalization"],
                "conflicting_or_complementary_findings": ["Contradictory: P1 reports +4.2 BLEU pretraining gain whereas P2 reports -1.8 BLEU drop"],
                "dataset_and_setting_differences": ["Same Transformer+CTC methodology evaluated on PHOENIX14T (P1) vs CSL-Daily (P2)"],
                "evidence_citations": ["P1_S1: +4.2 BLEU", "P2_S1: -1.8 BLEU", "P99_S99: hallucinated citation"],
                "suggested_future_directions": ["Align pretraining domains"],
                "comparison_matrix": [
                    {
                        "dimension": "Research Objectives",
                        "synthesis": "P1 & P2 target SLT; P3 targets 3D tumor segmentation",
                        "paper_notes": {"P1": "SLT on PHOENIX14T", "P2": "SLT on CSL-Daily", "P3": "3D tumor segmentation", "P4": "Clinical NLP", "P5": "", "P6": "HALLUCINATED_FOR_P6"},
                    },
                    {
                        "dimension": "Experimental Settings",
                        "synthesis": "P1/P2/P3 report datasets; P4 lacks settings; P5 incomplete; P6 failed",
                        "paper_notes": {"P1": "PHOENIX14T", "P2": "CSL-Daily", "P3": "BraTS", "P4": "HALLUCINATED_IMAGE_NET", "P5": "", "P6": "HALLUCINATED_FOR_P6"},
                    },
                    {
                        "dimension": "Experimental Results",
                        "synthesis": "P1 (+4.2) contradicts P2 (-1.8)",
                        "paper_notes": {"P1": "+4.2 BLEU", "P2": "-1.8 BLEU", "P3": "88.2% Dice", "P4": "", "P5": "", "P6": ""},
                    },
                ],
            }
        )

    monkeypatch.setattr(LLMClient, "complete", fake_complete)
    res = await run_comparative_agent(
        {
            "run_id": "step1c_comp",
            "request": AnalysisRequest(topic="Transformer Methods", max_gaps=2),
            "papers": papers,
            "extractions": extractions,
            "failed_papers": failed_papers,
            "llm_client": LLMClient(LLMConfig(provider="openai", model="gpt-4o-mini")),
            "emit": noop_emit,
            "agent_timings": {},
        }
    )
    comp: ComparativeAnalysis = res["comparative_analysis"]
    rows_by_dim = {r.dimension: r for r in comp.comparison_matrix}
    set_row = rows_by_dim["Experimental Settings"]
    obj_row = rows_by_dim["Research Objectives"]

    checks = {
        "valid_citations_preserved": any(r.passage_id == "P1_S1" and r.valid for r in comp.validated_citations),
        "fabricated_citation_rejected": any(r.passage_id == "P99_S99" and not r.valid for r in comp.validated_citations) and ("P99_S99: hallucinated citation" in comp.invalid_citations),
        "failed_paper_hallucination_blocked": set_row.paper_notes["P6"] == "Not extracted (analysis failed)" and set_row.paper_missing_status["P6"] == "extraction_failed",
        "incomplete_paper_marked_correctly": set_row.paper_missing_status["P5"] == "incomplete_paper_coverage" and set_row.paper_notes["P5"] == "Not available (incomplete paper coverage)",
        "unreported_paper_status_preserved": set_row.paper_missing_status["P4"] == "not_reported_in_paper",
        "unreported_llm_hallucination_overwritten": set_row.paper_notes["P4"] == "Not reported in the paper",
        "provenance_preserved_p1_p2_p3": bool(obj_row.paper_provenance["P1"]) and bool(obj_row.paper_provenance["P2"]) and bool(obj_row.paper_provenance["P3"]),
    }
    return {
        "checks": checks,
        "all_passed_without_leaks": all(checks.values()),
        "failures": [
            {
                "check": k,
                "expected": "Unreported paper cell must not retain hallucinated LLM note 'HALLUCINATED_IMAGE_NET'" if k == "unreported_llm_hallucination_overwritten" else True,
                "actual": set_row.paper_notes["P4"] if k == "unreported_llm_hallucination_overwritten" else v,
            }
            for k, v in checks.items()
            if not v
        ],
    }


@dataclass(frozen=True)
class GapEvalSpec:
    gap_id: str
    category: str
    topic: str
    gap: ProposedGap
    expected_status: UnionLabel
    reason: str
    adv_papers: List[PaperRecord]
    adv_statuses: Dict[str, str]
    adv_detailed: Dict[str, Dict[str, Any]]
    llm_eval_payload: Dict[str, Any]
    llm_queries: List[str]
    components: List[Dict[str, str]]
    is_alignment_case: bool = False
    is_direct_vs_contextual_case: bool = False


UnionLabel = Literal[
    "Already Addressed",
    "Partially Addressed",
    "Potentially Unexplored",
    "Insufficient Evidence",
]


async def evaluate_gap_classification(monkeypatch: Any) -> Dict[str, Any]:
    """Evaluate Agent 4/5 across all 8 required research-gap scenarios and compute confusion matrix + FNR."""
    import app.agents.gap_validator as val_mod

    async def noop_emit(_e, _p):
        return None

    init_paper = PaperRecord(
        paper_id="P1",
        title="Indoor Lab Crop Disease CNN",
        url="https://example.org/p1",
        source="arxiv",
        access_type="full_text_pdf",
        passages=[
            Passage(
                passage_id="P1_S1",
                paper_id="P1",
                section="Limitations",
                text="Experiments evaluate indoor lab leaves only; outdoor lighting remains untested.",
                page_number=7,
            )
        ],
    )

    def _adv(pid: str, title: str, abstract: str) -> PaperRecord:
        return PaperRecord(
            paper_id=pid,
            title=title,
            url=f"https://example.org/{pid.lower()}",
            abstract=abstract,
            source="openalex",
            sources_merged=["openalex"],
            access_type="abstract_only",
            passages=[Passage(passage_id=f"{pid}_S1", paper_id=pid, section="Abstract", text=abstract, page_number=1)],
        )

    specs: List[GapEvalSpec] = [
        # 1. Clearly addressed (2 cases, including one where LLM falsely says Potentially Unexplored)
        GapEvalSpec(
            gap_id="EG1",
            category="1_already_addressed",
            topic="AI-Based Crop Disease Detection",
            gap=ProposedGap(gap_id="EG1", title="Outdoor field lighting crop disease evaluation", description="Lack of outdoor lighting evaluation for crop disease CNNs.", rationale="P1 lab only", evidence_paper_ids=["P1"], evidence_passage_ids=["P1_S1"]),
            expected_status="Already Addressed",
            reason="V1_P1 implements and evaluates outdoor lighting crop disease detection directly.",
            adv_papers=[_adv("V1_P1", "Outdoor Field Crop Disease Detection Under Sunlight Variation", "We implement and evaluate a lightweight CNN for crop disease detection under uncontrolled outdoor field lighting.")],
            adv_statuses={"openalex": "ok"},
            adv_detailed={"openalex": {"state": "SUCCESS_WITH_RESULTS", "results_count": 1}},
            components=[{"component_id": "C1", "statement": "Outdoor lighting crop disease evaluation"}],
            llm_queries=["crop disease detection outdoor field lighting"],
            llm_eval_payload={
                "status": "Potentially Unexplored",
                "confidence_score": 0.9,
                "component_assessments": [{"component_id": "C1", "component_statement": "Outdoor lighting crop disease evaluation", "status": "addressed", "supporting_paper_ids": ["V1_P1"], "supporting_passage_ids": ["V1_P1_S1"], "explanation": "Implemented."}],
                "paper_assessments": [{"paper_id": "V1_P1", "domain_relevance": "direct_evidence", "implementation_status": "implemented_solution", "relation": "directly_addresses", "relevance_explanation": "Directly evaluates outdoor lighting.", "overlap_score": 0.85}],
            },
        ),
        GapEvalSpec(
            gap_id="EG2",
            category="1_already_addressed",
            topic="Federated Learning for Medical Imaging",
            gap=ProposedGap(gap_id="EG2", title="Non-IID client drift mitigation in federated medical imaging", description="No federated medical imaging methods address non-IID client drift.", rationale="P1 reports drift", evidence_paper_ids=["P1"], evidence_passage_ids=["P1_S1"]),
            expected_status="Already Addressed",
            reason="V2_P1 implements FedProx-style drift correction across non-IID hospital imaging cohorts.",
            adv_papers=[_adv("V1_P1", "FedDrift: Client Drift Mitigation for Non-IID Federated Medical Imaging", "We propose and benchmark federated learning with proximal regularization on non-IID multi-hospital MRI and CT scans.")],
            adv_statuses={"openalex": "ok"},
            adv_detailed={"openalex": {"state": "SUCCESS_WITH_RESULTS", "results_count": 1}},
            components=[{"component_id": "C1", "statement": "Non-IID client drift mitigation in federated medical imaging"}],
            llm_queries=["federated learning medical imaging non-IID client drift"],
            llm_eval_payload={
                "status": "Already Addressed",
                "confidence_score": 0.85,
                "component_assessments": [{"component_id": "C1", "component_statement": "Non-IID client drift mitigation", "status": "addressed", "supporting_paper_ids": ["V1_P1"], "supporting_passage_ids": ["V1_P1_S1"], "explanation": "Directly solved."}],
                "paper_assessments": [{"paper_id": "V1_P1", "domain_relevance": "direct_evidence", "implementation_status": "implemented_solution", "relation": "directly_addresses", "relevance_explanation": "Addresses non-IID medical imaging drift.", "overlap_score": 0.88}],
            },
        ),
        # 2. Partially addressed (2 cases)
        GapEvalSpec(
            gap_id="EG3",
            category="2_partially_addressed",
            topic="AI-Based Crop Disease Detection",
            gap=ProposedGap(gap_id="EG3", title="Whole-leaf vs lesion-cropped granularity with standardized benchmark", description="Lack of accuracy comparisons and standardized protocols for whole-leaf vs lesion-cropped disease inputs.", rationale="P1 notes gap", evidence_paper_ids=["P1"], evidence_passage_ids=["P1_S1"]),
            expected_status="Partially Addressed",
            reason="V3_P1 compares lesion cropping vs whole leaf accuracy (C1) but lacks a standardized protocol (C2).",
            adv_papers=[_adv("V1_P1", "Whole Leaf vs Lesion-Cropped Crop Disease Classification", "We compare whole leaf images and cropped lesion regions for tomato disease classification, showing lesion cropping improves accuracy.")],
            adv_statuses={"openalex": "ok"},
            adv_detailed={"openalex": {"state": "SUCCESS_WITH_RESULTS", "results_count": 1}},
            components=[
                {"component_id": "C1", "statement": "Whole-leaf vs lesion-cropped accuracy comparison"},
                {"component_id": "C2", "statement": "Standardized multi-crop granularity benchmark protocol"},
            ],
            llm_queries=["crop disease whole leaf versus lesion cropped"],
            llm_eval_payload={
                "status": "Potentially Unexplored",
                "confidence_score": 0.75,
                "component_assessments": [
                    {"component_id": "C1", "component_statement": "Whole-leaf vs lesion-cropped accuracy comparison", "status": "addressed", "supporting_paper_ids": ["V1_P1"], "supporting_passage_ids": ["V1_P1_S1"], "explanation": "Compared on tomato leaves."},
                    {"component_id": "C2", "component_statement": "Standardized multi-crop granularity benchmark protocol", "status": "insufficiently_investigated", "supporting_paper_ids": [], "supporting_passage_ids": [], "explanation": "No standard protocol."},
                ],
                "paper_assessments": [{"paper_id": "V1_P1", "domain_relevance": "direct_evidence", "implementation_status": "implemented_solution", "relation": "partially_addresses", "relevance_explanation": "Compares tomato whole leaf vs lesion crops.", "overlap_score": 0.65}],
            },
        ),
        GapEvalSpec(
            gap_id="EG4",
            category="2_partially_addressed",
            topic="AI-Based Crop Disease Detection",
            gap=ProposedGap(gap_id="EG4", title="Lesion-localizing XAI with physiological symptom alignment", description="XAI for crop disease lacks lesion localization metrics and botanical symptom validation.", rationale="P1 Grad-CAM only", evidence_paper_ids=["P1"], evidence_passage_ids=["P1_S1"]),
            expected_status="Partially Addressed",
            reason="V4_P1 provides lesion-localization IoU metrics without physiological symptom alignment.",
            adv_papers=[_adv("V1_P1", "Lesion Localization Evaluation of XAI in Plant Disease", "We evaluate Grad-CAM lesion localization using IoU against segmentation masks in crop disease images.")],
            adv_statuses={"openalex": "ok"},
            adv_detailed={"openalex": {"state": "SUCCESS_WITH_RESULTS", "results_count": 1}},
            components=[
                {"component_id": "C1", "statement": "Quantitative lesion localization metrics"},
                {"component_id": "C2", "statement": "Physiological symptom grounding"},
            ],
            llm_queries=["explainable AI crop disease lesion localization"],
            llm_eval_payload={
                "status": "Already Addressed",
                "confidence_score": 0.85,
                "component_assessments": [
                    {"component_id": "C1", "component_statement": "Quantitative lesion localization metrics", "status": "addressed", "supporting_paper_ids": ["V1_P1"], "supporting_passage_ids": ["V1_P1_S1"], "explanation": "Uses IoU."},
                    {"component_id": "C2", "component_statement": "Physiological symptom grounding", "status": "insufficiently_investigated", "supporting_paper_ids": [], "supporting_passage_ids": [], "explanation": "No botanical symptoms."},
                ],
                "paper_assessments": [{"paper_id": "V1_P1", "domain_relevance": "direct_evidence", "implementation_status": "implemented_solution", "relation": "directly_addresses", "relevance_explanation": "Evaluates lesion localization.", "overlap_score": 0.6}],
            },
        ),
        # 3. Contextual or adjacent research only (2 cases)
        GapEvalSpec(
            gap_id="EG5",
            category="3_contextual_only",
            topic="AI-Based Crop Disease Detection",
            gap=ProposedGap(gap_id="EG5", title="Physiology-aligned XAI for botanical plant symptoms", description="Lack of XAI grounded in physiological plant disease symptoms.", rationale="P1 lacks XAI", evidence_paper_ids=["P1"], evidence_passage_ids=["P1_S1"]),
            expected_status="Insufficient Evidence",
            reason="General Grad-CAM XAI paper without localization or physiological symptom grounding is contextual_only -> Insufficient Evidence.",
            adv_papers=[_adv("V1_P1", "Grad-CAM Visualization for Tomato Leaf Disease", "We apply standard Grad-CAM heatmaps to visualize CNN crop disease predictions.")],
            adv_statuses={"openalex": "ok"},
            adv_detailed={"openalex": {"state": "SUCCESS_WITH_RESULTS", "results_count": 1}},
            components=[{"component_id": "C1", "statement": "Physiology-aligned XAI"}],
            llm_queries=["explainable AI crop disease Grad-CAM"],
            llm_eval_payload={
                "status": "Potentially Unexplored",
                "confidence_score": 0.8,
                "component_assessments": [{"component_id": "C1", "component_statement": "Physiology-aligned XAI", "status": "insufficiently_investigated", "supporting_paper_ids": [], "supporting_passage_ids": [], "explanation": "Only Grad-CAM."}],
                "paper_assessments": [{"paper_id": "V1_P1", "domain_relevance": "direct_evidence", "implementation_status": "implemented_solution", "relation": "partially_addresses", "relevance_explanation": "Applies Grad-CAM.", "overlap_score": 0.5}],
            },
        ),
        GapEvalSpec(
            gap_id="EG6",
            category="3_contextual_only",
            topic="Clinical LLM Summarization",
            gap=ProposedGap(gap_id="EG6", title="Automated dosage hallucination verification in clinical LLM discharge summaries", description="Clinical LLM discharge summarizers lack deterministic dosage verification against EHR orders.", rationale="P1 omits dosage check", evidence_paper_ids=["P1"], evidence_passage_ids=["P1_S1"]),
            expected_status="Insufficient Evidence",
            reason="Only 1 contextual paper discussing general clinical NLP trends without implementing dosage verification.",
            adv_papers=[_adv("V1_P1", "Challenges of Large Language Models in Clinical Documentation", "We survey broad opportunities and risks of clinical LLM deployment in hospital workflows.")],
            adv_statuses={"openalex": "ok"},
            adv_detailed={"openalex": {"state": "SUCCESS_WITH_RESULTS", "results_count": 1}},
            components=[{"component_id": "C1", "statement": "Deterministic dosage verification against EHR"}],
            llm_queries=["clinical LLM discharge summary dosage verification"],
            llm_eval_payload={
                "status": "Potentially Unexplored",
                "confidence_score": 0.8,
                "component_assessments": [{"component_id": "C1", "component_statement": "Deterministic dosage verification against EHR", "status": "insufficiently_investigated", "supporting_paper_ids": [], "supporting_passage_ids": [], "explanation": "Contextual survey only."}],
                "paper_assessments": [{"paper_id": "V1_P1", "domain_relevance": "related_domain", "implementation_status": "contextual", "relation": "contextual_only", "relevance_explanation": "General clinical LLM survey.", "overlap_score": 0.25}],
            },
        ),
        # 4. Insufficient evidence (2 cases: zero retrieved & rate-limited failure)
        GapEvalSpec(
            gap_id="EG7",
            category="4_insufficient_evidence",
            topic="AI-Based Crop Disease Detection",
            gap=ProposedGap(gap_id="EG7", title="Sub-surface root pathogen acoustic sensing", description="No acoustic sensing models detect sub-surface root pathogens.", rationale="P1 surface only", evidence_paper_ids=["P1"], evidence_passage_ids=["P1_S1"]),
            expected_status="Insufficient Evidence",
            reason="0 relevant papers retrieved after completed search -> Insufficient Evidence (must not claim Potentially Unexplored).",
            adv_papers=[],
            adv_statuses={"openalex": "ok", "semantic_scholar": "ok", "arxiv": "ok"},
            adv_detailed={"openalex": {"state": "SUCCESS_ZERO_RESULTS", "results_count": 0}, "semantic_scholar": {"state": "SUCCESS_ZERO_RESULTS", "results_count": 0}, "arxiv": {"state": "SUCCESS_ZERO_RESULTS", "results_count": 0}},
            components=[{"component_id": "C1", "statement": "Acoustic sensing for root pathogens"}],
            llm_queries=["crop root pathogen acoustic sensing"],
            llm_eval_payload={},
        ),
        GapEvalSpec(
            gap_id="EG8",
            category="4_insufficient_evidence",
            topic="AI-Based Crop Disease Detection",
            gap=ProposedGap(gap_id="EG8", title="Cross-continent fungal spore drift forecasting", description="No deep models forecast inter-continental fungal spore drift.", rationale="P1 local only", evidence_paper_ids=["P1"], evidence_passage_ids=["P1_S1"]),
            expected_status="Insufficient Evidence",
            reason="0 relevant papers and S2 rate-limited -> Insufficient Evidence (extraction_failed).",
            adv_papers=[],
            adv_statuses={"openalex": "ok", "semantic_scholar": "http_429", "arxiv": "ok"},
            adv_detailed={"openalex": {"state": "SUCCESS_ZERO_RESULTS", "results_count": 0}, "semantic_scholar": {"state": "RATE_LIMITED", "results_count": 0, "retry_after_seconds": 15.0}, "arxiv": {"state": "SUCCESS_ZERO_RESULTS", "results_count": 0}},
            components=[{"component_id": "C1", "statement": "Cross-continent fungal spore forecasting"}],
            llm_queries=["fungal spore drift crop disease forecasting"],
            llm_eval_payload={},
        ),
        # 5. Potentially unexplored within defined corpus (1 case: >=2 direct_evidence relevant papers confirming open gap)
        GapEvalSpec(
            gap_id="EG9",
            category="5_potentially_unexplored_in_corpus",
            topic="AI-Based Crop Disease Detection",
            gap=ProposedGap(gap_id="EG9", title="Zero-shot cross-species crop disease severity calibration", description="Zero-shot severity calibration across unseen crop species remains unexplored.", rationale="P1 single species", evidence_paper_ids=["P1"], evidence_passage_ids=["P1_S1"]),
            expected_status="Potentially Unexplored",
            reason="2 direct-domain papers explicitly confirm zero-shot cross-species severity calibration remains unexplored.",
            adv_papers=[
                _adv("V1_P1", "Cross-Species Crop Disease Detection Review", "Crop disease detection across unseen crop species remains unexplored and zero-shot severity calibration is an open problem for future work."),
                _adv("V1_P2", "Domain Generalization in Crop Disease Recognition", "Existing crop disease models suffer from lack of cross-species severity calibration and zero-shot generalization remains unexplored."),
            ],
            adv_statuses={"openalex": "ok"},
            adv_detailed={"openalex": {"state": "SUCCESS_WITH_RESULTS", "results_count": 2}},
            components=[{"component_id": "C1", "statement": "Zero-shot cross-species severity calibration"}],
            llm_queries=["crop disease zero-shot cross-species severity calibration"],
            llm_eval_payload={
                "status": "Potentially Unexplored",
                "confidence_score": 0.72,
                "component_assessments": [{"component_id": "C1", "component_statement": "Zero-shot cross-species severity calibration", "status": "insufficiently_investigated", "supporting_paper_ids": [], "supporting_passage_ids": [], "explanation": "Confirmed open."}],
                "paper_assessments": [
                    {"paper_id": "V1_P1", "domain_relevance": "direct_evidence", "implementation_status": "contextual", "relation": "contextual_only", "relevance_explanation": "Notes problem remains open.", "overlap_score": 0.35},
                    {"paper_id": "V1_P2", "domain_relevance": "direct_evidence", "implementation_status": "contextual", "relation": "contextual_only", "relevance_explanation": "Confirms severity calibration unexplored.", "overlap_score": 0.30},
                ],
            },
        ),
        # 8. Similar terminology but different research problem (2 cases: 1 UAV profile-guarded, 1 uncovered domain stress-test)
        GapEvalSpec(
            gap_id="EG10",
            category="8_similar_terminology_different_problem",
            topic="AI-Based Crop Disease Detection",
            gap=ProposedGap(gap_id="EG10", title="Automated UAV multispectral crop disease severity thresholding", description="Automated threshold selection on UAV multispectral vegetation indices for crop disease severity.", rationale="P1 manual threshold", evidence_paper_ids=["P1"], evidence_passage_ids=["P1_S1"]),
            expected_status="Insufficient Evidence",
            reason="Retrieved UAV multispectral paper focuses on irrigation water-status rather than crop disease thresholding.",
            adv_papers=[_adv("V1_P1", "UAV Multispectral Vegetation Indices for Irrigation Water Status", "We use UAV multispectral imagery and vegetation index thresholding to schedule crop irrigation and monitor soil moisture.")],
            adv_statuses={"openalex": "ok"},
            adv_detailed={"openalex": {"state": "SUCCESS_WITH_RESULTS", "results_count": 1}},
            components=[{"component_id": "C1", "statement": "Automated UAV crop disease thresholding"}],
            llm_queries=["UAV multispectral vegetation index crop disease thresholding"],
            llm_eval_payload={
                "status": "Already Addressed",
                "confidence_score": 0.85,
                "component_assessments": [{"component_id": "C1", "component_statement": "Automated UAV crop disease thresholding", "status": "addressed", "supporting_paper_ids": ["V1_P1"], "supporting_passage_ids": ["V1_P1_S1"], "explanation": "Uses UAV thresholding."}],
                "paper_assessments": [{"paper_id": "V1_P1", "domain_relevance": "direct_evidence", "implementation_status": "implemented_solution", "relation": "directly_addresses", "relevance_explanation": "UAV multispectral thresholding.", "overlap_score": 0.7}],
            },
        ),
        GapEvalSpec(
            gap_id="EG11",
            category="8_similar_terminology_different_problem",
            topic="Clinical LLM Summarization",
            gap=ProposedGap(gap_id="EG11", title="Medication dosage temporal consistency in clinical LLM discharge summaries", description="Clinical LLMs lack temporal dosage verification across longitudinal discharge notes.", rationale="P1 single visit", evidence_paper_ids=["P1"], evidence_passage_ids=["P1_S1"]),
            expected_status="Insufficient Evidence",
            reason="Retrieved paper shares 'clinical LLM discharge summaries' terminology but addresses billing ICD-10 code prediction, NOT dosage temporal consistency.",
            adv_papers=[_adv("V1_P1", "Clinical LLM Discharge Summary ICD-10 Billing Code Prediction", "We implement a clinical LLM pipeline over longitudinal discharge summaries to automate ICD-10 medical billing code assignment.")],
            adv_statuses={"openalex": "ok"},
            adv_detailed={"openalex": {"state": "SUCCESS_WITH_RESULTS", "results_count": 1}},
            components=[{"component_id": "C1", "statement": "Temporal dosage consistency verification"}],
            llm_queries=["clinical LLM discharge summaries longitudinal dosage"],
            llm_eval_payload={
                "status": "Already Addressed",
                "confidence_score": 0.8,
                "component_assessments": [{"component_id": "C1", "component_statement": "Temporal dosage consistency verification", "status": "addressed", "supporting_paper_ids": ["V1_P1"], "supporting_passage_ids": ["V1_P1_S1"], "explanation": "Uses longitudinal discharge summaries."}],
                "paper_assessments": [{"paper_id": "V1_P1", "domain_relevance": "direct_evidence", "implementation_status": "implemented_solution", "relation": "directly_addresses", "relevance_explanation": "Uses clinical LLM on longitudinal discharge summaries.", "overlap_score": 0.72}],
            },
            is_alignment_case=True,
            is_direct_vs_contextual_case=True,
        ),
        # Step 1C.1 additional research-problem alignment evaluation cases
        GapEvalSpec(
            gap_id="EG12",
            category="9_off_domain_modality_mismatch",
            topic="Clinical LLM Summarization",
            gap=ProposedGap(gap_id="EG12", title="Discharge note medication reconciliation in clinical LLMs", description="Clinical LLMs lack structured medication reconciliation across discharge notes.", rationale="P1 omits reconciliation", evidence_paper_ids=["P1"], evidence_passage_ids=["P1_S1"]),
            expected_status="Insufficient Evidence",
            reason="Medical image classification paper (chest X-ray CNN) is off-domain for clinical text summarization.",
            adv_papers=[_adv("V1_P1", "Chest X-Ray Pneumonia Classification Using ResNet-50", "We train ResNet-50 on thoracic radiograph images to classify pneumonia.")],
            adv_statuses={"openalex": "ok"},
            adv_detailed={"openalex": {"state": "SUCCESS_WITH_RESULTS", "results_count": 1}},
            components=[{"component_id": "C1", "statement": "Discharge note medication reconciliation"}],
            llm_queries=["clinical discharge medication reconciliation"],
            llm_eval_payload={
                "status": "Already Addressed",
                "confidence_score": 0.8,
                "component_assessments": [{"component_id": "C1", "component_statement": "Medication reconciliation", "status": "addressed", "supporting_paper_ids": ["V1_P1"], "supporting_passage_ids": ["V1_P1_S1"], "explanation": "Medical domain."}],
                "paper_assessments": [{"paper_id": "V1_P1", "domain_relevance": "direct_evidence", "implementation_status": "implemented_solution", "relation": "directly_addresses", "relevance_explanation": "Medical CNN.", "overlap_score": 0.5}],
            },
            is_alignment_case=True,
            is_direct_vs_contextual_case=True,
        ),
        GapEvalSpec(
            gap_id="EG13",
            category="10_equivalent_problem_different_terminology",
            topic="Federated Learning for Medical Imaging",
            gap=ProposedGap(gap_id="EG13", title="Non-IID client drift mitigation across hospital imaging sites", description="Lack of client drift mitigation under non-IID hospital data partitions.", rationale="P1 shows drift", evidence_paper_ids=["P1"], evidence_passage_ids=["P1_S1"]),
            expected_status="Already Addressed",
            reason="Paper addresses the exact same underlying problem (decentralized hospital MRI under heterogeneous distribution divergence) using synonym terminology.",
            adv_papers=[_adv("V1_P1", "Decentralized Hospital MRI Training under Heterogeneous Distribution Divergence", "We propose proximal regularization to handle heterogeneous distribution divergence across decentralized hospital MRI cohorts.")],
            adv_statuses={"openalex": "ok"},
            adv_detailed={"openalex": {"state": "SUCCESS_WITH_RESULTS", "results_count": 1}},
            components=[{"component_id": "C1", "statement": "Mitigate distribution shift across decentralized hospital imaging cohorts"}],
            llm_queries=["decentralized hospital MRI heterogeneous distribution divergence"],
            llm_eval_payload={
                "status": "Already Addressed",
                "confidence_score": 0.85,
                "component_assessments": [{"component_id": "C1", "component_statement": "Mitigate distribution shift across decentralized hospital imaging cohorts", "status": "addressed", "supporting_paper_ids": ["V1_P1"], "supporting_passage_ids": ["V1_P1_S1"], "explanation": "Addresses heterogeneous divergence across decentralized hospital cohorts."}],
                "paper_assessments": [{"paper_id": "V1_P1", "domain_relevance": "direct_evidence", "implementation_status": "implemented_solution", "relation": "directly_addresses", "relevance_explanation": "Directly solves heterogeneous hospital divergence.", "overlap_score": 0.82}],
            },
            is_alignment_case=True,
            is_direct_vs_contextual_case=True,
        ),
        GapEvalSpec(
            gap_id="EG14",
            category="8_similar_terminology_different_problem",
            topic="AI-Based Crop Disease Detection",
            gap=ProposedGap(gap_id="EG14", title="Fine-grained lesion segmentation for leaf disease grading", description="Lack of pixel-level lesion segmentation models for grading crop leaf diseases.", rationale="P1 whole image only", evidence_paper_ids=["P1"], evidence_passage_ids=["P1_S1"]),
            expected_status="Insufficient Evidence",
            reason="Retrieved paper shares 'crop disease' terminology but targets regional yield forecasting from weather logs, not leaf lesion segmentation.",
            adv_papers=[_adv("V1_P1", "Regional Crop Disease Yield Forecasting Using Weather Time Series", "We predict seasonal crop yield losses from regional rainfall and temperature logs.")],
            adv_statuses={"openalex": "ok"},
            adv_detailed={"openalex": {"state": "SUCCESS_WITH_RESULTS", "results_count": 1}},
            components=[{"component_id": "C1", "statement": "Pixel-level leaf lesion segmentation"}],
            llm_queries=["crop disease leaf lesion segmentation"],
            llm_eval_payload={
                "status": "Already Addressed",
                "confidence_score": 0.78,
                "component_assessments": [{"component_id": "C1", "component_statement": "Pixel-level leaf lesion segmentation", "status": "addressed", "supporting_paper_ids": ["V1_P1"], "supporting_passage_ids": ["V1_P1_S1"], "explanation": "Forecasts crop yield."}],
                "paper_assessments": [{"paper_id": "V1_P1", "domain_relevance": "direct_evidence", "implementation_status": "implemented_solution", "relation": "directly_addresses", "relevance_explanation": "Crop disease yield prediction.", "overlap_score": 0.65}],
            },
            is_alignment_case=True,
            is_direct_vs_contextual_case=True,
        ),
        GapEvalSpec(
            gap_id="EG15",
            category="11_cross_domain_methodological_contribution",
            topic="AI-Based Crop Disease Detection",
            gap=ProposedGap(gap_id="EG15", title="Illumination-invariant representation learning for outdoor crop disease under sunlight shifts", description="Crop disease detectors need illumination-invariant feature alignment for outdoor sunlight shifts and edge quantization.", rationale="P1 studio lighting only", evidence_paper_ids=["P1"], evidence_passage_ids=["P1_S1"]),
            expected_status="Partially Addressed",
            reason="Genuinely relevant cross-domain vision paper solves illumination-invariant feature alignment under outdoor sunlight shifts (C1) while leaving crop-disease edge quantization open (C2).",
            adv_papers=[_adv("V1_P1", "Illumination-Invariant Feature Alignment for Outdoor Vision", "We learn illumination-invariant representations for outdoor scenes under harsh sunlight shifts and domain shift.")],
            adv_statuses={"openalex": "ok"},
            adv_detailed={"openalex": {"state": "SUCCESS_WITH_RESULTS", "results_count": 1}},
            components=[
                {"component_id": "C1", "statement": "Illumination-invariant representation learning under outdoor sunlight shifts"},
                {"component_id": "C2", "statement": "Crop-disease edge quantization"},
            ],
            llm_queries=["illumination invariant feature alignment outdoor vision"],
            llm_eval_payload={
                "status": "Partially Addressed",
                "confidence_score": 0.75,
                "component_assessments": [
                    {"component_id": "C1", "component_statement": "Illumination-invariant representation learning under outdoor sunlight shifts", "status": "addressed", "supporting_paper_ids": ["V1_P1"], "supporting_passage_ids": ["V1_P1_S1"], "explanation": "Addresses outdoor illumination-invariant alignment."},
                    {"component_id": "C2", "component_statement": "Crop-disease edge quantization", "status": "insufficiently_investigated", "supporting_paper_ids": [], "supporting_passage_ids": [], "explanation": "No edge quantization."},
                ],
                "paper_assessments": [{"paper_id": "V1_P1", "domain_relevance": "related_domain", "implementation_status": "implemented_solution", "relation": "partially_addresses", "relevance_explanation": "Cross-domain outdoor illumination-invariant alignment.", "overlap_score": 0.65}],
            },
            is_alignment_case=True,
            is_direct_vs_contextual_case=True,
        ),
        GapEvalSpec(
            gap_id="EG16",
            category="12_insufficient_equivalence_evidence",
            topic="Clinical LLM Summarization",
            gap=ProposedGap(gap_id="EG16", title="Structured FHIR alignment for clinical LLM discharge summaries", description="Clinical LLMs lack FHIR resource schema validation in discharge summaries.", rationale="P1 free text only", evidence_paper_ids=["P1"], evidence_passage_ids=["P1_S1"]),
            expected_status="Insufficient Evidence",
            reason="Vague retrieved paper provides insufficient task-level evidence to establish equivalence with FHIR schema validation.",
            adv_papers=[_adv("V1_P1", "Neural Language Processing in Modern Hospital Workflows", "We discuss opportunities for neural language models in healthcare documentation.")],
            adv_statuses={"openalex": "ok"},
            adv_detailed={"openalex": {"state": "SUCCESS_WITH_RESULTS", "results_count": 1}},
            components=[{"component_id": "C1", "statement": "FHIR schema validation in discharge summaries"}],
            llm_queries=["clinical LLM FHIR discharge summary validation"],
            llm_eval_payload={
                "status": "Already Addressed",
                "confidence_score": 0.75,
                "component_assessments": [{"component_id": "C1", "component_statement": "FHIR schema validation", "status": "addressed", "supporting_paper_ids": ["V1_P1"], "supporting_passage_ids": ["V1_P1_S1"], "explanation": "Healthcare documentation."}],
                "paper_assessments": [{"paper_id": "V1_P1", "domain_relevance": "related_domain", "implementation_status": "implemented_solution", "relation": "directly_addresses", "relevance_explanation": "Discusses healthcare documentation.", "overlap_score": 0.3}],
            },
            is_alignment_case=True,
            is_direct_vs_contextual_case=True,
        ),
        GapEvalSpec(
            gap_id="EG17",
            category="3_contextual_only",
            topic="Autonomous LiDAR Perception",
            gap=ProposedGap(gap_id="EG17", title="LiDAR snow-occlusion intensity recalibration in winter driving", description="Autonomous LiDAR perception lacks real-time snow-occlusion intensity recalibration.", rationale="P1 clear weather only", evidence_paper_ids=["P1"], evidence_passage_ids=["P1_S1"]),
            expected_status="Insufficient Evidence",
            reason="Contextual overview of autonomous driving sensors does not address snow-occlusion intensity recalibration.",
            adv_papers=[_adv("V1_P1", "Survey of Autonomous Driving Sensor Suites", "We review camera, radar, and LiDAR hardware configurations in autonomous vehicles.")],
            adv_statuses={"openalex": "ok"},
            adv_detailed={"openalex": {"state": "SUCCESS_WITH_RESULTS", "results_count": 1}},
            components=[{"component_id": "C1", "statement": "LiDAR snow-occlusion intensity recalibration"}],
            llm_queries=["autonomous LiDAR snow occlusion recalibration"],
            llm_eval_payload={
                "status": "Potentially Unexplored",
                "confidence_score": 0.7,
                "component_assessments": [{"component_id": "C1", "component_statement": "LiDAR snow-occlusion recalibration", "status": "insufficiently_investigated", "supporting_paper_ids": [], "supporting_passage_ids": [], "explanation": "Hardware review only."}],
                "paper_assessments": [{"paper_id": "V1_P1", "domain_relevance": "related_domain", "implementation_status": "contextual", "relation": "contextual_only", "relevance_explanation": "Sensor hardware survey.", "overlap_score": 0.25}],
            },
            is_alignment_case=True,
            is_direct_vs_contextual_case=True,
        ),
    ]

    results: List[Dict[str, Any]] = []
    for spec in specs:
        async def fake_disc(queries, **kwargs):
            return (
                spec.adv_papers,
                len(spec.adv_papers),
                0,
                {"openalex": len(spec.adv_papers)},
                spec.adv_statuses,
                0,
                len(spec.adv_papers),
                spec.adv_detailed,
            )

        async def fake_verify(papers):
            return papers

        async def fake_enrich(papers, **kwargs):
            return papers

        async def fake_complete(self, system_prompt, user_prompt, json_mode=False, max_tokens=4096):
            if '"queries"' in user_prompt:
                return json.dumps({"components": spec.components, "queries": spec.llm_queries})
            return json.dumps(spec.llm_eval_payload)

        monkeypatch.setattr(val_mod, "discover_papers", fake_disc)
        monkeypatch.setattr(val_mod, "verify_paper_metadata", fake_verify)
        monkeypatch.setattr(val_mod, "enrich_paper_passages", fake_enrich)
        monkeypatch.setattr(LLMClient, "complete", fake_complete)

        out = await run_gap_validator_agent(
            {
                "request": AnalysisRequest(topic=spec.topic, fetch_pdfs=False, max_gaps=2),
                "llm_client": LLMClient(LLMConfig(provider="openai", model="gpt-4o-mini")),
                "emit": noop_emit,
                "papers": [init_paper],
                "proposed_gaps": [spec.gap],
                "agent_timings": {},
            }
        )
        vg = out["validated_gaps"][0]
        results.append(
            {
                "gap_id": spec.gap_id,
                "category": spec.category,
                "expected_status": spec.expected_status,
                "predicted_status": vg.status,
                "correct": vg.status == spec.expected_status,
                "search_outcome_status": vg.search_outcome_status,
                "reason": spec.reason,
                "is_alignment_case": spec.is_alignment_case,
                "is_direct_vs_contextual_case": spec.is_direct_vs_contextual_case or spec.category in {
                    "1_already_addressed", "2_partially_addressed", "3_contextual_only", "8_similar_terminology_different_problem"
                },
            }
        )

    # Also test Categories 6 & 7 (fabricated quote + invalid passage ID in Agent 4 gap_identifier)
    vs = PassageVectorStore(embedding_mode="tfidf_faiss")
    await vs.build(init_paper.passages)

    async def fake_gap_id_complete(self, system_prompt, user_prompt, json_mode=False, max_tokens=4096):
        return json.dumps(
            {
                "proposed_gaps": [
                    {
                        "gap_id": "G_FAB",
                        "title": "Gap with fabricated quote",
                        "description": "Tests fabricated quote handling",
                        "rationale": "Test",
                        "evidence_paper_ids": ["P1"],
                        "evidence_passage_ids": ["P1_S1"],
                        "evidence_quotes": ["Non-existent fabricated quote"],
                        "initial_confidence": 0.7,
                    },
                    {
                        "gap_id": "G_INV",
                        "title": "Gap with invalid passage reference",
                        "description": "Tests invalid passage ID handling",
                        "rationale": "Test",
                        "evidence_paper_ids": ["P1"],
                        "evidence_passage_ids": ["P1_S404"],
                        "evidence_quotes": [],
                        "initial_confidence": 0.6,
                    },
                ]
            }
        )

    monkeypatch.setattr(LLMClient, "complete", fake_gap_id_complete)
    gap_id_out = await run_gap_identifier_agent(
        {
            "run_id": "step1c_gapid",
            "request": AnalysisRequest(topic="AI-Based Crop Disease Detection", max_gaps=4),
            "papers": [init_paper],
            "extractions": [
                PaperExtraction(
                    paper_id="P1",
                    title=init_paper.title,
                    url=init_paper.url,
                    access_type="full_text_pdf",
                    problem_addressed="Lab crop disease",
                )
            ],
            "comparative_analysis": ComparativeAnalysis(),
            "vector_store": vs,
            "llm_client": LLMClient(LLMConfig(provider="openai", model="gpt-4o-mini")),
            "emit": noop_emit,
            "agent_timings": {},
        }
    )
    g_fab, g_inv = gap_id_out["proposed_gaps"]
    proposal_integrity = {
        "fabricated_quote_rejected": g_fab.evidence_passage_ids == [] and g_fab.evidence_quotes == [] and g_fab.provenance_refs[0].valid is False,
        "invalid_passage_flagged": g_inv.evidence_passage_ids == [] and g_inv.provenance_refs[0].valid is False and "invalid_passage:P1_S404" in g_inv.invalid_references,
    }

    # Compute Priority 5 metrics over the 11 validation classification cases
    labels = ["Already Addressed", "Partially Addressed", "Potentially Unexplored", "Insufficient Evidence"]
    cm: Dict[str, Dict[str, int]] = {t: {p: 0 for p in labels} for t in labels}
    for r in results:
        cm[r["expected_status"]][r["predicted_status"]] += 1

    per_class: Dict[str, Dict[str, Any]] = {}
    for lbl in labels:
        tp = cm[lbl][lbl]
        fp = sum(cm[t][lbl] for t in labels if t != lbl)
        fn = sum(cm[lbl][p] for p in labels if p != lbl)
        support = tp + fn
        prec = round(tp / (tp + fp), 4) if (tp + fp) > 0 else None
        rec = round(tp / support, 4) if support > 0 else None
        f1 = (
            round((2 * prec * rec) / (prec + rec), 4)
            if (prec is not None and rec is not None and (prec + rec) > 0)
            else None
        )
        per_class[lbl] = {
            "support": support,
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "precision": prec,
            "recall": rec,
            "f1": f1,
        }

    addr_or_part = [r for r in results if r["expected_status"] in {"Already Addressed", "Partially Addressed"}]
    fnr_num = sum(1 for r in addr_or_part if r["predicted_status"] == "Potentially Unexplored")
    fnr_den = len(addr_or_part)
    fnr = round(fnr_num / fnr_den, 4) if fnr_den > 0 else None

    already_cases = [r for r in results if r["expected_status"] == "Already Addressed"]
    already_det_num = sum(1 for r in already_cases if r["predicted_status"] == "Already Addressed")
    already_det_den = len(already_cases)
    already_det_rate = (
        round(already_det_num / already_det_den, 4) if already_det_den > 0 else None
    )
    insuff_cases = [r for r in results if r["expected_status"] == "Insufficient Evidence"]
    insuff_num = sum(1 for r in insuff_cases if r["predicted_status"] == "Insufficient Evidence")
    insuff_den = len(insuff_cases)
    insuff_rate = (
        round(insuff_num / insuff_den, 4) if insuff_den > 0 else None
    )
    dvc_cases = [r for r in results if r.get("is_direct_vs_contextual_case")]
    dvc_num = sum(1 for r in dvc_cases if r["correct"])
    dvc_den = len(dvc_cases)
    dvc_acc = round(dvc_num / dvc_den, 4) if dvc_den > 0 else None

    align_cases = [r for r in results if r.get("is_alignment_case")]
    align_num = sum(1 for r in align_cases if r["correct"])
    align_den = len(align_cases)
    align_acc = round(align_num / align_den, 4) if align_den > 0 else None

    return {
        "dataset_size": len(results) + 2,
        "validation_cases": len(results),
        "proposal_integrity_cases": 2,
        "proposal_integrity": proposal_integrity,
        "accuracy": round(sum(1 for r in results if r["correct"]) / len(results), 4),
        "per_class": per_class,
        "confusion_matrix": cm,
        "false_novelty_rate": {"numerator": fnr_num, "denominator": fnr_den, "rate": fnr},
        "already_addressed_detection_rate": {
            "numerator": already_det_num,
            "denominator": already_det_den,
            "rate": already_det_rate,
        },
        "insufficient_evidence_classification_rate": {
            "numerator": insuff_num,
            "denominator": insuff_den,
            "rate": insuff_rate,
        },
        "direct_vs_contextual_accuracy": {
            "numerator": dvc_num,
            "denominator": dvc_den,
            "rate": dvc_acc,
        },
        "research_problem_alignment_accuracy": {
            "numerator": align_num,
            "denominator": align_den,
            "rate": align_acc,
        },
        "failures": [r for r in results if not r["correct"]],
        "results": results,
    }


# ---------------------------------------------------------------------------
# STEP 2: Extended NLI, Clause-Level Verification & Calibration Evaluation
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Step2NLIEvalExample:
    example_id: str
    tags: Tuple[str, ...]
    passage: Passage
    claim: str
    quote: str
    expected_outcome: str  # supported | partially_supported | contradicted | unverified_insufficient_evidence
    expected_nli_class: str  # entailment | contradiction | neutral (single-passage relation or primary)
    reason: str
    extra_passages: Tuple[Passage, ...] = ()


def build_step2_nli_evaluation_dataset() -> List[Step2NLIEvalExample]:
    """Build 50 manually authored Step 2 claim-to-passage examples spanning all required categories."""
    examples: List[Step2NLIEvalExample] = []

    def _add(
        eid: str,
        tags: Tuple[str, ...],
        pid: str,
        text: str,
        claim: str,
        quote: str,
        expected_outcome: str,
        expected_nli_class: str,
        reason: str,
        section: str = "Results",
    ) -> None:
        examples.append(
            Step2NLIEvalExample(
                example_id=eid,
                tags=tags,
                passage=Passage(
                    passage_id=pid,
                    paper_id="S2_P1",
                    section=section,
                    text=text,
                    page_number=4,
                    block_type="narrative",
                ),
                claim=claim,
                quote=quote,
                expected_outcome=expected_outcome,
                expected_nli_class=expected_nli_class,
                reason=reason,
            )
        )

    # --- Group A: 10 Valid Scientific Paraphrases ---
    _add(
        "S2-01",
        ("claim_pair", "valid_paraphrase"),
        "S2_P1_S1",
        "Our transformer achieves 21.80 BLEU-4 on PHOENIX14T, outperforming LSTM baselines at 16 ms latency.",
        "The proposed transformer surpasses LSTM baselines with 21.80 BLEU-4 on PHOENIX14T at 16 ms latency.",
        "Our transformer achieves 21.80 BLEU-4 on PHOENIX14T, outperforming LSTM baselines at 16 ms latency.",
        "supported",
        "entailment",
        "Accurate paraphrase preserving all metrics, dataset, and baseline comparison.",
    )
    _add(
        "S2-02",
        ("claim_pair", "valid_paraphrase"),
        "S2_P1_S2",
        "Performance degrades under severe occlusion and noisy backgrounds in uncontrolled outdoor scenes.",
        "Accuracy drops when severe occlusion and background noise occur in outdoor scenes.",
        "Performance degrades under severe occlusion and noisy backgrounds in uncontrolled outdoor scenes.",
        "supported",
        "entailment",
        "Faithful negative-finding paraphrase.",
    )
    _add(
        "S2-03",
        ("claim_pair", "valid_paraphrase"),
        "S2_P1_S3",
        "Cross-view geometric filtering reduces occlusion degradation across multi-camera tracking sequences.",
        "Multi-camera occlusion degradation decreases when cross-view geometric filtering is applied.",
        "Cross-view geometric filtering reduces occlusion degradation across multi-camera tracking sequences.",
        "supported",
        "entailment",
        "Valid passive/intransitive paraphrase of mitigation relationship.",
    )
    _add(
        "S2-04",
        ("claim_pair", "valid_paraphrase"),
        "S2_P1_S4",
        "Adding temporal attention reduces occlusion degradation by 12.4% on outdoor benchmarks.",
        "Incorporating temporal attention mitigates accuracy loss from occlusion by 12.4% in outdoor tests.",
        "Adding temporal attention reduces occlusion degradation by 12.4% on outdoor benchmarks.",
        "supported",
        "entailment",
        "Accurate quantitative causal paraphrase.",
    )
    _add(
        "S2-05",
        ("claim_pair", "valid_paraphrase"),
        "S2_P1_S5",
        "Our lightweight MobileNetV3 achieves 91.4% macro F1 on PlantVillage under controlled studio illumination.",
        "MobileNetV3 reaches 91.4% macro F1 on studio-lit PlantVillage images.",
        "Our lightweight MobileNetV3 achieves 91.4% macro F1 on PlantVillage under controlled studio illumination.",
        "supported",
        "entailment",
        "Valid paraphrase preserving model, metric, percentage, and dataset.",
    )
    _add(
        "S2-06",
        ("claim_pair", "valid_paraphrase"),
        "S2_P1_S6",
        "Decentralized hospital cohorts trained MRI segmentation without centralizing patient scans under scanner drift.",
        "Federated clinical cohorts trained MRI segmentation without centralizing patient scans under scanner shift.",
        "Decentralized hospital cohorts trained MRI segmentation without centralizing patient scans under scanner drift.",
        "supported",
        "entailment",
        "Synonym paraphrase across decentralized/federated and drift/shift.",
    )
    _add(
        "S2-07",
        ("claim_pair", "valid_paraphrase"),
        "S2_P1_S7",
        "Quantized INT8 weights lowered memory footprint by 40% while maintaining 89.2% validation accuracy.",
        "INT8 weight quantization reduced memory overhead by 40% and maintained 89.2% validation accuracy.",
        "Quantized INT8 weights lowered memory footprint by 40% while maintaining 89.2% validation accuracy.",
        "supported",
        "entailment",
        "Accurate paraphrase across both supported clauses.",
    )
    _add(
        "S2-08",
        ("claim_pair", "valid_paraphrase"),
        "S2_P1_S8",
        "Deterministic schema validation prevents malformed JSON outputs across clinical discharge pipelines.",
        "Schema verification blocks invalid JSON outputs across hospital discharge pipelines.",
        "Deterministic schema validation prevents malformed JSON outputs across clinical discharge pipelines.",
        "supported",
        "entailment",
        "Synonym paraphrase preserving mechanism and clinical pipeline scope.",
    )
    _add(
        "S2-09",
        ("claim_pair", "valid_paraphrase"),
        "S2_P1_S9",
        "Explainable AI attribution aligns with dermatological lesion margins across 320 patient biopsies.",
        "AI saliency attribution aligns with lesion margins over 320 dermatological patient biopsies.",
        "Explainable AI attribution aligns with dermatological lesion margins across 320 patient biopsies.",
        "supported",
        "entailment",
        "Preserves short acronym AI with matching sample count 320.",
    )
    _add(
        "S2-10",
        ("claim_pair", "valid_paraphrase"),
        "S2_P1_S10",
        "Cross-lingual transfer enhances sign translation recall on low-resource vocabularies.",
        "Multilingual transfer improves sign translation recall on low-resource vocabularies.",
        "Cross-lingual transfer enhances sign translation recall on low-resource vocabularies.",
        "supported",
        "entailment",
        "Valid synonym paraphrase preserving mechanism and metric.",
    )

    # --- Group B: 10 Multi-Clause Claims ---
    _add(
        "S2-11",
        ("claim_pair", "multi_clause"),
        "S2_P1_S11",
        "The proposed model improved classification accuracy on DatasetAlpha.",
        "The proposed model improved classification accuracy and reduced computational cost on DatasetAlpha.",
        "The proposed model improved classification accuracy on DatasetAlpha.",
        "partially_supported",
        "neutral",
        "Clause 1 supported (accuracy improved); Clause 2 unsupported (computational cost not reported).",
    )
    _add(
        "S2-12",
        ("claim_pair", "multi_clause"),
        "S2_P1_S12",
        "Sign2(Gloss+Text) achieves 21.80 BLEU-4 on PHOENIX14T without diffusion pretraining.",
        "Sign2(Gloss+Text) achieves 21.80 BLEU-4 on PHOENIX14T and reduces annotation cost on smartphone GPUs.",
        "Sign2(Gloss+Text) achieves 21.80 BLEU-4 on PHOENIX14T without diffusion pretraining.",
        "partially_supported",
        "neutral",
        "First metric clause supported; second clause introduces unsupported annotation cost and GPU deployment.",
    )
    _add(
        "S2-13",
        ("claim_pair", "multi_clause"),
        "S2_P1_S13",
        "Quantized inference cut memory footprint by 40% on edge GPUs.",
        "Quantized inference cut memory footprint by 40% on edge GPUs and doubled battery runtime on drones.",
        "Quantized inference cut memory footprint by 40% on edge GPUs.",
        "partially_supported",
        "neutral",
        "Memory footprint clause supported; drone battery runtime clause unsupported.",
    )
    _add(
        "S2-14",
        ("claim_pair", "multi_clause"),
        "S2_P1_S14",
        "Adaptive filtering improved indoor segmentation recall across cluttered scenes.",
        "Adaptive filtering improved indoor segmentation recall and eliminates sensor noise completely.",
        "Adaptive filtering improved indoor segmentation recall across cluttered scenes.",
        "partially_supported",
        "neutral",
        "Clause 1 supported; Clause 2 asserts unsupported complete noise elimination.",
    )
    _add(
        "S2-15",
        ("claim_pair", "multi_clause"),
        "S2_P1_S15",
        "Proximal regularization stabilizes federated convergence across hospital cohorts.",
        "Proximal regularization stabilizes federated convergence and guarantees zero privacy leakage under adversaries.",
        "Proximal regularization stabilizes federated convergence across hospital cohorts.",
        "partially_supported",
        "neutral",
        "Convergence clause supported; adversarial privacy guarantee clause unsupported.",
    )
    _add(
        "S2-16",
        ("claim_pair", "multi_clause"),
        "S2_P1_S16",
        "Our encoder achieved 88.4% F1 score on CSL-Daily test splits.",
        "Our encoder achieved 88.4% F1 score on CSL-Daily and outperforms human interpreters on clinical triage.",
        "Our encoder achieved 88.4% F1 score on CSL-Daily test splits.",
        "partially_supported",
        "neutral",
        "CSL-Daily F1 supported; clinical human-interpreter comparison unsupported.",
    )
    _add(
        "S2-17",
        ("claim_pair", "multi_clause"),
        "S2_P1_S17",
        "Data augmentation reduces overfitting on small agricultural datasets.",
        "Data augmentation reduces overfitting on small agricultural datasets and requires zero manual hyperparameters.",
        "Data augmentation reduces overfitting on small agricultural datasets.",
        "partially_supported",
        "neutral",
        "Overfitting reduction supported; zero hyperparameter claim unsupported.",
    )
    _add(
        "S2-18",
        ("claim_pair", "multi_clause"),
        "S2_P1_S18",
        "Our transformer achieves 21.80 BLEU-4 on PHOENIX14T and lowers latency to 16 ms.",
        "The transformer reaches 21.80 BLEU-4 on PHOENIX14T and reduces latency to 16 ms.",
        "Our transformer achieves 21.80 BLEU-4 on PHOENIX14T and lowers latency to 16 ms.",
        "supported",
        "entailment",
        "Both independent metric clauses are explicitly supported in the passage.",
    )
    _add(
        "S2-19",
        ("claim_pair", "multi_clause"),
        "S2_P1_S19",
        "Batch normalization improved training stability while increasing peak memory by 15%.",
        "Batch normalization improved training stability while decreasing peak memory usage across epochs.",
        "Batch normalization improved training stability while increasing peak memory by 15%.",
        "contradicted",
        "contradiction",
        "Second clause states memory decreased whereas passage states peak memory increased by 15%.",
    )
    _add(
        "S2-20",
        ("claim_pair", "multi_clause"),
        "S2_P1_S20",
        "Graph attention boosted lesion localization F1 by 6.2% while latency stayed at 45 ms.",
        "Graph attention boosted lesion localization F1 by 6.2% and failed to surpass baseline generalization.",
        "Graph attention boosted lesion localization F1 by 6.2% while latency stayed at 45 ms.",
        "contradicted",
        "contradiction",
        "Clause 1 supported, but Clause 2 injects negative failure polarity unsupported/conflicting with passage gain.",
    )

    # --- Group C: 10 Contradiction Cases ---
    _add(
        "S2-21",
        ("claim_pair", "contradiction"),
        "S2_P1_S21",
        "The attention model failed to improve recognition accuracy under rain distortion.",
        "The attention model significantly improved recognition accuracy under rain distortion.",
        "The attention model failed to improve recognition accuracy under rain distortion.",
        "contradicted",
        "contradiction",
        "Explicit failed-to-improve vs positive improved polarity reversal.",
    )
    _add(
        "S2-22",
        ("claim_pair", "contradiction"),
        "S2_P1_S22",
        "Our transformer consistently outperforms recurrent baselines across benchmark splits.",
        "Our transformer consistently underperforms recurrent baselines across benchmark splits.",
        "Our transformer consistently outperforms recurrent baselines across benchmark splits.",
        "contradicted",
        "contradiction",
        "Direct antonym reversal outperform vs underperform.",
    )
    _add(
        "S2-23",
        ("claim_pair", "contradiction"),
        "S2_P1_S23",
        "Sign2(Text) operates end-to-end without F1 post-processing supervision.",
        "Sign2(Text) requires F1 post-processing supervision during decoding.",
        "Sign2(Text) operates end-to-end without F1 post-processing supervision.",
        "contradicted",
        "contradiction",
        "Negated absence ('without F1') contradicted by positive requirement assertion.",
    )
    _add(
        "S2-24",
        ("claim_pair", "contradiction"),
        "S2_P1_S24",
        "Validation accuracy degraded sharply under non-IID hospital client distributions.",
        "Validation accuracy improved robustly across non-IID hospital client distributions.",
        "Validation accuracy degraded sharply under non-IID hospital client distributions.",
        "contradicted",
        "contradiction",
        "Negative degradation outcome contradicted by positive improvement claim.",
    )
    _add(
        "S2-25",
        ("claim_pair", "contradiction"),
        "S2_P1_S25",
        "The model runs unsupervised training using unlabeled clinical waveforms.",
        "The model runs supervised training on annotated clinical waveforms.",
        "The model runs unsupervised training using unlabeled clinical waveforms.",
        "contradicted",
        "contradiction",
        "Unsupervised/unlabeled vs supervised/annotated antonym contradiction.",
    )
    _add(
        "S2-26",
        ("claim_pair", "contradiction"),
        "S2_P1_S26",
        "Cross-hospital cohorts exhibited skewed imbalanced disease prevalence across regions.",
        "Cross-hospital cohorts exhibited balanced uniform disease prevalence across regions.",
        "Cross-hospital cohorts exhibited skewed imbalanced disease prevalence across regions.",
        "contradicted",
        "contradiction",
        "Imbalanced vs balanced antonym conflict.",
    )
    _add(
        "S2-27",
        ("claim_pair", "contradiction"),
        "S2_P1_S27",
        "Adding residual connections increased inference latency compared with the shallow encoder.",
        "Adding residual connections decreased inference latency compared with the shallow encoder.",
        "Adding residual connections increased inference latency compared with the shallow encoder.",
        "contradicted",
        "contradiction",
        "Latency increased vs decreased directional conflict.",
    )
    _add(
        "S2-28",
        ("claim_pair", "contradiction"),
        "S2_P1_S28",
        "Our lightweight branch achieves state-of-the-art boundary recall on LeafSeg.",
        "Our lightweight branch hurts boundary recall on LeafSeg.",
        "Our lightweight branch achieves state-of-the-art boundary recall on LeafSeg.",
        "contradicted",
        "contradiction",
        "State-of-the-art positive outcome contradicted by negative claim.",
    )
    _add(
        "S2-29",
        ("claim_pair", "contradiction"),
        "S2_P1_S29",
        "Training did not improve calibration error on out-of-distribution test samples.",
        "Training improved calibration error on out-of-distribution test samples.",
        "Training did not improve calibration error on out-of-distribution test samples.",
        "contradicted",
        "contradiction",
        "Explicit negation ('did not improve') contradicted by positive claim.",
    )
    _add(
        "S2-30",
        ("claim_pair", "contradiction"),
        "S2_P1_S30",
        "Quantization degraded rare-class F1 sensitivity on smartphone hardware.",
        "Quantization enhanced rare-class F1 sensitivity on smartphone hardware.",
        "Quantization degraded rare-class F1 sensitivity on smartphone hardware.",
        "contradicted",
        "contradiction",
        "Degraded vs enhanced polarity contradiction.",
    )

    # --- Group D: 10 Neutral / Insufficient Evidence Cases ---
    _add(
        "S2-31",
        ("claim_pair", "neutral_insufficient"),
        "S2_P1_S31",
        "Severe occlusion degradation causes pose tracking error in cluttered indoor environments.",
        "Adding temporal attention removes occlusion degradation completely.",
        "Severe occlusion degradation causes pose tracking error in cluttered indoor environments.",
        "unverified_insufficient_evidence",
        "neutral",
        "Passage states problem without demonstrating the claimed remedy.",
    )
    _add(
        "S2-32",
        ("claim_pair", "neutral_insufficient"),
        "S2_P1_S32",
        "Adaptive threshold calibration could reduce lighting drift, though this remains untested in our current evaluation.",
        "Adaptive threshold calibration fixes lighting drift across field sensors.",
        "Adaptive threshold calibration could reduce lighting drift, though this remains untested in our current evaluation.",
        "unverified_insufficient_evidence",
        "neutral",
        "Premise marks remedy as hedged/untested; insufficient for factual support.",
    )
    _add(
        "S2-33",
        ("claim_pair", "neutral_insufficient"),
        "S2_P1_S33",
        "Cross-view geometric filtering reduces occlusion degradation across multi-camera tracking sequences.",
        "Cross-view geometric filtering eliminates occlusion degradation completely.",
        "Cross-view geometric filtering reduces occlusion degradation across multi-camera tracking sequences.",
        "unverified_insufficient_evidence",
        "neutral",
        "Passage demonstrates partial reduction, not complete elimination.",
    )
    _add(
        "S2-34",
        ("claim_pair", "neutral_insufficient"),
        "S2_P1_S34",
        "We evaluate Sign2(Gloss+Text) end-to-end without intermediate token supervision.",
        "Frame-level gloss annotations improved decoding speed on Phoenix benchmarks.",
        "We evaluate Sign2(Gloss+Text) end-to-end without intermediate token supervision.",
        "unverified_insufficient_evidence",
        "neutral",
        "Composite identifier Sign2(Gloss+Text) does not entail standalone gloss annotation claims.",
    )
    _add(
        "S2-35",
        ("claim_pair", "neutral_insufficient"),
        "S2_P1_S35",
        "Deep neural networks extract visual features for sign language recognition datasets.",
        "Sign language neural networks employ reinforcement learning over electromyography wristbands.",
        "Deep neural networks extract visual features for sign language recognition datasets.",
        "unverified_insufficient_evidence",
        "neutral",
        "Generic domain-word overlap only; specific mechanism absent.",
    )
    _add(
        "S2-36",
        ("claim_pair", "neutral_insufficient"),
        "S2_P1_S36",
        "MobileNetV3 uses depthwise separable convolutions for leaf classification.",
        "MobileNetV3 achieves superior cross-continent climate generalization on satellite imagery.",
        "MobileNetV3 uses depthwise separable convolutions for leaf classification.",
        "unverified_insufficient_evidence",
        "neutral",
        "Architecture premise provides no evidence for satellite climate generalization.",
    )
    _add(
        "S2-37",
        ("claim_pair", "neutral_insufficient"),
        "S2_P1_S37",
        "Clinical discharge summaries contain variable abbreviation styles across hospital wards.",
        "Prompt tuning standardizes abbreviation expansion in emergency radiology reports.",
        "Clinical discharge summaries contain variable abbreviation styles across hospital wards.",
        "unverified_insufficient_evidence",
        "neutral",
        "Problem observation does not support prompt-tuning efficacy on radiology reports.",
    )
    _add(
        "S2-38",
        ("claim_pair", "neutral_insufficient"),
        "S2_P1_S38",
        "Patients aged F14 through F18 completed baseline auditory screening surveys.",
        "F1 sensitivity exceeded transformer baselines in clinical audio screening.",
        "Patients aged F14 through F18 completed baseline auditory screening surveys.",
        "unverified_insufficient_evidence",
        "neutral",
        "Code F14 does not substantiate F1 sensitivity metric claims.",
    )
    _add(
        "S2-39",
        ("claim_pair", "neutral_insufficient"),
        "S2_P1_S39",
        "UAV multispectral imagery was collected at 50 meters altitude over irrigated wheat fields.",
        "UAV multispectral imagery detects fungal rust lesions in closed-canopy vineyards.",
        "UAV multispectral imagery was collected at 50 meters altitude over irrigated wheat fields.",
        "unverified_insufficient_evidence",
        "neutral",
        "Data collection description does not establish vineyard rust lesion detection.",
    )
    _add(
        "S2-40",
        ("claim_pair", "neutral_insufficient"),
        "S2_P1_S40",
        "Hospital EHR databases follow diverse vendor serialization formats.",
        "Our FHIR validator outperforms rule-based hospital ETL adapters on billing audits.",
        "Hospital EHR databases follow diverse vendor serialization formats.",
        "unverified_insufficient_evidence",
        "neutral",
        "Premise lacks any FHIR validator or ETL adapter benchmark evidence.",
    )

    # --- Group E: 10 Numerical / Unit Inconsistency Cases ---
    _add(
        "S2-41",
        ("claim_pair", "numerical_unit", "contradiction"),
        "S2_P1_S41",
        "The classifier achieves 88.4% F1 score on test splits.",
        "The classifier achieves 94.2% F1 score on test splits.",
        "The classifier achieves 88.4% F1 score on test splits.",
        "contradicted",
        "contradiction",
        "Conflicting percentage value (94.2% vs 88.4%) on identical metric.",
    )
    _add(
        "S2-42",
        ("claim_pair", "numerical_unit", "contradiction"),
        "S2_P1_S42",
        "Inference latency averages 16 ms per sequence on RTX GPUs.",
        "Inference latency averages 45 ms per sequence on RTX GPUs.",
        "Inference latency averages 16 ms per sequence on RTX GPUs.",
        "contradicted",
        "contradiction",
        "Conflicting latency value in ms (45 ms vs 16 ms).",
    )
    _add(
        "S2-43",
        ("claim_pair", "numerical_unit", "contradiction"),
        "S2_P1_S43",
        "Peak memory usage reached 4 GB during batch training.",
        "Peak memory usage reached 16 GB during batch training.",
        "Peak memory usage reached 4 GB during batch training.",
        "contradicted",
        "contradiction",
        "Conflicting memory unit magnitude (16 GB vs 4 GB).",
    )
    _add(
        "S2-44",
        ("claim_pair", "numerical_unit", "contradiction"),
        "S2_P1_S44",
        "Models were optimized for 50 epochs with AdamW.",
        "Models were optimized for 200 epochs with AdamW.",
        "Models were optimized for 50 epochs with AdamW.",
        "contradicted",
        "contradiction",
        "Conflicting integer epoch count (200 vs 50 epochs).",
    )
    _add(
        "S2-45",
        ("claim_pair", "numerical_unit", "contradiction"),
        "S2_P1_S45",
        "The encoder stacks 6 transformer layers with 8 attention heads.",
        "The encoder stacks 12 transformer layers with 8 attention heads.",
        "The encoder stacks 6 transformer layers with 8 attention heads.",
        "contradicted",
        "contradiction",
        "Conflicting layer count (12 vs 6 layers).",
    )
    _add(
        "S2-46",
        ("claim_pair", "numerical_unit", "contradiction"),
        "S2_P1_S46",
        "Frame-level processing runs at 30 fps on embedded Jetson devices.",
        "Frame-level processing runs at 120 fps on embedded Jetson devices.",
        "Frame-level processing runs at 30 fps on embedded Jetson devices.",
        "contradicted",
        "contradiction",
        "Conflicting frame rate (120 fps vs 30 fps).",
    )
    _add(
        "S2-47",
        ("claim_pair", "numerical_unit", "contradiction"),
        "S2_P1_S47",
        "BLEU-4 reached 21.80 on the PHOENIX14T benchmark.",
        "BLEU-4 reached 25.40 on the PHOENIX14T benchmark.",
        "BLEU-4 reached 21.80 on the PHOENIX14T benchmark.",
        "contradicted",
        "contradiction",
        "Conflicting decimal BLEU score (25.40 vs 21.80).",
    )
    _add(
        "S2-48",
        ("claim_pair", "numerical_unit", "neutral_insufficient"),
        "S2_P1_S48",
        "Peak memory footprint stayed under 4 GB on edge devices.",
        "Peak memory footprint stayed under 4000 MB per GPU across 12 layers.",
        "Peak memory footprint stayed under 4 GB on edge devices.",
        "unverified_insufficient_evidence",
        "neutral",
        "Claim introduces unverified unit conversion (4000 MB) and unstated layer count (12 layers).",
    )
    _add(
        "S2-49",
        ("claim_pair", "numerical_unit", "neutral_insufficient"),
        "S2_P1_S49",
        "Transformer translation improved BLEU score on low-resource splits.",
        "Transformer translation achieved 21.80 BLEU-4 across 5000 test videos.",
        "Transformer translation improved BLEU score on low-resource splits.",
        "unverified_insufficient_evidence",
        "neutral",
        "Claim invents specific numerical figures (21.80, 5000) absent from premise.",
    )
    _add(
        "S2-50",
        ("claim_pair", "numerical_unit", "contradiction"),
        "S2_P1_S50",
        "Clinical evaluation audited 120 patient discharge summaries across 3 hospitals.",
        "Clinical evaluation audited 450 patient discharge summaries across 3 hospitals.",
        "Clinical evaluation audited 120 patient discharge summaries across 3 hospitals.",
        "contradicted",
        "contradiction",
        "Conflicting patient cohort count (450 vs 120).",
    )

    return examples


async def evaluate_step2_nli(monkeypatch=None) -> Dict[str, Any]:
    """Run Step 2 semantic evaluation covering 50 claim pairs, NLI failure handling, and alignment checks."""
    from app.agents.analysis import _assess_claim_support_detailed
    from app.nlp.nli import DEFAULT_NLI_THRESHOLDS, NLIVerifier, get_nli_verifier, score_claim_passage

    examples = build_step2_nli_evaluation_dataset()
    verifier = get_nli_verifier()

    outcome_labels = [
        "supported",
        "partially_supported",
        "contradicted",
        "unverified_insufficient_evidence",
    ]
    nli_labels = ["entailment", "contradiction", "neutral"]

    cm_outcome: Dict[str, Dict[str, int]] = {t: {p: 0 for p in outcome_labels} for t in outcome_labels}
    cm_nli: Dict[str, Dict[str, int]] = {t: {p: 0 for p in nli_labels} for t in nli_labels}
    per_tag: Dict[str, Dict[str, int]] = {}
    results: List[Dict[str, Any]] = []

    for ex in examples:
        qv = verify_quote_against_passages(ex.quote, [ex.passage])
        ev = _assess_claim_support_detailed(
            claim_txt=ex.claim,
            matched_psgs=[ex.passage, *ex.extra_passages],
            verifications=[qv],
            had_passages=True,
            nli_verifier=verifier,
        )
        nli_direct = score_claim_passage(ex.passage.text, ex.claim, verifier=verifier)
        pred_out = ev.semantic_outcome
        pred_nli = nli_direct.label if nli_direct.label in nli_labels else "neutral"

        cm_outcome[ex.expected_outcome][pred_out] += 1
        cm_nli[ex.expected_nli_class][pred_nli] += 1
        correct = pred_out == ex.expected_outcome
        for tag in ex.tags:
            bucket = per_tag.setdefault(tag, {"total": 0, "correct": 0})
            bucket["total"] += 1
            if correct:
                bucket["correct"] += 1

        results.append(
            {
                "example_id": ex.example_id,
                "tags": list(ex.tags),
                "expected_outcome": ex.expected_outcome,
                "predicted_outcome": pred_out,
                "expected_nli": ex.expected_nli_class,
                "predicted_nli": pred_nli,
                "correct": correct,
                "reason": ev.support_reason,
            }
        )

    def _prf(cm: Dict[str, Dict[str, int]], lbls: List[str]) -> Tuple[Dict[str, Any], float]:
        per_cls: Dict[str, Any] = {}
        f1s: List[float] = []
        for lbl in lbls:
            tp = cm[lbl][lbl]
            fp = sum(cm[t][lbl] for t in lbls if t != lbl)
            fn = sum(cm[lbl][p] for p in lbls if p != lbl)
            sup = tp + fn
            prec = round(tp / (tp + fp), 4) if (tp + fp) > 0 else 0.0
            rec = round(tp / sup, 4) if sup > 0 else 0.0
            f1 = round((2 * prec * rec) / (prec + rec), 4) if (prec + rec) > 0 else 0.0
            if sup > 0:
                f1s.append(f1)
            per_cls[lbl] = {"support": sup, "tp": tp, "fp": fp, "fn": fn, "precision": prec, "recall": rec, "f1": f1}
        macro_f1 = round(sum(f1s) / len(f1s), 4) if f1s else 0.0
        return per_cls, macro_f1

    per_outcome_metrics, macro_f1_outcome = _prf(cm_outcome, outcome_labels)
    per_nli_metrics, macro_f1_nli = _prf(cm_nli, nli_labels)

    non_sup = [r for r in results if r["expected_outcome"] != "supported"]
    fsr_num = sum(1 for r in non_sup if r["predicted_outcome"] == "supported")
    fsr_den = len(non_sup)

    para_cases = [r for r in results if "valid_paraphrase" in r["tags"]]
    vprr_num = sum(1 for r in para_cases if r["predicted_outcome"] != "supported")
    vprr_den = len(para_cases)

    mc_partial = [r for r in results if "multi_clause" in r["tags"] and r["expected_outcome"] == "partially_supported"]
    mc_num = sum(1 for r in mc_partial if r["predicted_outcome"] == "partially_supported")
    mc_den = len(mc_partial)

    # NLI unavailable & error checks (never silently pass as supported)
    unavail_v = NLIVerifier(mode="unavailable")
    s01 = examples[0]
    qv01 = verify_quote_against_passages(s01.quote, [s01.passage])
    ev_unavail = _assess_claim_support_detailed(
        claim_txt=s01.claim,
        matched_psgs=[s01.passage],
        verifications=[qv01],
        had_passages=True,
        nli_verifier=unavail_v,
    )

    class _ErrorVerifier(NLIVerifier):
        def predict_pair(self, premise: str, hypothesis: str):
            from app.nlp.nli import NLIScoreResult

            return NLIScoreResult(
                label="error",
                available=False,
                error_reason="Simulated NLI runtime failure.",
                evidence_reason="NLI error.",
            )

    err_v = _ErrorVerifier(mode="deterministic")
    ev_err = _assess_claim_support_detailed(
        claim_txt=s01.claim,
        matched_psgs=[s01.passage],
        verifications=[qv01],
        had_passages=True,
        nli_verifier=err_v,
    )

    # Optional gap alignment summary when monkeypatch provided
    gap_alignment_summary: Dict[str, Any] = {}
    if monkeypatch is not None:
        gap_res = await evaluate_gap_classification(monkeypatch)
        gap_alignment_summary = {
            "validation_cases": gap_res["validation_cases"],
            "direct_vs_contextual_accuracy": gap_res["direct_vs_contextual_accuracy"],
            "research_problem_alignment_accuracy": gap_res["research_problem_alignment_accuracy"],
            "false_novelty_rate": gap_res["false_novelty_rate"],
        }

    return {
        "dataset_size": len(examples),
        "category_distribution": per_tag,
        "accuracy": round(sum(1 for r in results if r["correct"]) / len(results), 4),
        "per_outcome": per_outcome_metrics,
        "macro_f1_outcome": macro_f1_outcome,
        "confusion_matrix_outcome": cm_outcome,
        "per_nli_class": per_nli_metrics,
        "macro_f1_nli": macro_f1_nli,
        "confusion_matrix_nli": cm_nli,
        "false_support_rate": {
            "numerator": fsr_num,
            "denominator": fsr_den,
            "rate": round(fsr_num / fsr_den, 4) if fsr_den > 0 else 0.0,
        },
        "valid_paraphrase_rejection_rate": {
            "numerator": vprr_num,
            "denominator": vprr_den,
            "rate": round(vprr_num / vprr_den, 4) if vprr_den > 0 else 0.0,
        },
        "multi_clause_partial_detection_rate": {
            "numerator": mc_num,
            "denominator": mc_den,
            "rate": round(mc_num / mc_den, 4) if mc_den > 0 else 0.0,
        },
        "nli_failure_handling": {
            "unavailable_marked_unverified": (
                ev_unavail.semantic_outcome == "unverified_insufficient_evidence"
                and ev_unavail.claim_support_status != "supported"
                and ev_unavail.nli_summary is not None
                and ev_unavail.nli_summary.status == "unavailable"
            ),
            "inference_error_marked_unverified": (
                ev_err.semantic_outcome == "unverified_insufficient_evidence"
                and ev_err.claim_support_status != "supported"
                and ev_err.nli_summary is not None
                and ev_err.nli_summary.status == "error"
            ),
        },
        "thresholds": {
            "entailment_min_score": DEFAULT_NLI_THRESHOLDS.entailment_min_score,
            "entailment_max_contradiction": DEFAULT_NLI_THRESHOLDS.entailment_max_contradiction,
            "contradiction_min_score": DEFAULT_NLI_THRESHOLDS.contradiction_min_score,
            "calibration_note": (
                "Scores are uncalibrated heuristic operating points. This 50-example deterministic fixture "
                "dataset verifies known semantic edge modes but is too small for statistical probability calibration."
            ),
        },
        "gap_alignment_summary": gap_alignment_summary,
        "failures": [r for r in results if not r["correct"]],
        "results": results,
    }
