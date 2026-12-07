from __future__ import annotations

from typing import Any, Dict, List, Optional

from app.schemas import EvaluationSample


LABELS = [
    "Already Addressed",
    "Partially Addressed",
    "Potentially Unexplored",
    "Insufficient Evidence",
]


def precision_at_k(relevant: List[str], ranked: List[str], k: int) -> float:
    if k <= 0 or not ranked:
        return 0.0
    rel_set = set(relevant)
    top_k = ranked[:k]
    return round(sum(1 for item in top_k if item in rel_set) / len(top_k), 4)


def recall_at_k(relevant: List[str], ranked: List[str], k: int) -> float:
    if not relevant or k <= 0:
        return 0.0
    rel_set = set(relevant)
    top_k = ranked[:k]
    return round(sum(1 for item in top_k if item in rel_set) / len(rel_set), 4)


def mean_reciprocal_rank(relevant: List[str], ranked: List[str]) -> float:
    rel_set = set(relevant)
    for idx, item in enumerate(ranked, start=1):
        if item in rel_set:
            return round(1.0 / idx, 4)
    return 0.0


def _cohens_kappa(samples: List[EvaluationSample]) -> float:
    n = len(samples)
    if n == 0:
        return 0.0
    po = sum(1 for s in samples if s.predicted_status == s.ground_truth_status) / n
    pe = 0.0
    for label in LABELS:
        p_pred = sum(1 for s in samples if s.predicted_status == label) / n
        p_true = sum(1 for s in samples if s.ground_truth_status == label) / n
        pe += p_pred * p_true
    if pe >= 1.0:
        return 1.0 if po == 1.0 else 0.0
    return round((po - pe) / (1.0 - pe), 4)


def compute_validation_metrics(
    samples: List[EvaluationSample],
    retrieval_relevant_ids: Optional[List[str]] = None,
    retrieval_ranked_ids: Optional[List[str]] = None,
    k: int = 5,
) -> Dict[str, Any]:
    if not samples:
        return {"error": "No evaluation samples provided."}

    total = len(samples)
    correct = sum(1 for s in samples if s.predicted_status == s.ground_truth_status)
    accuracy = round(correct / total, 4)
    grounding_rate = round(sum(1 for s in samples if s.has_evidence_passage) / total, 4)

    # False Novelty Claim Rate: predicted 'Potentially Unexplored' when truth is Already/Partially Addressed
    false_novelty_count = sum(
        1
        for s in samples
        if s.predicted_status == "Potentially Unexplored"
        and s.ground_truth_status in {"Already Addressed", "Partially Addressed"}
    )
    non_novel_truth_count = sum(
        1
        for s in samples
        if s.ground_truth_status in {"Already Addressed", "Partially Addressed"}
    )
    false_novelty_claim_rate = round(false_novelty_count / total, 4)
    false_novelty_on_addressed_rate = (
        round(false_novelty_count / non_novel_truth_count, 4)
        if non_novel_truth_count > 0
        else 0.0
    )

    per_class: Dict[str, Dict[str, float]] = {}
    f1s: List[float] = []
    for label in LABELS:
        tp = sum(
            1
            for s in samples
            if s.predicted_status == label and s.ground_truth_status == label
        )
        fp = sum(
            1
            for s in samples
            if s.predicted_status == label and s.ground_truth_status != label
        )
        fn = sum(
            1
            for s in samples
            if s.predicted_status != label and s.ground_truth_status == label
        )
        support = tp + fn
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        per_class[label] = {
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
            "support": support,
        }
        if support > 0 or (tp + fp) > 0:
            f1s.append(f1)

    macro_f1 = round(sum(f1s) / len(f1s), 4) if f1s else 0.0

    result: Dict[str, Any] = {
        "total_samples": total,
        "accuracy": accuracy,
        "human_agreement": accuracy,
        "cohens_kappa": _cohens_kappa(samples),
        "macro_f1": macro_f1,
        "false_novelty_claim_rate": false_novelty_claim_rate,
        "false_novelty_on_addressed_rate": false_novelty_on_addressed_rate,
        "evidence_grounding_rate": grounding_rate,
        "per_class": per_class,
    }

    if retrieval_relevant_ids is not None and retrieval_ranked_ids is not None:
        result["retrieval"] = {
            f"precision@{k}": precision_at_k(retrieval_relevant_ids, retrieval_ranked_ids, k),
            f"recall@{k}": recall_at_k(retrieval_relevant_ids, retrieval_ranked_ids, k),
            "mrr": mean_reciprocal_rank(retrieval_relevant_ids, retrieval_ranked_ids),
        }

    return result
