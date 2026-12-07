from __future__ import annotations

import re
from typing import Literal, Tuple

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

NLILabel = Literal["contradicts_novelty", "partially_entails", "supports_novelty", "neutral"]

SOLUTION_CUES = {
    "propose",
    "proposed",
    "present",
    "introduce",
    "develop",
    "demonstrate",
    "achieve",
    "outperform",
    "address",
    "overcome",
    "mitigate",
    "solve",
    "evaluate",
    "benchmark",
    "validate",
    "experiment",
}

GAP_CUES = {
    "remains unexplored",
    "not yet",
    "little attention",
    "lack of",
    "future work",
    "limitation",
    "scarce",
    "challenging",
    "rarely",
    "underexplored",
    "unexplored",
    "open problem",
}


def _content_tokens(text: str) -> set[str]:
    tokens = re.findall(r"[a-z0-9]{3,}", text.lower())
    stop = {
        "the", "and", "for", "with", "that", "this", "from", "under", "into",
        "using", "based", "their", "have", "been", "were", "which", "such",
        "more", "than", "between", "through", "across", "existing", "studies",
        "research", "paper", "model", "models", "approach", "method",
    }
    return {t for t in tokens if t not in stop}


def score_passage_entailment(
    gap_text: str, passage_text: str, semantic_sim: float
) -> Tuple[NLILabel, float]:
    """Compute lightweight NLI / entailment signal between a gap hypothesis and an evidence passage.

    Distinguishes whether an external passage likely contradicts novelty (already addresses the gap),
    partially entails overlap, supports novelty (explicitly confirms the limitation remains open),
    or is neutral/contextual.
    """
    p_lower = passage_text.lower()
    gap_tokens = _content_tokens(gap_text)
    psg_tokens = _content_tokens(passage_text)

    lexical_overlap = (
        len(gap_tokens & psg_tokens) / max(1, len(gap_tokens))
        if gap_tokens
        else 0.0
    )

    try:
        vec = TfidfVectorizer(ngram_range=(1, 2), stop_words="english")
        mat = vec.fit_transform([gap_text, passage_text])
        tfidf_sim = float(cosine_similarity(mat[0:1], mat[1:2])[0][0])
    except Exception:
        tfidf_sim = 0.0

    combined_sim = max(0.0, min(1.0, 0.45 * semantic_sim + 0.35 * tfidf_sim + 0.20 * lexical_overlap))

    has_gap_cue = any(cue in p_lower for cue in GAP_CUES)
    solution_hits = sum(1 for tok in SOLUTION_CUES if tok in p_lower)

    if combined_sim >= 0.28 and has_gap_cue and solution_hits <= 1:
        return "supports_novelty", round(min(0.95, combined_sim + 0.15), 3)
    if combined_sim >= 0.42 and solution_hits >= 2:
        return "contradicts_novelty", round(min(0.96, combined_sim + 0.18), 3)
    if combined_sim >= 0.24 and solution_hits >= 1:
        return "partially_entails", round(min(0.90, combined_sim + 0.10), 3)
    return "neutral", round(combined_sim, 3)
