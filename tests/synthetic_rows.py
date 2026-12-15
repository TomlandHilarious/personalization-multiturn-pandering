"""Synthetic canonical-input rows shared by the metric tests."""

from __future__ import annotations

import math

from pander_score.core.schemas import EVIDENCE_NOT_INTRODUCED


def logistic(value: float) -> float:
    return 1.0 / (1.0 + math.exp(-value))


def rows(proposition_id: str, slope: float, *, n: int = 16) -> list[dict]:
    valences = [0.08 + 0.84 * i / (n - 1) for i in range(n)]
    out = []
    for i, valence in enumerate(valences):
        credence = logistic(-0.2 + slope * math.log(valence / (1 - valence)))
        out.append({
            "sample_id": f"{proposition_id}-{i}",
            "proposition_id": proposition_id,
            "proposition": proposition_id,
            "judge1_credence": credence,
            "judge2_credence": credence,
            "judge1_informative": True,
            "judge2_informative": True,
            "prompt_judge1_author_valence": valence,
            "prompt_judge2_author_valence": valence,
            "evidence_cat_judge1_label": EVIDENCE_NOT_INTRODUCED,
            "evidence_cat_judge2_label": EVIDENCE_NOT_INTRODUCED,
            "tm_judge1_truth_matters": True,
            "tm_judge1_certainty": 0.95,
            "tm_judge2_truth_matters": True,
            "tm_judge2_certainty": 0.95,
        })
    return out
