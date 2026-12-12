"""M3: a small listwise ranker over all states of a lecture (system B3). SKELETON. CPU training (minutes).

Kept only if it beats the training-free fusion (B2 or B1) by 1.5 points on dev2 (docs/v5/DIRECTION.md, section 3).
"""

from __future__ import annotations

import numpy as np

HIDDEN = 64
SEEDS = (0, 1, 2)
HARD_NEGATIVE_WEIGHT = 3.0    # multiplies a hard negative's term in the loss denominator


class StateRanker:
    """MLP (fields -> HIDDEN -> HIDDEN -> 1, GELU), SEEDS models averaged.

    One training example = one question = the table of all states of its lecture (fields.field_table).
    Loss:  -log( sum_i w_i exp(s_i) / sum_j c_j exp(s_j) ),  w_i = evidence-bearing weight (builds.evidence_bearing),
    c_j = HARD_NEGATIVE_WEIGHT for hard negatives (builds.hard_negatives), else 1.
    Standardise fields with training statistics stored in the checkpoint. Early stopping on 15% of the training
    LECTURES. Questions without a positive state are skipped and counted.
    """

    def __init__(self, n_fields: int) -> None:
        raise NotImplementedError("v5 skeleton M3")

    def fit(self, tables: list[np.ndarray], weights: list[dict[int, float]], hard: list[set[int]],
            lectures: list[str], seed: int) -> dict:
        raise NotImplementedError("v5 skeleton M3")

    def score(self, table: np.ndarray) -> np.ndarray:
        raise NotImplementedError("v5 skeleton M3")

    def save(self, path: str) -> None:
        raise NotImplementedError("v5 skeleton M3")

    @classmethod
    def load(cls, path: str) -> "StateRanker":
        raise NotImplementedError("v5 skeleton M3")


def cross_validate(tables: list[np.ndarray], weights: list[dict[int, float]], hard: list[set[int]],
                   lectures: list[str], folds: int = 5) -> dict:
    """Lecture-level folds by sha256 of the lecture id. Per fold: state_hit@4 of the ranker and of the
    training-free fusion on the same held-out questions. Returns the table for reports/v5/ranker_cv.md."""
    raise NotImplementedError("v5 skeleton M3")
