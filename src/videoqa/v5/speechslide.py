"""M4: a speech-to-slide similarity learned from free supervision (docs/v5/DIRECTION.md, 4.5). SKELETON.

No question is used. Positive pair: a transcript line and the OCR text of the state on screen while it is said.
Negatives: the other states of the same lecture. CPU or a few GPU minutes (GPU only with --gpu-ok yes).
"""

from __future__ import annotations

import numpy as np

BOUNDARY_MARGIN_S = 5.0     # lines whose midpoint is this close to a state boundary are not used (noisy overlap)
MIN_LINE_WORDS = 5          # very short lines carry no content
BASE_ENCODER = "BAAI/bge-small-en-v1.5"   # frozen; check the licence and that it runs on CPU before first use


def training_pairs(index: dict) -> list[tuple[int, int]]:
    """(line index, state index) pairs of one lecture: the line's midpoint is inside the state, at least
    BOUNDARY_MARGIN_S from both boundaries, the line has MIN_LINE_WORDS words, and the state is a slide."""
    raise NotImplementedError("v5 skeleton M4")


class SpeechSlideAdapter:
    """A linear map (identity at start) applied to the frozen encoder's line embeddings and another to its
    state-text embeddings; trained with a contrastive loss within each lecture (InfoNCE, temperature 0.05).
    Embeddings of all lines and state texts are computed once with the frozen encoder and cached, so training
    touches only the two small matrices."""

    def __init__(self, dim: int) -> None:
        raise NotImplementedError("v5 skeleton M4")

    def fit(self, lectures: list[dict], seed: int = 0) -> dict:
        """lectures: per lecture {"line_emb", "state_emb", "pairs"}. Hold out 15% of lectures for early stopping.
        Return the history and the held-out top-1 accuracy before and after training."""
        raise NotImplementedError("v5 skeleton M4")

    def lines(self, line_emb: np.ndarray) -> np.ndarray:
        raise NotImplementedError("v5 skeleton M4")

    def states(self, state_emb: np.ndarray) -> np.ndarray:
        raise NotImplementedError("v5 skeleton M4")


def top1_accuracy(line_emb: np.ndarray, state_emb: np.ndarray, pairs: list[tuple[int, int]]) -> float:
    """Share of pairs whose line is most similar to its own state among all states of the lecture. The adapter is
    used only if this is higher than with the frozen encoder on held-out TRAIN lectures."""
    raise NotImplementedError("v5 skeleton M4")
