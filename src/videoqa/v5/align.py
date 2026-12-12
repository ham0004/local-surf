"""M1: soft alignment of transcript lines to visual states (docs/v5/DIRECTION.md, 4.2). SKELETON. CPU.

Question-independent: computed once per lecture and stored in the index. Hard time overlap (baseline B0 = R7) is
the limit lam -> 0, temperature -> infinity, so B1 against B0 isolates this module.
"""

from __future__ import annotations

import dataclasses

import numpy as np

from videoqa.v4 import io, signals


@dataclasses.dataclass(frozen=True)
class AlignParams:
    lam_before: float = 8.0     # seconds: decay for a line said BEFORE the state appears
    lam_after: float = 15.0     # seconds: decay for a line said AFTER the state has gone
    temperature: float = 0.1    # divides the content similarity
    no_state: float = 0.0       # constant score of the "no state" option (small talk)
    delta_boost: float = 1.0    # with M2: weight of delta words in the state's text (1.0 = no boost)


GRID = {"lam_before": (2.0, 8.0, 20.0), "lam_after": (5.0, 15.0, 40.0), "temperature": (0.05, 0.1, 0.3),
        "no_state": (-1.0, 0.0, 1.0)}     # 81 combinations, searched on TRAIN lectures only


def time_term(line_mid: np.ndarray, start: np.ndarray, end: np.ndarray, p: AlignParams) -> np.ndarray:
    """(L, S) array. 0 where the line's midpoint is inside [start, end); -(start - t) / lam_before where the line
    comes before the state; -(t - end) / lam_after where it comes after."""
    raise NotImplementedError("v5 skeleton M1")


def content_term(line_emb: np.ndarray, state_emb: np.ndarray, p: AlignParams) -> np.ndarray:
    """(L, S) cosine similarity between line embeddings and state-text embeddings, divided by p.temperature.
    Embeddings are unit-norm rows from a frozen small sentence encoder (or the M4 model). A state without text
    (kind "other") gets similarity 0."""
    raise NotImplementedError("v5 skeleton M1")


def soft_align(line_mid: np.ndarray, start: np.ndarray, end: np.ndarray, line_emb: np.ndarray,
               state_emb: np.ndarray, p: AlignParams) -> np.ndarray:
    """(L, S) alignment A: softmax over the S states plus one "no state" column (score p.no_state) of
    time_term + content_term; return the first S columns. Each row sums to at most 1."""
    raise NotImplementedError("v5 skeleton M1")


def hard_overlap(line_start: np.ndarray, line_end: np.ndarray, start: np.ndarray, end: np.ndarray) -> np.ndarray:
    """(L, S) 0/1 matrix: 1 where the line overlaps the state in time. This is what B0 (= R7) uses."""
    raise NotImplementedError("v5 skeleton M1")


def state_speech_score(A: np.ndarray, line_rel: np.ndarray, how: str = "sum") -> np.ndarray:
    """(S,) speech score of each state for one question. how="sum": A.T @ line_rel; how="max": max over lines of
    A[l, s] * line_rel[l]. line_rel: relevance of each line to the question and options (>= 0)."""
    raise NotImplementedError("v5 skeleton M1")


def smooth_forward_backward(A: np.ndarray, identity: np.ndarray, stay: float = 0.9, advance: float = 0.07,
                            back: float = 0.03) -> np.ndarray:
    """Optional refinement (only if B1 passes gate H2). Treat A's rows as emissions of a chain over states with
    transitions: stay, advance to the next state, return to an earlier state (shared among earlier identities);
    return the smoothed posteriors (forward-backward, in log space)."""
    raise NotImplementedError("v5 skeleton M1 (optional)")


def tune_on_train(lectures: list[dict], questions: list[dict]) -> tuple[AlignParams, list[dict]]:
    """Search GRID on TRAIN lectures: for each combination, speech-only state ranking for every train question;
    the score is the share of questions whose top state is a source state (state_hit@1). Return the best
    parameters and the full table (written to reports/v5/align_tuning.md). Never call this with dev or test data."""
    raise NotImplementedError("v5 skeleton M1")


def speech_windows(docs, times, lb, la):
    """Half-open grid slices, retaining R7's representative-frame fallback for empty states."""
    if lb == la == 0:
        return [slice(*d.grid_idx) for d in docs]
    starts = times.searchsorted([d.start - lb for d in docs])
    stops = times.searchsorted([d.end + la for d in docs])
    return [slice(min(start, d.grid_idx[0]), max(stop, d.grid_idx[1]))
            for d, start, stop in zip(docs, starts, stops, strict=True)]


def lagged_speech(ts, windows):
    """Pool the question's R7 grid scores over the specified lagged state windows."""
    return np.array([ts[window].max() for window in windows])


def line_content(idx, docs):
    """Nonnegative line-to-state cosines. Cached MPNet embeddings have unit norm."""
    texts = [d.ocr_text or " ".join(d.ocr_words) for d in docs]
    state_emb = io.text_embeddings(texts, "mpnet", f"v5_state_ocr_{idx.lecture}")
    cosines = np.maximum(0, idx.line_mpnet @ state_emb.T)
    cosines[:, [not t.strip() for t in texts]] = 0
    return cosines


def content_speech(times, spans, relevance, cosines, windows, lagged, top_states, beta):
    """Rescore only the top 12 B0 states within their M1a windows. All others keep M1a."""
    scores = lagged.copy()
    text_score = signals._vsi().text_score
    for i in top_states:
        weighted = relevance * (1 + beta * cosines[:, i])
        scores[i] = text_score(times[windows[i]], spans, weighted).max()
    return scores
