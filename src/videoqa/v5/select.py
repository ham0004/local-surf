"""Choosing at most four states and their frames (docs/v5/DIRECTION.md, 4.6). SKELETON. CPU."""

from __future__ import annotations

import numpy as np

MIN_SLIDE_STATES = 5        # fewer slide states: the lecture is not slide-like
MAX_OTHER_SHARE = 0.5       # more than this share of time in "other" states: not slide-like
PAIR_TOP = 12               # M5 looks at pairs among this many best states
PAIR_DEMAND = 0.10          # M5 is built only if the human pilot finds this share of multi-state questions


def is_slide_like(docs: list) -> bool:
    """False if the lecture has fewer than MIN_SLIDE_STATES slide states or spends more than MAX_OTHER_SHARE of
    its time in states of kind "other". Then the fallback applies."""
    raise NotImplementedError("v5 skeleton")


def choose(docs: list, score: np.ndarray, chain_frame: str = "final", k: int = 4) -> list[float]:
    """Default selection: videoqa.v4.statedocs.top_distinct on the score, then builds.frame_time for each chosen
    state; return the frame times, best first."""
    raise NotImplementedError("v5 skeleton")


def choose_with_fallback(docs: list, score: np.ndarray, r5_times: list[float], chain_frame: str = "final",
                         k: int = 4) -> tuple[list[float], bool]:
    """If is_slide_like: choose(...). Otherwise the first k of R5's times (the time-based rule of the old study).
    Returns (times, fallback_used). The share of lectures with fallback is reported with every result."""
    raise NotImplementedError("v5 skeleton")


def pair_bonus(docs: list, score: np.ndarray, pair_model, table: np.ndarray) -> list[float]:
    """M5 (conditional). Among the PAIR_TOP best states, score each unordered pair with pair_model (trained on
    type T4 questions, where two slides are needed by construction). If the best pair's score passes the model's
    threshold, the pair takes the first two places even when both states share a slide identity; the remaining
    places are filled as in choose()."""
    raise NotImplementedError("v5 skeleton M5 (conditional)")
