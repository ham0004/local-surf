"""Upgrade U3: a wider candidate pool, so the labelled slide is rarely missing before the pick. SKELETON. CPU.

Only frame TIMES are chosen here; frames are decoded later, at answer time, for the four that are shown and for
any feature that needs pixels. Search work is capped at the strongest old baseline's (R5: 96 decoded frames).
"""

from __future__ import annotations

import dataclasses

MAX_CANDIDATES = 96      # same decode budget as R5
OCR_TOP_STATES = 10      # representative frames of the best OCR-matched states
MERGE_GAP_S = 4.0        # two candidates in the same state and closer than this are one candidate


@dataclasses.dataclass
class WideCandidate:
    time_s: float
    state_id: int
    sources: tuple[str, ...]      # any of "speech" (S2m speech path), "picture" (S1 picture path), "r5", "ocr"


@dataclasses.dataclass
class WidePool:
    qa_id: str
    lecture: str
    candidates: list[WideCandidate]


def union_pool(qa_id: str, lecture: str, s2m_times: dict[float, str], r5_ranked: list[float],
               ocr_state_rep_times: list[float], states: list) -> WidePool:
    """Build the widened pool.

    1. Start with all of S2m's candidates (s2m_times: {time: "speech" | "picture"}).
    2. Then alternate: next R5 time, next OCR state time, ... until MAX_CANDIDATES.
    3. A new time that falls in the same state as an existing candidate and within MERGE_GAP_S of it is merged:
       add its source to that candidate instead of adding a candidate.
    Deterministic; ties keep the earlier-listed route.
    """
    raise NotImplementedError("v4 skeleton A3")


def candidate_recall(pool: WidePool, spans: list[tuple[float, float]]) -> bool:
    """True if any candidate time is inside a labelled interval (metrics.interval_hit on the pool's times)."""
    raise NotImplementedError("v4 skeleton A3")
