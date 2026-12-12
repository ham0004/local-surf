"""Task F8: measures and paired statistics for v4 and v5. CPU.

SKELETON. Reuse, do not rewrite, the frozen study's statistics: scripts/m3av_hits.py (`paired`, `holm`) and the
1 s tolerance of its hit test. Development and test numbers never share a table.
"""

from __future__ import annotations

import sys
from pathlib import Path

TOL_S = 1.0          # a frame time within this of a labelled interval counts as inside (as in v3)
B = 10_000           # bootstrap resamples; whole lectures are resampled
SEED = 20261101      # the frozen study's seed (scripts/m3av_hits.py), so contrasts reproduce exactly

_SCRIPTS = Path(__file__).resolve().parents[3] / "scripts"


def _hits_module():
    if str(_SCRIPTS) not in sys.path:
        sys.path.insert(0, str(_SCRIPTS))
    import m3av_hits  # noqa: PLC0415

    return m3av_hits


def interval_hit(times: list[float], spans: list[tuple[float, float]], tol: float = TOL_S) -> bool:
    """True if any shown frame time lies in [start - tol, end + tol] of any span. Labelled-interval hit@4 uses the
    question's `visible_spans`; S-src uses the visible spans clipped to `source_segment` (videoqa.v4.io.spans)."""
    return any(a - tol <= t <= b + tol for t in times for a, b in spans)


def _state_ids(times: list[float], states: list) -> set[int]:
    from .states import state_of_time  # noqa: PLC0415

    return {states[state_of_time(states, t)].id for t in times}


def state_hit(times: list[float], states: list, accepted_states: set[int]) -> bool:
    """True if any shown frame time falls in a state whose id is in accepted_states (the question's source states
    plus states of the same slide identity; task F6)."""
    return bool(times) and bool(_state_ids(times, states) & set(accepted_states))


def verified_hit(times: list[float], states: list, human_states: set[int]) -> bool:
    """As state_hit, with the states that human reviewers marked as showing the needed information (task F9)."""
    return state_hit(times, states, human_states)


def complete_hit(times: list[float], states: list, alternatives: list[set[int]]) -> bool:
    """For questions that need more than one state: True if the shown frames cover every state of at least one
    accepted alternative set."""
    shown = _state_ids(times, states) if times else set()
    return any(alt and set(alt) <= shown for alt in alternatives)


def paired_difference(a: dict[str, float], b: dict[str, float], lecture_of: dict[str, str]) -> dict:
    """Question-weighted paired difference a - b in points with a 95% percentile interval and a two-sided
    bootstrap p-value, resampling whole lectures (B draws, SEED). This IS scripts/m3av_hits.py:paired (imported),
    so numbers match the frozen study exactly on the same input."""
    if set(a) != set(b):
        raise ValueError("paired difference needs the same questions in both systems")
    return _hits_module().paired(a, b, lecture_of)


def holm(pvalues: dict[str, float]) -> dict[str, float]:
    """Holm-adjusted p-values for one declared family (scripts/m3av_hits.py:holm, imported)."""
    return _hits_module().holm(pvalues)


def rate(values: dict[str, float]) -> float:
    """Mean of 0/1 values in percent, one decimal (as the frozen reports)."""
    return round(100 * sum(values.values()) / len(values), 1) if values else float("nan")


def search_work(record: dict) -> dict:
    """What a system spent per question: frames decoded, OCR calls, encoder calls, answer calls. Reported for
    every system next to its scores (FOUNDATION rule 7). Missing fields count as 0."""
    keys = ("frames_decoded", "ocr_calls", "encoder_calls", "answer_calls")
    return {k: int(record.get(k, 0)) for k in keys}


def loss_table(candidate_times: list[float], chosen_times: list[float], spans: list[tuple[float, float]]) -> str:
    """Where the labelled slide is lost: "hit" (a chosen frame is inside), "selection" (a candidate is inside but
    none was chosen) or "candidate" (no candidate inside). As scripts/m3av_evidence_loss.py."""
    if interval_hit(chosen_times, spans):
        return "hit"
    return "selection" if interval_hit(candidate_times, spans) else "candidate"
