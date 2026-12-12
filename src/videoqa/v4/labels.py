"""Task F6: state labels of a question. Implemented in W10.

source states: the states that overlap the question's S-src spans (visible spans clipped to the source segment)
by at least MIN_OVERLAP_S seconds; if none does (very short spans), the state containing the middle of the longest
S-src span. accepted states: the source states plus every state of the same slide identity (a slide shown again).
state_hit@4 counts a question as hit when a shown frame falls in an accepted state.
"""

from __future__ import annotations

import hashlib

from . import io

MIN_OVERLAP_S = 2.0


def draw_review(questions: list[dict], n: int) -> list[dict]:
    """Select the lowest hashes, giving each lecture a turn before taking repeats."""
    if n < 0:
        raise ValueError("n must be nonnegative")
    ranked = sorted(questions, key=lambda q: hashlib.sha256(q["qa_id"].encode()).hexdigest())
    first, remaining = [], []
    seen = set()
    for i, q in enumerate(ranked):
        if q["lecture"] in seen:
            remaining.append(i)
        else:
            first.append(i)
            seen.add(q["lecture"])
    return [ranked[i] for i in sorted((first + remaining)[:n])]


def source_states(q: dict, states: list) -> set[int]:
    sp = io.spans(q, strict=True) or io.spans(q)
    out = set()
    for s in states:
        if any(min(s.end, b) - max(s.start, a) >= MIN_OVERLAP_S for a, b in sp):
            out.add(s.id)
    if not out and sp:
        a, b = max(sp, key=lambda x: x[1] - x[0])
        from .states import state_of_time  # noqa: PLC0415

        out.add(states[state_of_time(states, (a + b) / 2)].id)
    return out


def accepted_states(q: dict, states: list) -> set[int]:
    src = source_states(q, states)
    idents = {states[i].identity for i in src if states[i].identity >= 0}
    return src | {s.id for s in states if s.identity in idents}
