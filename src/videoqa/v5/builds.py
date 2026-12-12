"""M2: build-aware evidence (docs/v5/DIRECTION.md, 4.3). SKELETON. CPU.

A build chain is a run of states where each adds content to the previous one (v4 states.mark_builds).
"""

from __future__ import annotations

EVIDENCE_SHARE = 0.8     # share of the question's evidence words that a state's OCR words must contain


def chain_final_times(states, selected_times, rule="final"):
    """Map selected representative times to the last build, preserving selection order."""
    if rule == "own":
        return list(selected_times)
    if rule != "final":
        raise ValueError(f"unknown build frame rule: {rule}")
    end_by_id = {}
    by_time = {}
    for s in reversed(states):
        end = end_by_id.get(s.id, s.rep_time)
        by_time[s.rep_time] = end
        if s.build_prev is not None:
            end_by_id[s.build_prev] = end
    return [by_time[t] for t in selected_times]


def delta_words(docs: list) -> list[list[str]]:
    """For each state document: its OCR words that are not in the state it extends (build_prev); [] when the
    state starts a new slide. Order as on the frame."""
    raise NotImplementedError("v5 skeleton M2")


def chain_of(docs: list, i: int) -> list[int]:
    """Indices of the states in the build chain that contains state i, first build to final build."""
    raise NotImplementedError("v5 skeleton M2")


def frame_time(docs: list, i: int, chain_frame: str = "final") -> float:
    """Time of the frame to show for a chosen state i. "own": the state's representative time. "final": the
    representative time of the final build of its chain (it contains everything shown before). Dev setting."""
    raise NotImplementedError("v5 skeleton M2")


def evidence_bearing(docs: list, source_states: set[int], identity_states: set[int], evidence_text: str) -> dict[int, float]:
    """TRAINING LABEL ONLY (uses the question's evidence_text; never call at inference).
    Weight 1.0 for a state in source_states or identity_states whose OCR words contain at least EVIDENCE_SHARE of
    the evidence words (videoqa.retrieval.tokenize); 0.5 for the other states of those sets; states outside get
    no entry. If no state reaches the share (OCR missed the words), all source states get 1.0."""
    raise NotImplementedError("v5 skeleton M2")


def hard_negatives(docs: list, positives: dict[int, float], best_wrong: int | None) -> set[int]:
    """States that look right but are not: other builds of a positive's chain that are not positive, the two
    neighbours in time of each positive, and the best wrong state under the current training-free system."""
    raise NotImplementedError("v5 skeleton M3")
