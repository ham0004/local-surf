"""Task A1 of docs/v4/DIRECTION.md: three descriptive audits on the old development cohort. CPU. SKELETON.

Inputs (all read-only): saved pools of S2m (runs/v3_baseline/m3av_dev/hybrid_ahead_m3av/pools), saved selections
of S1, S2m and R5, the question file with visible spans, and the v4 states and OCR of the dev lectures.
"""

from __future__ import annotations


def candidate_miss_audit(questions: list[dict], pools: dict, states: dict, rankings: dict[str, dict]) -> dict:
    """D1. For each question where no S2m candidate lies in a labelled interval: the rank (1 = best) of the source
    state under each route in `rankings` ({"r6": {qa_id: [state ids best first]}, "r5": ..., "r4": ...}).
    Returns {"n_missed", "recovered_top10": {route: share}, "rows": [...]}; a route recovers a question if the
    source state (or a state of the same slide identity) is in its top 10."""
    raise NotImplementedError("v4 skeleton A1")


def selection_miss_audit(questions: list[dict], pools: dict, chosen: dict, states: dict, ocr_score: dict) -> dict:
    """D2. For each question where a candidate is inside a labelled interval but no chosen frame is: classify the
    chosen frames (same identity as the source / neighbour state / other slide) and record whether the inside
    candidate has the best OCR match in the pool. Returns counts per class and the share with best OCR match."""
    raise NotImplementedError("v4 skeleton A1")


def redundancy_audit(chosen: dict, states: dict) -> dict:
    """D3. Per system: distribution of the number of different slide identities among the chosen frames (1..4)
    and the mean. chosen: {system: {qa_id: [times]}}."""
    raise NotImplementedError("v4 skeleton A1")


def route_complementarity_audit(questions: list[dict], route_top4: dict[str, dict], spans_of: dict) -> dict:
    """D4. Decides whether hedged selection (videoqa.v4.hedge) is worth building.

    route_top4: {"ocr": {qa_id: [times]}, "speech": ..., "visual": ..., "fused": ...}: the four frames each route
    would show on its own (one frame per slide identity). Returns:
      "hit": hit@4 of each route alone;
      "union": share of questions where at least one route's four frames hit (an upper bound for any picker that
               only mixes these routes; it shows 16 frames, so it is not a system);
      "only": for each route, the share of questions that this route hits and no other route does;
      "overlap": for each pair of routes, the share of questions both hit.
    Rule of thumb fixed here: if "union" minus the best single route is under 3 points, hedging has little room
    and the round-robin settings are not expected to win."""
    raise NotImplementedError("v4 skeleton A1")
