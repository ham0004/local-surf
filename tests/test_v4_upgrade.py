"""Specifications for the v4 upgrade (docs/v4/DIRECTION.md) as small CPU tests.

Expected failures while the functions are skeletons. Implement, then delete the `skeleton` mark.
"""

from __future__ import annotations

import numpy as np
import pytest

skeleton = pytest.mark.xfail(raises=NotImplementedError, strict=False, reason="v4 skeleton: not implemented yet")


def test_draw_review_covers_lectures_then_fills_in_hash_order():
    import hashlib

    from videoqa.v4.labels import draw_review

    ids = sorted("abcdef", key=lambda s: hashlib.sha256(s.encode()).hexdigest())
    ranked = [dict(qa_id=qid, lecture=lec) for qid, lec in zip(ids, "AAABBC", strict=True)]
    for n, indices in [(0, []), (2, [0, 3]), (3, [0, 3, 5]), (4, [0, 1, 3, 5]), (9, list(range(6)))]:
        expected = [ranked[i] for i in indices]
        assert draw_review(ranked, n) == draw_review(ranked[::-1], n) == expected


def test_greedy_distinct_never_repeats_a_slide():
    from videoqa.v4.picker import greedy_distinct

    score = np.array([9.0, 8.0, 7.0, 6.0, 5.0, 4.0])
    identity = np.array([0, 0, 1, 1, 2, -1])
    assert greedy_distinct(score, identity, k=4) == [0, 2, 4, 5]
    assert greedy_distinct(score[:2], identity[:2], k=4) == [0]          # one slide only: one frame


def test_fused_pick_shows_the_representative_frame():
    from videoqa.v4.picker import fused_pick

    names = ["opt_max", "speech_z", "ocr_opt_max"]
    feats = np.array([[0.1, 0.0, 0.0], [0.9, 0.0, 5.0], [0.5, 1.0, 0.0]], np.float32)
    out = fused_pick(feats, names, identity=np.array([0, 1, 2]), times=np.array([10.0, 50.0, 90.0]),
                     rep_times=np.array([18.0, 58.0, 98.0]), w=(1.0, 1.0, 1.0), frame_in_state="rep", k=2)
    assert out[0] == 58.0 and len(out) == 2


@skeleton
def test_union_pool_merges_within_a_state_and_caps_at_96():
    from videoqa.v4.candidates_plus import MAX_CANDIDATES, union_pool
    from videoqa.v4.states import State

    st = [State(i, i * 20.0, i * 20.0 + 20, i * 20.0 + 18, i * 20.0 + 10) for i in range(200)]
    pool = union_pool("q", "L", {5.0: "speech", 45.0: "picture"}, r5_ranked=[6.0] + [i * 20.0 + 1 for i in range(3, 200)],
                      ocr_state_rep_times=[58.0, 78.0], states=st)
    assert len(pool.candidates) <= MAX_CANDIDATES
    first = pool.candidates[0]
    assert first.time_s == 5.0 and set(first.sources) == {"speech", "r5"}   # 6.0 merged into 5.0 (same state, < 4 s)


def test_labels_weight_source_above_repeat():
    from videoqa.v4.picker import REPEAT_WEIGHT, labels_for

    w = labels_for(np.array([12.0, 55.0, 300.0]), source_spans=[(10.0, 20.0)], repeat_spans=[(50.0, 60.0)])
    assert w.tolist() == [1.0, REPEAT_WEIGHT, 0.0]


def test_crossfit_folds_are_stable_and_by_lecture():
    from videoqa.v4.picker import crossfit_folds

    lec = [f"CHI-{i:05X}" for i in range(40)]
    a, b = crossfit_folds(lec), crossfit_folds(list(reversed(lec)))
    assert a == b and set(a.values()) == {0, 1, 2, 3}


def test_setting_grids_respect_the_cap():
    from videoqa.v4 import grids

    for g in (grids.R6, grids.R7, grids.R8, grids.S6, grids.S8_CV):
        assert 1 <= len(g) <= grids.MAX_SETTINGS
        assert len({grids.name_of(s) for s in g}) == len(g)              # every setting has its own name


def test_trigram_containment_survives_an_ocr_mistake():
    from videoqa.v4.fuzzy import containment

    assert containment("pocket sensor", "a pocket-based textile sensor") > 0.6
    assert containment("pocket sensor", "a pocket-based textlle sens0r") > 0.4   # two misread characters
    assert containment("", "anything") == 0.0


def test_round_robin_gives_each_route_a_slot_and_never_repeats_a_slide():
    from videoqa.v4.hedge import round_robin

    identity = np.array([0, 0, 1, 2, 3, 4])
    fused, ocr, speech = [0, 1, 2, 3, 4, 5], [1, 2, 0, 3, 4, 5], [5, 4, 3, 2, 1, 0]
    assert round_robin([fused, ocr, speech, fused], identity, k=4) == [0, 2, 5, 3]


def test_greedy_any_prefers_a_second_route_over_a_slightly_better_same_route_candidate():
    from videoqa.v4.hedge import greedy_any

    p = np.array([0.60, 0.55, 0.50])
    route = np.array([0, 0, 1])
    assert greedy_any(p, identity=np.array([0, 1, 2]), route=route, rho=0.5, k=2) == [0, 2]
    assert greedy_any(p, identity=np.array([0, 1, 2]), route=route, rho=0.0, k=2) == [0, 1]


def test_rrf_rewards_items_ranked_well_by_several_routes():
    from videoqa.v4.hedge import rrf

    s = rrf([[1, 2, 3], [2, 1, 3], [2, 3, 1]])
    assert max(s, key=s.get) == 2


def test_v4_scripts_compile():
    """Every v4 script must at least parse (a spliced stage once broke one; tests import modules, not scripts)."""
    import py_compile
    from pathlib import Path

    for p in sorted(Path("scripts").glob("v4_*.py")):
        py_compile.compile(str(p), doraise=True)
