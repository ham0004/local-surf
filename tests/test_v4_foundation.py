"""Specifications for the v4 foundation as small CPU tests (docs/v4/FOUNDATION.md, Phase 0).

While a function is a skeleton its test is an expected failure. Implement the function, then delete the
`skeleton` mark from its test; the test must pass. None of these tests needs a GPU, a model or a dataset.
"""

from __future__ import annotations

import os

import numpy as np
import pytest

skeleton = pytest.mark.xfail(raises=NotImplementedError, strict=False, reason="v4 skeleton: not implemented yet")


def test_force_cpu_hides_the_gpu(monkeypatch):
    from videoqa.v4 import guard

    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    assert not guard.gpu_is_hidden()
    guard.force_cpu()
    assert os.environ["CUDA_VISIBLE_DEVICES"] == guard.HIDDEN == "-1" and guard.gpu_is_hidden()
    with pytest.raises(SystemExit):
        guard.require_gpu_ticket(None)
    guard.require_gpu_ticket("yes")


def test_cohort_split_is_deterministic_and_stratified():
    from videoqa.v4 import cohorts

    unused = [f"{s}-{i:05X}" for s in cohorts.SOURCES for i in range(60)]
    a, b = cohorts.split(unused), cohorts.split(list(reversed(unused)))
    assert a == b                                                       # order of input does not matter
    assert set(a.fresh) | set(a.dev2) | set(a.train2) == set(unused)
    assert not (set(a.fresh) & set(a.dev2)) and not (set(a.fresh) & set(a.train2))
    for s in cohorts.SOURCES:                                           # every source is in every cohort
        assert any(x.startswith(s) for x in a.fresh) and any(x.startswith(s) for x in a.dev2)


def test_segment_finds_three_states_and_merges_a_short_transition():
    from videoqa.v4 import states

    rng = np.random.default_rng(0)
    base = rng.normal(size=(4, 16))
    base /= np.linalg.norm(base, axis=1, keepdims=True)
    # 2 s grid: 10 frames of slide 0, 1 frame of a transition, 10 frames of slide 1, 10 frames of slide 2
    emb = np.concatenate([np.repeat(base[[0]], 10, 0), base[[3]], np.repeat(base[[1]], 10, 0), np.repeat(base[[2]], 10, 0)])
    times = np.arange(len(emb)) * 2.0
    out = states.segment(times, emb, tau_b=0.2)
    assert len(out) == 3                                                # the 2 s transition is not a state
    assert out[0].start == 0.0 and out[-1].end == pytest.approx(times[-1] + 2.0)
    assert all(s.start <= s.rep_time <= s.end - states.REP_MARGIN_S for s in out)
    assert states.state_of_time(out, 5.0) == 0 and states.state_of_time(out, 1e9) == 2


def test_boundary_f1_matches_one_to_one():
    from videoqa.v4 import states

    r = states.boundary_f1(pred=[10.0, 30.5, 31.0, 80.0], gold=[10.5, 30.0, 60.0], tol_s=2.0)
    assert r["p"] == pytest.approx(2 / 4) and r["r"] == pytest.approx(2 / 3)


def test_top_distinct_keeps_one_state_per_slide_identity():
    from videoqa.v4.statedocs import StateDoc, top_distinct

    def doc(i, ident):
        return StateDoc("L", i, i * 10.0, i * 10.0 + 10, i * 10.0 + 8, ident, None, "slide", [], [], [], "", (0, 0))

    docs = [doc(0, 0), doc(1, 0), doc(2, 1), doc(3, 2), doc(4, 3), doc(5, 4)]
    score = np.array([5.0, 5.0, 4.0, 3.0, 2.0, 1.0])
    assert top_distinct(docs, score, k=4) == [1, 2, 3, 4]               # tie inside identity 0: the later state


def test_ocr_bm25_prefers_the_state_with_the_question_words():
    from videoqa.v4.statedocs import StateDoc, ocr_bm25

    def doc(i, words, kind="slide"):
        return StateDoc("L", i, 0, 1, 0, i, None, kind, words, [], [], "", (0, 0))

    docs = [doc(0, ["learning", "rate", "schedule"]), doc(1, ["results", "table", "accuracy"]),
            doc(2, ["accuracy"], kind="other")]
    s = ocr_bm25(docs, ["what accuracy does the results table report"])
    assert int(np.argmax(s)) == 1 and s[2] == 0.0


def test_interval_hit_uses_the_one_second_tolerance():
    from videoqa.v4.metrics import interval_hit

    assert interval_hit([9.2], [(10.0, 20.0)]) and not interval_hit([8.9], [(10.0, 20.0)])
    assert not interval_hit([], [(10.0, 20.0)])


def test_complete_hit_needs_every_state_of_one_alternative():
    from videoqa.v4.metrics import complete_hit
    from videoqa.v4.states import State

    st = [State(i, i * 10.0, i * 10.0 + 10, i * 10.0 + 8, i * 10.0 + 5) for i in range(4)]
    assert complete_hit([5.0, 25.0], st, [{0, 2}, {3}]) and not complete_hit([5.0, 15.0], st, [{0, 2}])


def test_spans_hit_and_s_src_as_the_frozen_study():
    from videoqa.v4.io import spans

    dev = {"source_segment": [10.0, 20.0], "visible_spans": [[11.0, 25.0], [40.0, 50.0]], "valid_segments": []}
    assert spans(dev) == [(11.0, 25.0), (40.0, 50.0)]
    assert spans(dev, strict=True) == [(11.0, 20.0)]                 # clipped to the source segment
    train = {"source_segment": [10.0, 20.0], "valid_segments": [[10.0, 20.0], [40.0, 50.0]]}
    assert spans(train) == [(10.0, 20.0), (40.0, 50.0)] and spans(train, strict=True) == [(10.0, 20.0)]


def test_qo_text_matches_the_frozen_template():
    from videoqa.v4.io import qo_text

    assert qo_text("Which?", ["a", "b c"]) == "Which? Options: a, b c"


def test_paired_difference_is_the_frozen_function():
    from videoqa.v4.metrics import paired_difference

    a = {f"q{i}": i % 2 for i in range(20)}
    b = {f"q{i}": 0 for i in range(20)}
    r = paired_difference(a, b, {f"q{i}": f"L{i % 5}" for i in range(20)})
    assert r["diff"] == 50.0 and r["n"] == 20 and r["lectures"] == 5
