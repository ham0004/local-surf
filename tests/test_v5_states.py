"""Specifications for the v5 pipeline (docs/v5/DIRECTION.md) as small CPU tests.

Expected failures while the functions are skeletons. Implement, then delete the `skeleton` mark.
"""

from __future__ import annotations

import numpy as np
import pytest

skeleton = pytest.mark.xfail(raises=NotImplementedError, strict=False, reason="v5 skeleton: not implemented yet")


@skeleton
def test_time_term_is_zero_inside_and_asymmetric_outside():
    from videoqa.v5.align import AlignParams, time_term

    p = AlignParams(lam_before=10.0, lam_after=20.0)
    t = time_term(np.array([5.0, 50.0, 130.0]), start=np.array([40.0]), end=np.array([100.0]), p=p)
    assert t[1, 0] == 0.0                                   # said while the state is on screen
    assert t[0, 0] == pytest.approx(-(40.0 - 5.0) / 10.0)   # said before it appears
    assert t[2, 0] == pytest.approx(-(130.0 - 100.0) / 20.0)  # said after it has gone


@skeleton
def test_soft_align_lets_content_pull_a_line_to_the_neighbour_state():
    from videoqa.v5.align import AlignParams, soft_align

    start, end = np.array([0.0, 60.0]), np.array([60.0, 120.0])
    state_emb = np.eye(2, dtype=np.float32)
    line_emb = np.array([[0.0, 1.0]], np.float32)           # the line is about state 1 ...
    A = soft_align(np.array([55.0]), start, end, line_emb, state_emb,   # ... but is said 5 s before it appears
                   AlignParams(lam_before=10.0, lam_after=10.0, temperature=0.1, no_state=-5.0))
    assert A.shape == (1, 2) and A[0, 1] > A[0, 0] and A.sum() <= 1.0 + 1e-6


@skeleton
def test_hard_overlap_is_what_r7_uses():
    from videoqa.v5.align import hard_overlap

    H = hard_overlap(np.array([10.0, 58.0]), np.array([20.0, 64.0]), np.array([0.0, 60.0]), np.array([60.0, 120.0]))
    assert H.tolist() == [[1, 0], [1, 1]]


@skeleton
def test_state_speech_score_sums_aligned_relevance():
    from videoqa.v5.align import state_speech_score

    A = np.array([[0.9, 0.1], [0.2, 0.8]])
    assert state_speech_score(A, np.array([1.0, 0.5])).tolist() == pytest.approx([1.0, 0.5])


def _doc(i, words, prev=None, ident=None, kind="slide"):
    from videoqa.v4.statedocs import StateDoc

    return StateDoc("L", i, i * 30.0, i * 30.0 + 30, i * 30.0 + 28, i if ident is None else ident, prev, kind,
                    words, [], [], "", (0, 0))


@skeleton
def test_delta_words_and_final_build_frame():
    from videoqa.v5.builds import delta_words, frame_time

    docs = [_doc(0, ["goal"]), _doc(1, ["goal", "method"], prev=0, ident=0),
            _doc(2, ["goal", "method", "result"], prev=1, ident=0), _doc(3, ["thanks"])]
    assert delta_words(docs) == [[], ["method"], ["result"], []]
    assert frame_time(docs, 1, "own") == docs[1].rep_time and frame_time(docs, 1, "final") == docs[2].rep_time


@skeleton
def test_evidence_bearing_marks_only_builds_that_show_the_answer():
    from videoqa.v5.builds import evidence_bearing

    docs = [_doc(0, ["goal"]), _doc(1, ["goal", "learning", "rate"], prev=0, ident=0),
            _doc(2, ["goal", "learning", "rate", "decay"], prev=1, ident=0)]
    w = evidence_bearing(docs, source_states={0, 1, 2}, identity_states=set(), evidence_text="learning rate decay")
    assert w == {0: 0.5, 1: 0.5, 2: 1.0}


@skeleton
def test_not_slide_like_lecture_uses_the_fallback():
    from videoqa.v5.select import choose_with_fallback

    docs = [_doc(0, [], kind="other"), _doc(1, ["a"] * 9), _doc(2, [], kind="other")]
    times, used = choose_with_fallback(docs, np.array([0.1, 0.9, 0.2]), r5_times=[5.0, 40.0, 70.0, 80.0, 85.0])
    assert used and times == [5.0, 40.0, 70.0, 80.0]


@skeleton
def test_top1_accuracy_of_speech_to_slide_matching():
    from videoqa.v5.speechslide import top1_accuracy

    line = np.array([[1.0, 0.0], [0.0, 1.0], [0.6, 0.8]], np.float32)
    state = np.eye(2, dtype=np.float32)
    assert top1_accuracy(line, state, [(0, 0), (1, 1), (2, 0)]) == pytest.approx(2 / 3)
