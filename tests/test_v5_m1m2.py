from itertools import product

import numpy as np

from videoqa.v4 import signals, statedocs
from videoqa.v4.states import State
from videoqa.v5.align import content_speech, lagged_speech, speech_windows
from videoqa.v5.builds import chain_final_times


def test_lagged_speech_matches_r7_and_expands_monotonically(monkeypatch):
    times = np.arange(0.0, 20.0, 2.0)
    states = [State(i, a, b, a, a) for i, (a, b) in enumerate([(0, 6), (6, 12), (12, 20)])]
    lines = [(3.0, 5.0, "first"), (15.0, 17.0, "second")]
    docs = statedocs.build_docs("toy", states, {}, lines, times)
    idx = signals.LectureIndex("toy", docs, times, np.ones((len(times), 1)), lines, np.array([[0.9], [0.4]]))
    monkeypatch.setattr(signals.io, "text_embeddings", lambda texts, *_: np.ones((len(texts), 1)))
    q = {"lecture": "toy", "question": "first?", "options": ["second"]}
    expected = signals.question_signals("train2", q, idx)["speech"]
    ts = signals._vsi().text_score(times, [(a, b) for a, b, _ in lines], idx.line_mpnet[:, 0])
    lags = (0, 2, 4, 8)
    scores = {}
    for lb, la in product(lags, repeat=2):
        scores[lb, la] = lagged_speech(ts, speech_windows(docs, times, lb, la))
        for i, d in enumerate(docs):
            mask = (d.start - lb <= times) & (times < d.end + la)
            assert scores[lb, la][i] == ts[mask].max()
    np.testing.assert_array_equal(scores[0, 0], expected)
    for lb, la in scores:
        for larger_lb, larger_la in scores:
            if larger_lb >= lb and larger_la >= la:
                assert np.all(scores[larger_lb, larger_la] >= scores[lb, la])
    assert scores[2, 0][1] > expected[1]


def test_content_speech_rescores_only_selected_states():
    times = np.array([0., 2., 4.])
    spans = [(0., 4.)]
    relevance = np.array([0.3])
    windows = [slice(0, 2), slice(1, 3)]
    scorer = signals._vsi().text_score
    lagged = lagged_speech(scorer(times, spans, relevance), windows)
    scores = content_speech(times, spans, relevance, np.array([[0.5, 1.]]), windows, lagged, [0], 1.)
    assert scores[0] == scorer(times, spans, relevance * 1.5)[windows[0]].max()
    assert scores[0] > lagged[0]
    assert scores[1] == lagged[1]


def test_chain_final_times():
    states = [State(i, i * 10, i * 10 + 10, i * 10 + 2, i * 10 + 5, build_prev=prev)
              for i, prev in enumerate([None, 0, 1, None])]
    selected = [12, 32, 2, 22]
    assert chain_final_times(states, selected, "own") == selected
    assert chain_final_times(states, selected, "final") == [22, 32, 22, 22]
