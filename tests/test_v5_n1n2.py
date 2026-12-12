import hashlib
from pathlib import Path

import numpy as np

from videoqa.v4.baselines import r7_fusion
from videoqa.v4.statedocs import StateDoc
from videoqa.v5.fusion import coverage_max, overlap_aware
from videoqa.v5.wordfix import build_vocab, repair_words, repaired_docs, split_token


def doc(i, words):
    return StateDoc("lecture", i, i, i + 1, i + 0.5, i, None, "slide", words, [], [], "", (i, i + 1))


def test_split_token():
    vocab = build_vocab(["Making waves, waves in May", "making"])
    assert vocab == {"making": 2, "waves": 2, "may": 1}
    assert split_token("makingwaves", vocab) == ["making", "waves"]
    assert split_token("makingwaves", dict(vocab, makingwaves=1)) == ["makingwaves"]
    assert split_token("may8", vocab) == ["may8"]
    assert split_token("may8", vocab, min_len=4) == ["may", "8"]
    assert split_token("may2026", vocab) == ["may", "2026"]
    assert split_token("makingzz", vocab) == ["makingzz"]


def test_repair_keeps_original_once_and_preserves_raw_docs():
    vocab = {"making": 4, "waves": 3}
    raw = doc(0, ["makingwaves", "waves"])
    assert repair_words(raw.ocr_words, vocab) == ["makingwaves", "making", "waves", "waves"]
    assert repaired_docs([raw], vocab, False)[0].ocr_words == ["making", "waves", "waves"]
    assert raw.ocr_words == ["makingwaves", "waves"]


def test_coverage_max():
    docs = [doc(0, ["making", "waves", "waves"]), doc(1, ["light"])]
    assert coverage_max(docs, "What waves?", ["making waves", "light"]) == 2 / 3
    assert coverage_max(docs, "what", []) == 0
    assert coverage_max([], "waves", []) == 0


def test_overlap_aware_weights_and_threshold():
    docs = [doc(i, ["waves"]) for i in range(5)]
    sig = {"question": "waves", "options": ["light"], "speech": np.zeros(5),
           "visual_qo_each": np.arange(5), "ocr_qo_each": np.array([10, 0, 0, 0, 0])}
    baseline = r7_fusion(docs, sig)
    visual = r7_fusion(docs, sig, w=(0, 1, 1))
    assert baseline != visual
    assert overlap_aware(docs, sig, tau=1, alpha=1) == baseline
    assert overlap_aware(docs, sig, tau=0.5, alpha=0) == baseline
    assert overlap_aware(docs, sig, tau=0.51, alpha=0) == visual


def test_folds_are_deterministic(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "-1")
    from v5_run import fold

    lectures = ["lecture-A", "lecture-B", "slide lecture"]
    expected = {s: int(hashlib.sha256(s.encode()).hexdigest(), 16) % 5 for s in lectures}
    assert {s: fold(s) for s in lectures} == {s: fold(s) for s in reversed(lectures)} == expected
