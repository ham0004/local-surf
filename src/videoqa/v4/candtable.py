"""Candidate tables for the v4 pickers (S6, S7, S8). Implemented in W12.

A candidate is a frame time. Each candidate gets:
  state, identity, rep_time       its visual state (videoqa.v4.states) and that state's representative frame
  visual                          option-aware picture score: max over options of cos(frame, "question option")
                                  in MobileCLIP space (the frame's own embedding when given, else the nearest grid
                                  frame's)
  speech, ocr, ocr_fuzzy          its STATE's speech score (R5's text score, max inside the state), OCR BM25
                                  (question + option k, max over k) and option-text trigram containment
  sources                         which route proposed it ("speech", "picture", "r5", "ocr")
Nothing uses the gold option.
"""

from __future__ import annotations

import dataclasses

import numpy as np

from . import io
from .states import state_of_time


@dataclasses.dataclass
class CandTable:
    qa_id: str
    times: np.ndarray
    state: np.ndarray
    identity: np.ndarray
    rep_time: np.ndarray
    visual: np.ndarray
    speech: np.ndarray
    ocr: np.ndarray
    ocr_fuzzy: np.ndarray
    sources: list


def build(cohort: str, q: dict, idx, sig: dict, times: list[float], emb: np.ndarray | None = None,
          sources: list | None = None) -> CandTable:
    """idx: signals.LectureIndex of the question's lecture; sig: signals.question_signals(q)."""
    docs = idx.docs
    st_list = [type("S", (), {"start": d.start})() for d in docs]
    t = np.asarray(times, dtype=np.float64)
    si = np.array([state_of_time(st_list, x) for x in t], dtype=int) if len(t) else np.zeros(0, int)
    if emb is None:
        gi = np.array([int(np.argmin(np.abs(idx.times - x))) for x in t], dtype=int)
        emb = idx.emb[gi] if len(gi) else np.zeros((0, idx.emb.shape[1]), np.float32)
    qoe = io.text_embeddings([q["question"] + " " + o for o in q["options"]], "mobileclip", f"queries_{cohort}")
    vis = (np.asarray(emb, np.float32) @ qoe.T).max(1) if len(t) else np.zeros(0)
    return CandTable(q["qa_id"], t, si, np.array([docs[i].identity for i in si], dtype=int),
                     np.array([docs[i].rep_time for i in si]), vis, sig["speech"][si], sig["ocr_qo_each"][si],
                     sig["ocr_fuzzy"][si], sources or [()] * len(t))
