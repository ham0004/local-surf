"""Per-question state signals shared by the baselines (R6-R8) and the v4 pickers. Implemented in W10.

For one question of a cohort this returns, for every visual state of its lecture, the scores the rules fuse:
  ocr_q, ocr_qo, ocr_qo_each (BM25 of the state's OCR words; b=0.75 and b=0.4 variants), ocr_fuzzy (trigram
  containment of the option texts), speech (R5's text score: boosted MPNet line similarity spread over time,
  maximum over the state's grid times), visual_q, visual_qo_each (MobileCLIP frame-text cosine, maximum over the
  state's grid frames and over the query variants), and dense text similarities for R8.
Nothing here uses the gold option, evidence_text or any M3AV annotation (FOUNDATION rule 5).
"""

from __future__ import annotations

import dataclasses
import functools
import sys
from pathlib import Path

import numpy as np

from . import io, ocr_cache, statedocs
from .fuzzy import ocr_fuzzy
from .states import load_states

STATES = Path("cache/v4/states")
OCR = Path("cache/v4/ocr")


@dataclasses.dataclass
class LectureIndex:
    lecture: str
    docs: list
    times: np.ndarray
    emb: np.ndarray
    lines: list
    line_mpnet: np.ndarray


@functools.lru_cache(maxsize=64)
def lecture_index(cohort: str, lecture: str) -> LectureIndex:
    st = load_states(str(STATES / f"{lecture}.json"))
    ocr = ocr_cache.load(str(OCR / f"{lecture}.json"))
    times, emb = io.features(cohort, lecture)
    lines = io.transcript(cohort, lecture)
    docs = statedocs.build_docs(lecture, st, ocr, lines, times)
    lm = io.text_embeddings([t for _, _, t in lines], "mpnet", f"lines_{lecture}") if lines else np.zeros((0, 768), np.float32)
    return LectureIndex(lecture, docs, times, emb, lines, lm)


def _vsi():
    s = str(Path(__file__).resolve().parents[3] / "scripts")
    if s not in sys.path:
        sys.path.insert(0, s)
    import m3av_vsi  # noqa: PLC0415

    return m3av_vsi


def question_signals(cohort: str, q: dict, idx: LectureIndex | None = None) -> dict[str, np.ndarray]:
    """All per-state signals for one question (arrays of length = number of states)."""
    idx = idx or lecture_index(cohort, q["lecture"])
    docs, question, options = idx.docs, q["question"], q["options"]
    qv = statedocs.queries(question, options)
    out = {}
    for name, texts in qv.items():
        out[f"ocr_{name}"] = statedocs.ocr_bm25(docs, texts, b=0.75)
        out[f"ocr_{name}_b04"] = statedocs.ocr_bm25(docs, texts, b=0.4)
    out["ocr_fuzzy"] = ocr_fuzzy(docs, options)
    # speech: R5's exact text score over the grid, then the maximum inside each state
    if len(idx.lines):
        qm = io.text_embeddings([question + " " + " ".join(options)], "mpnet", f"queries_{cohort}")[0]
        ts = _vsi().text_score(idx.times.astype(np.float64), [(a, b) for a, b, _ in idx.lines], idx.line_mpnet @ qm)
    else:
        ts = np.zeros(len(idx.times))
    out["speech"] = np.array([ts[d.grid_idx[0]:d.grid_idx[1]].max() for d in docs])
    qe = io.text_embeddings([question], "mobileclip", f"queries_{cohort}")
    qoe = io.text_embeddings(qv["qo_each"], "mobileclip", f"queries_{cohort}")
    out["visual_q"] = statedocs.visual_scores(docs, idx.emb, qe)
    out["visual_qo_each"] = statedocs.visual_scores(docs, idx.emb, qoe)
    return out


def dense_text(cohort: str, q: dict, idx: LectureIndex, fields: str, query: str) -> np.ndarray:
    """R8: bge-small cosine between the query (q: question; qo: question + options) and the state's text."""
    docs = idx.docs
    if fields == "ocr":
        texts = [d.ocr_text or " ".join(d.ocr_words) for d in docs]
    elif fields == "speech":
        texts = [d.speech_text for d in docs]
    else:
        texts = [((d.ocr_text or " ".join(d.ocr_words)) + " " + d.speech_text).strip() for d in docs]
    te = io.text_embeddings(texts, "bge-small", f"state_{fields}_{idx.lecture}")
    qt = q["question"] if query == "q" else q["question"] + " " + " ".join(q["options"])
    qe = io.text_embeddings(["Represent this sentence for searching relevant passages: " + qt], "bge-small",
                            f"queries_{cohort}")[0]
    s = te @ qe
    s[[not t.strip() for t in texts]] = -1.0
    return s.astype(np.float64)
