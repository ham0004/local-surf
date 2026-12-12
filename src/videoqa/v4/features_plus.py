"""Upgrades U1 and U2: per-candidate features that add frame text and slide states to the old picker features.

SKELETON. CPU. The old 18 features come from scripts/v3_head_b.py (FEATURE_NAMES, stage_features); read them from
the saved pools, do not recompute them differently. No feature may use the gold option.
"""

from __future__ import annotations

import re

import numpy as np

# The trained picker reads only these features. Each is computed inside one candidate pool from the candidate table
# (videoqa.v4.candtable) and the lecture's states; none uses the gold option, the evidence text or M3AV annotations.
FEATURES = [
    "z_visual", "z_speech", "z_ocr", "z_fuzzy",          # the three routes' scores, standardised within the pool
    "visual_raw", "fuzzy_raw",                            # unstandardised option-aware picture score and containment
    "rank_visual", "rank_speech", "rank_ocr",             # rank within the pool / pool size (0 = best)
    "agree_os", "agree_ov",                               # min(z_ocr, z_speech), min(z_ocr, z_visual)
    "ocr_generic",                                        # mean word overlap of the state with all other states
    "state_len_log", "state_slide", "state_words_log", "state_pos", "is_build_last", "to_rep",
    "same_identity", "pool_n_log",
    "src_speech", "src_picture", "src_r5", "src_ocr",
    "cue_figure", "cue_number", "cue_slide",
]
NO_CUES = [f for f in FEATURES if not f.startswith("cue_")]
CUE_WORDS = {
    "cue_figure": ("figure", "graph", "chart", "plot", "diagram", "image", "picture", "table", "icon"),
    "cue_number": ("how many", "how much", "percent", "number", "value"),      # or any digit in the question
    "cue_slide": ("slide", "listed", "shown", "written", "according to"),
}
STOP = set("a an the of to in on at for and or but is are was were be it this that with as by what which who how why "
           "when where do does did from".split())


def content_words(text: str) -> set[str]:
    """Lower-case tokens of `text` without stopwords and without one-character tokens."""
    return {w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in STOP and len(w) > 1}


def cues(question: str) -> dict[str, float]:
    t = question.lower()
    out = {k: float(any(w in t for w in ws)) for k, ws in CUE_WORDS.items()}
    out["cue_number"] = max(out["cue_number"], float(any(c.isdigit() for c in t)))
    return out


def _z(x):
    x = np.asarray(x, float)
    return (x - x.mean()) / (x.std() + 1e-6) if len(x) and np.any(x != x[0]) else np.zeros(len(x))


def _rank(x):
    x = np.asarray(x, float)
    r = np.empty(len(x))
    r[np.argsort(-x, kind="stable")] = np.arange(len(x))
    return r / max(len(x) - 1, 1)


def candidate_features(ct, docs: list, question: str, generic: np.ndarray, duration: float) -> np.ndarray:
    """(n candidates, len(FEATURES)) float32 for one pool. ct: candtable.CandTable; docs: the lecture's state
    documents; generic: fuzzy.genericness over the lecture's states (computed once per lecture)."""
    n = len(ct.times)
    if n == 0:
        return np.zeros((0, len(FEATURES)), np.float32)
    zv, zs, zo, zf = _z(ct.visual), _z(ct.speech), _z(ct.ocr), _z(ct.ocr_fuzzy)
    later = {d.build_prev for d in docs if d.build_prev is not None}
    cu = cues(question)
    rows = []
    ident_counts = {}
    for i in ct.identity:
        ident_counts[int(i)] = ident_counts.get(int(i), 0) + 1
    for i in range(n):
        d = docs[int(ct.state[i])]
        length = max(d.end - d.start, 1e-3)
        src = set(ct.sources[i]) if ct.sources else set()
        rows.append([zv[i], zs[i], zo[i], zf[i], ct.visual[i], ct.ocr_fuzzy[i],
                     _rank(ct.visual)[i], _rank(ct.speech)[i], _rank(ct.ocr)[i],
                     min(zo[i], zs[i]), min(zo[i], zv[i]), generic[int(ct.state[i])],
                     np.log1p(length), float(d.kind == "slide"), np.log1p(len(set(d.ocr_words))),
                     d.start / max(duration, 1.0), float(d.state_id not in later),
                     abs(ct.times[i] - d.rep_time) / length,
                     ident_counts.get(int(ct.identity[i]), 1) - 1 if int(ct.identity[i]) >= 0 else 0, np.log1p(n),
                     float("speech" in src), float("picture" in src), float("r5" in src), float("ocr" in src),
                     cu["cue_figure"], cu["cue_number"], cu["cue_slide"]])
    return np.asarray(rows, dtype=np.float32)
