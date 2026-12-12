"""The development settings of every rule, written out. This file is the only place they are defined.

Rule 6 of docs/v4/FOUNDATION.md: every baseline and every method gets at most 12 development settings, and the
best one on development data is kept. The lists below ARE those settings. Do not add a 13th. If a list must
change, change it BEFORE the first development run of that rule and say so in the research log.

This module is data, not a skeleton: nothing here needs implementing.
"""

from __future__ import annotations

MAX_SETTINGS = 12

# R6: OCR word match over slide states. query: which text is matched; b: BM25 length normalisation;
# fuzzy: add the trigram containment of the options (videoqa.v4.fuzzy.ocr_fuzzy), z-summed with BM25.
R6 = [{"query": q, "b": b, "fuzzy": f}
      for q in ("q", "qo", "qo_each") for b in (0.75, 0.4) for f in (False, True)]

# R7: simple fusion over slide states. w = (frame text, speech, picture) weights of the z-sum.
R7 = [{"w": w, "fusion": "zsum"} for w in
      [(1, 1, 1), (1, 0.5, 1), (0.5, 1, 1), (1, 1, 0.5), (1, 0, 1), (0, 1, 1), (1, 1, 0), (2, 1, 1), (1, 1, 2),
       (0.5, 0.5, 1), (1, 2, 1)]] + [{"w": (1, 1, 1), "fusion": "rrf"}]

# R8: dense text retrieval over the state's text.
R8 = [{"fields": f, "query": q} for f in ("ocr", "speech", "both") for q in ("q", "qo")]

# S6 (and S7, which reuses S6's best): the picker on candidate pools. w = (picture, speech, frame text).
# frame: which frame of the chosen state is shown. picker: how the four are taken from the scores.
S6 = ([{"w": w, "frame": "rep", "picker": "top"} for w in
       [(1, 1, 1), (1, 0.5, 1), (0.5, 1, 1), (1, 1, 0.5), (1, 0, 1), (0, 1, 1), (1, 1, 2), (0.5, 0.5, 1)]]
      + [{"w": (1, 1, 1), "frame": "own", "picker": "top"},
         {"w": (1, 1, 1), "frame": "rep", "picker": "rrf"},
         {"w": (1, 1, 1), "frame": "rep", "picker": "round_robin", "slots": ("fused", "ocr", "speech", "visual")},
         {"w": (1, 1, 1), "frame": "rep", "picker": "round_robin", "slots": ("fused", "fused", "ocr", "speech")}])

# S8: the trained picker. Model settings are chosen by cross-validation on training lectures, not on dev.
S8_CV = [{"hidden": h, "features": f, "select": s}
         for h in (32, 64) for f in ("all", "no_cues") for s in ("top", "greedy_any_rho0.5")]

for _name, _grid in (("R6", R6), ("R7", R7), ("R8", R8), ("S6", S6), ("S8_CV", S8_CV)):
    assert len(_grid) <= MAX_SETTINGS, _name


def name_of(setting: dict) -> str:
    """A short, stable file-name part for a setting, for example "w1-1-1_rep_top"."""
    parts = []
    for key in sorted(setting):
        v = setting[key]
        parts.append("-".join(str(x) for x in v) if isinstance(v, (tuple, list)) else str(v))
    return "_".join(parts)
