"""Write R7-L's dev2 picks (seconds) for the published-method comparison. CPU only.

Uses the weights stored by the one dev2 run (runs/v5/eval/dev2_learnw.json); no refit, no new choice.
Checks that the hit rate equals the stored one before writing.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v5_learnw as L  # noqa: E402  (sets CUDA_VISIBLE_DEVICES=-1)
import numpy as np  # noqa: E402

stored = json.loads(Path("runs/v5/eval/dev2_learnw.json").read_text(encoding="utf-8"))
w = np.array(stored["weights"])
rows = L.data("dev2")
out = {}
for r in rows:
    ch = L.baselines.fill_to_k(L.top_distinct(r["docs"], r["X"] @ w, 4), L.baselines._visual_order(r["sig"]), r["docs"], 4)
    out[r["q"]["qa_id"]] = [float(r["docs"][i].rep_time) for i in ch]
h = L.hits(rows, w)
rate = L.metrics.rate(h)
print("hit", rate, "stored", stored["hit"])
assert abs(float(rate if not isinstance(rate, dict) else rate["hit"]) - float(stored["hit"] if not isinstance(stored["hit"], dict) else stored["hit"]["hit"])) < 1e-9
Path("runs/v6/external/R7L.json").write_text(json.dumps(out), encoding="utf-8")
print(len(out), "questions written")
