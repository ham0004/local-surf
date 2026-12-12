"""Train2-only ablation of R7-L (docs/v5/research_log.md step 23): the same nested-CV gradient descent with the dense score removed
(column set to zero), so only BM25, speech and picture weights are learned. Shows whether the gain needs the meaning score."""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import v5_learnw as L  # noqa: E402
from videoqa.v4 import metrics  # noqa: E402


def main():
    rows = L.data("train2")
    for r in rows:
        r["X"] = r["X"].copy()
        r["X"][:, 3] = 0.0
    lec = {r["q"]["qa_id"]: r["q"]["lecture"] for r in rows}
    r7 = L.hits(rows, L.REF)
    held = {}
    for k in range(5):
        tr = [r for r in rows if L.fold(r["q"]["lecture"], 5) != k]
        te = [r for r in rows if L.fold(r["q"]["lecture"], 5) == k]
        inner = {}
        for lam in L.LAMS:
            s = 0
            for j in range(4):
                g = lambda r: int(hashlib.sha256(("in" + r["q"]["lecture"]).encode()).hexdigest(), 16) % 4  # noqa: E731
                s += sum(L.hits([r for r in tr if g(r) == j], L.fit([r for r in tr if g(r) != j], lam)).values())
            inner[lam] = s
        lam = max(L.LAMS, key=lambda x: (inner[x], x))
        w = L.fit(tr, lam)
        held.update(L.hits(te, w))
        print("fold", k, "lam", lam, "w", [round(float(x), 2) for x in w[:3]], flush=True)
    d = metrics.paired_difference(held, r7, lec)
    print(f"without the dense score: CV hit@4 {metrics.rate(held)} vs R7 {metrics.rate(r7)}: {d['diff']:+.1f} ({d['lo']:+.1f}, {d['hi']:+.1f})")


if __name__ == "__main__":
    main()
