"""Learned fusion weights (meeting 2026-12-06b; docs/v5/research_log.md step 20). CPU only.

score of a slide state = w . (z BM25, z speech, z picture, z dense), w >= 0, no bias. Loss per question: softmax over the lecture's
states, cross-entropy on the probability mass of the accepted states (the right slide and its repeats), plus lam * ||w - (1,1,1,0)||^2.
Fitted by gradient descent (Adam on log-weights, so they stay positive). Outer 5-fold CV by lecture on train2 (folds as step 19);
an inner 4-fold CV by lecture picks lam from {0.01, 0.1, 1, 10}. Report: outer-fold hit@4 minus R7, T2, weights per fold.
Keep rule (fixed before running): at least +1.5 with a lower bound above zero and T2 losing no more than 1 point; then one dev2 run.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from videoqa.v4 import baselines, io, labels, metrics, signals  # noqa: E402
from videoqa.v4.statedocs import top_distinct, z  # noqa: E402
from videoqa.v4.states import load_states  # noqa: E402

LAMS, REF = (0.01, 0.1, 1.0, 10.0), np.array([1.0, 1.0, 1.0, 0.0])


def data(cohort):
    rows = []
    for q in sorted((q for q in io.questions(cohort) if q.get("type", "T1") != "T4"), key=lambda q: q["lecture"]):
        idx = signals.lecture_index(cohort, q["lecture"])
        sig = signals.question_signals(cohort, q, idx)
        X = np.stack([z(sig["ocr_qo_each"]), z(sig["speech"]), z(sig["visual_qo_each"]),
                      z(signals.dense_text(cohort, q, idx, "ocr", "qo"))], 1)
        acc = labels.accepted_states(q, load_states(f"cache/v4/states/{q['lecture']}.json"))
        pos = np.array([d.state_id in acc for d in idx.docs])
        rows.append(dict(q=q, X=X, pos=pos, docs=idx.docs, sig=sig))
    return rows


def fit(rows, lam, steps=300):
    lw = torch.zeros(4, requires_grad=True)
    with torch.no_grad():
        lw[:] = torch.log(torch.tensor([1.0, 1.0, 1.0, 0.05]))
    opt = torch.optim.Adam([lw], lr=0.05)
    data_ = [(torch.tensor(r["X"], dtype=torch.float32), torch.tensor(r["pos"])) for r in rows if r["pos"].any()]
    ref = torch.tensor(REF, dtype=torch.float32)
    for _ in range(steps):
        opt.zero_grad()
        w = lw.exp()
        loss = sum(-(torch.logsumexp(X @ w * 1.0 + torch.where(p, 0.0, -1e9), 0) - torch.logsumexp(X @ w, 0)) for X, p in data_) / len(data_)
        (loss + lam * ((w - ref) ** 2).sum()).backward()
        opt.step()
    return lw.exp().detach().numpy()


def hits(rows, w):
    out = {}
    for r in rows:
        s = r["X"] @ w
        ch = baselines.fill_to_k(top_distinct(r["docs"], s, 4), baselines._visual_order(r["sig"]), r["docs"], 4)
        out[r["q"]["qa_id"]] = int(metrics.interval_hit([float(r["docs"][i].rep_time) for i in ch], io.spans(r["q"])))
    return out


def fold(lec, k):
    return int(hashlib.sha256(lec.encode()).hexdigest(), 16) % k


def main():
    rows = data("train2")
    lec = {r["q"]["qa_id"]: r["q"]["lecture"] for r in rows}
    r7 = hits(rows, REF)
    held, per = {}, []
    for k in range(5):
        tr = [r for r in rows if fold(r["q"]["lecture"], 5) != k]
        te = [r for r in rows if fold(r["q"]["lecture"], 5) == k]
        inner = {}
        for lam in LAMS:
            s = 0
            for j in range(4):
                a = [r for r in tr if int(hashlib.sha256(("in" + r["q"]["lecture"]).encode()).hexdigest(), 16) % 4 != j]
                b = [r for r in tr if int(hashlib.sha256(("in" + r["q"]["lecture"]).encode()).hexdigest(), 16) % 4 == j]
                s += sum(hits(b, fit(a, lam)).values())
            inner[lam] = s
        lam = max(LAMS, key=lambda x: (inner[x], x))
        w = fit(tr, lam)
        held.update(hits(te, w))
        per.append((k, lam, [round(float(x), 2) for x in w]))
        print("fold", k, "lam", lam, "w", per[-1][2], flush=True)
    t2 = [r["q"]["qa_id"] for r in rows if r["q"]["type"] == "T2"]
    d = metrics.paired_difference(held, r7, lec)
    d2 = metrics.paired_difference({i: held[i] for i in t2}, {i: r7[i] for i in t2}, {i: lec[i] for i in t2})
    keep = d["diff"] >= 1.5 and d["lo"] > 0 and d2["diff"] >= -1.0
    md = ["# Learned fusion weights (gradient descent), train2", "",
          f"{len(rows)} questions, 5-fold CV by lecture, inner CV for the regularisation. Rule: docs/v5/research_log.md step 20.", "",
          "| fold | regularisation | weights (BM25, speech, picture, dense) |", "|---|---|---|"]
    md += [f"| {k} | {lam} | {w} |" for k, lam, w in per]
    md += ["", f"Cross-validated hit@4 {metrics.rate(held)} against R7 {metrics.rate(r7)}: {d['diff']:+.1f} ({d['lo']:+.1f}, {d['hi']:+.1f}); "
           f"T2 {d2['diff']:+.1f} ({d2['lo']:+.1f}, {d2['hi']:+.1f}).", f"**Decision: {'one dev2 run' if keep else 'stop; R7 stays'}.**"]
    Path("reports/v5/learnw_train2.md").write_text("\n".join(md) + "\n", encoding="utf-8", newline="\n")
    Path("runs/v5/eval/train2_learnw.json").write_text(json.dumps({"per_fold": per, "keep": keep}), encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__" and len(sys.argv) == 1:
    main()


def final():
    """The single dev2 run (rule in docs/v5/research_log.md step 21): weights fitted on all of train2 with lam 0.1 (chosen in
    every fold), scored once on dev2 against frozen R7."""
    r = json.loads(Path("runs/v5/eval/train2_learnw.json").read_text(encoding="utf-8"))
    if not r["keep"]:
        raise SystemExit("train2 decision was stop")
    if Path("runs/v5/eval/dev2_learnw.json").exists():
        raise SystemExit("dev2 was already run once")
    w = fit(data("train2"), 0.1)
    rows = data("dev2")
    lec = {x["q"]["qa_id"]: x["q"]["lecture"] for x in rows}
    a, b = hits(rows, w), hits(rows, REF)
    t2 = [x["q"]["qa_id"] for x in rows if x["q"]["type"] == "T2"]
    d = metrics.paired_difference(a, b, lec)
    d2 = metrics.paired_difference({i: a[i] for i in t2}, {i: b[i] for i in t2}, {i: lec[i] for i in t2})
    keep = d["diff"] >= 1.0 and d["lo"] > 0 and d2["diff"] >= 0
    out = {"weights": [float(x) for x in w], "hit": metrics.rate(a), "r7": metrics.rate(b), "diff": d, "t2": d2, "keep": keep}
    Path("runs/v5/eval/dev2_learnw.json").write_text(json.dumps(out), encoding="utf-8")
    print(json.dumps(out, indent=1))


if __name__ == "__main__" and len(sys.argv) > 1 and sys.argv[1] == "final":
    final()
