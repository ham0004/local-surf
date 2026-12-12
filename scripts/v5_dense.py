"""A (design meeting 2026-12-06; docs/v5/research_log.md step 18): a fourth, meaning-based slide-text score in R7.

Score per slide state = wb*z(BM25 of OCR) + ws*z(speech) + wp*z(picture) + wd*z(dense), where dense = bge-small cosine between
question+options and the state's OCR text (videoqa.v4.signals.dense_text, fields "ocr", query "qo"). One setting takes
max(z BM25, z dense) as the text term. Top four different slides, as R7. 12 settings fixed beforehand (GRID), chosen on train2
by 5-fold cross-validation over lectures; ties go to frozen R7, then the smaller dense weight. CPU only.

  cv      train2: every setting's hit@4 (all and T2), the cross-validated estimate against R7, the decision by the step 18 rule
  final   dev2: the chosen setting once against R7 (only if the cv decision says "advance")
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402

from videoqa.v4 import baselines, io, metrics, signals  # noqa: E402
from videoqa.v4.statedocs import top_distinct, z  # noqa: E402

GRID = {  # (BM25, speech, picture, dense); "max" = max(z BM25, z dense) as the text term
    "R7 1-1-1-0": (1, 1, 1, 0), "1-1-1-0.25": (1, 1, 1, 0.25), "1-1-1-0.5": (1, 1, 1, 0.5), "1-1-1-1": (1, 1, 1, 1),
    "0.75-1-1-0.25": (0.75, 1, 1, 0.25), "0.5-1-1-0.5": (0.5, 1, 1, 0.5), "0-1-1-1": (0, 1, 1, 1),
    "1-0.5-1-0.5": (1, 0.5, 1, 0.5), "1-1-2-0.5": (1, 1, 2, 0.5), "1-1-2-0": (1, 1, 2, 0), "1-0.5-1-0": (1, 0.5, 1, 0),
    "max(BM25,dense)-1-1": "max"}
OUT = Path("runs/v5/eval")


def choose(docs, sig, dense, w):
    zb, zs, zp, zd = z(sig["ocr_qo_each"]), z(sig["speech"]), z(sig["visual_qo_each"]), z(dense)
    score = (np.maximum(zb, zd) + zs + zp) if w == "max" else w[0] * zb + w[1] * zs + w[2] * zp + w[3] * zd
    idx = baselines.fill_to_k(top_distinct(docs, score, 4), baselines._visual_order(sig), docs, 4)
    return [float(docs[i].rep_time) for i in idx]


def evaluate(cohort, names):
    qs = [q for q in io.questions(cohort) if q.get("type", "T1") != "T4"]
    hits, meta = {n: {} for n in names}, {}
    for q in sorted(qs, key=lambda q: q["lecture"]):
        idx = signals.lecture_index(cohort, q["lecture"])
        sig = signals.question_signals(cohort, q, idx)
        dense = signals.dense_text(cohort, q, idx, "ocr", "qo")
        meta[q["qa_id"]] = {"lecture": q["lecture"], "type": q["type"]}
        for n in names:
            hits[n][q["qa_id"]] = int(metrics.interval_hit(choose(idx.docs, sig, dense, GRID[n]), io.spans(q)))
    return hits, meta


def fmt(d):
    return f"{d['diff']:+.1f} ({d['lo']:+.1f}, {d['hi']:+.1f})"


def cv():
    names = list(GRID)
    hits, meta = evaluate("train2", names)
    lec = {i: m["lecture"] for i, m in meta.items()}
    fold = {i: int(hashlib.sha256(m["lecture"].encode()).hexdigest(), 16) % 5 for i, m in meta.items()}
    order = {n: (0 if n.startswith("R7") else 1, 0 if GRID[n] == "max" else GRID[n][3]) for n in names}

    def best(ids):
        return max(names, key=lambda n: (sum(hits[n][i] for i in ids), -order[n][0], -order[n][1]))

    held, picked = {}, {}
    for k in range(5):
        picked[k] = best([i for i in meta if fold[i] != k])
        held.update({i: hits[picked[k]][i] for i in meta if fold[i] == k})
    t2 = [i for i, m in meta.items() if m["type"] == "T2"]
    d = metrics.paired_difference(held, hits["R7 1-1-1-0"], lec)
    d2 = metrics.paired_difference({i: held[i] for i in t2}, {i: hits["R7 1-1-1-0"][i] for i in t2}, {i: lec[i] for i in t2})
    winner = best(list(meta))
    advance = d["diff"] >= 1.5 and d["lo"] > 0 and d2["diff"] >= -1.0 and not winner.startswith("R7")
    md = ["# Fourth score (meaning-based slide text): train2 cross-validation", "",
          f"{len(meta)} questions T1-T3, 99 lectures. Rule (docs/v5/research_log.md step 18): advance one setting to dev2 only if "
          "the cross-validated gain over R7 is at least +1.5 with a lower bound above 0 and figure questions (T2) lose no more "
          "than 1 point.", "", "| setting (BM25-speech-picture-dense) | hit@4 | T2 | minus R7 |", "|---|---|---|---|"]
    for n in names:
        md.append(f"| {n} | {metrics.rate(hits[n])} | {metrics.rate({i: hits[n][i] for i in t2})} | "
                  f"{'-' if n.startswith('R7') else fmt(metrics.paired_difference(hits[n], hits['R7 1-1-1-0'], lec))} |")
    md += ["", f"Chosen per fold: {', '.join(picked[k] for k in range(5))}. Cross-validated estimate: {metrics.rate(held)} against "
           f"R7 {metrics.rate(hits['R7 1-1-1-0'])}: {fmt(d)}; T2 {fmt(d2)}. Best on all of train2: {winner}.",
           f"**Decision: {'advance ' + winner + ' to one dev2 run' if advance else 'stop; R7 stays; the grid is a robustness table'}.**"]
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "train2_dense.json").write_text(json.dumps({"hits": hits, "picked": picked, "winner": winner, "advance": advance}),
                                           encoding="utf-8")
    Path("reports/v5/dense_train2.md").write_text("\n".join(md) + "\n", encoding="utf-8", newline="\n")
    print("\n".join(md))


def final():
    r = json.loads((OUT / "train2_dense.json").read_text(encoding="utf-8"))
    if not r["advance"]:
        raise SystemExit("the train2 decision was 'stop'; dev2 is not run")
    w = r["winner"]
    hits, meta = evaluate("dev2", ["R7 1-1-1-0", w])
    lec = {i: m["lecture"] for i, m in meta.items()}
    t2 = [i for i, m in meta.items() if m["type"] == "T2"]
    d = metrics.paired_difference(hits[w], hits["R7 1-1-1-0"], lec)
    d2 = metrics.paired_difference({i: hits[w][i] for i in t2}, {i: hits["R7 1-1-1-0"][i] for i in t2}, {i: lec[i] for i in t2})
    print(f"dev2 {w}: {fmt(d)}; T2 {fmt(d2)}; kept: {d['diff'] >= 1.0 and d['lo'] > 0 and d2['diff'] >= 0}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=("cv", "final"))
    {"cv": cv, "final": final}[p.parse_args().stage]()
