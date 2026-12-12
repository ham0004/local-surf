"""Checks that need no model call (docs/v5 research log step 8). CPU only; reads v4 caches and saved selections.

  V2   frame coverage: share of questions for which some state's shown frame lies in a labelled interval (gate H1),
       with the representative frame, with the middle frame, and with either; R7 showing middle frames instead.
  A    ablation of R7 on dev2: each score removed, each score alone, and slide de-duplication removed.
  M    where R7 loses, by type: right slide shown at another time / no state frame inside the interval / ranked lower.
Writes reports/v5/checks.md. dev and dev2 are development data; nothing is chosen here.
Usage: uv run --no-sync python scripts/v5_checks.py
"""

from __future__ import annotations

import collections
import functools
import json
import os
import sys
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402

from videoqa.v4 import baselines, io, labels, metrics, signals  # noqa: E402
from videoqa.v4.statedocs import top_distinct, z  # noqa: E402
from videoqa.v4.states import load_states  # noqa: E402


@functools.lru_cache(maxsize=None)
def st(lecture):
    return load_states(f"cache/v4/states/{lecture}.json")


def main_questions(cohort):
    return [q for q in io.questions(cohort) if q.get("type", "T1") != "T4"
            and Path(f"cache/v4/ocr/{q['lecture']}.json").exists()]


def coverage(cohort):
    qs = main_questions(cohort)
    n = collections.Counter()
    for q in qs:
        sp, s = io.spans(q), st(q["lecture"])
        rep = metrics.interval_hit([x.rep_time for x in s], sp)
        mid = metrics.interval_hit([x.mid_time for x in s], sp)
        n["rep"] += rep
        n["mid"] += mid
        n["either"] += rep or mid
    return len(qs), {k: 100 * n[k] / len(qs) for k in ("rep", "mid", "either")}


def score_of(sig, w):
    return w[0] * z(sig["ocr_qo_each"]) + w[1] * z(sig["speech"]) + w[2] * z(sig["visual_qo_each"])


def pick(docs, sig, w, dedup=True, frame="rep"):
    s = score_of(sig, w)
    if dedup:
        idx = baselines.fill_to_k(top_distinct(docs, s, 4), baselines._visual_order(sig), docs, 4)
    else:
        idx = sorted(range(len(docs)), key=lambda i: (-float(s[i]), -i))[:4]
    return idx, s


def fmt(d):
    return f"{d['diff']:+.1f} ({d['lo']:+.1f}, {d['hi']:+.1f})"


def main():
    md = ["# Checks without model calls", "",
          "Development data (old dev, train2, dev2). hit@4: one of the four frames lies in a labelled interval (1 s "
          "tolerance). Intervals: 95%, lectures resampled, uncorrected.", "",
          "## V2. Frame coverage (gate H1 asks for 97% on old dev)", "",
          "| cohort | questions | representative frame | middle frame | either |", "|---|---|---|---|---|"]
    for c in ("dev", "train2", "dev2"):
        n, r = coverage(c)
        md.append(f"| {c} | {n} | {r['rep']:.1f} | {r['mid']:.1f} | {r['either']:.1f} |")
    qs = main_questions("dev2")
    lec = {q["qa_id"]: q["lecture"] for q in qs}
    variants = {"R7 (all three scores, one frame per slide)": ((1, 1, 1), True),
                "without slide text": ((0, 1, 1), True), "without speech": ((1, 0, 1), True),
                "without picture": ((1, 1, 0), True), "slide text only": ((1, 0, 0), True),
                "speech only": ((0, 1, 0), True), "picture only": ((0, 0, 1), True),
                "all three, repeats of a slide allowed": ((1, 1, 1), False),
                "without slide text, repeats allowed": ((0, 1, 1), False)}
    hit = {v: {} for v in variants}
    mid_hit, miss, frozen = {}, [], json.loads(Path("runs/v4/baselines/r7/dev2_zsum_1-1-1.json").read_text())
    for q in sorted(qs, key=lambda q: q["lecture"]):
        i, sp = q["qa_id"], io.spans(q)
        idx = signals.lecture_index("dev2", q["lecture"])
        sig = signals.question_signals("dev2", q, idx)
        for v, (w, dd) in variants.items():
            ch, s = pick(idx.docs, sig, w, dd)
            times = [float(idx.docs[k].rep_time) for k in ch]
            hit[v][i] = int(metrics.interval_hit(times, sp))
            if w == (1, 1, 1) and dd:
                assert times == frozen[i], i                         # must be the frozen R7
                states = st(q["lecture"])
                mids = {x.id: x.mid_time for x in states}
                mid_hit[i] = int(metrics.interval_hit([mids[idx.docs[k].state_id] for k in ch], sp))
                if not hit[v][i]:
                    acc = labels.accepted_states(q, states)
                    inside = [k for k, d in enumerate(idx.docs) if metrics.interval_hit([d.rep_time], sp)]
                    sh = metrics.state_hit(times, states, acc)
                    if not inside:                               # R7 cannot hit: tested first (review 2026-11-30)
                        kind = "no state's shown frame lies in the interval" + (
                            "; a state labelled as the right slide was shown" if sh else "")
                    elif sh:
                        kind = "right slide shown, at a time outside the labelled interval"
                    else:
                        order = top_distinct(idx.docs, s, len(idx.docs))
                        ids = [idx.docs[k].identity if idx.docs[k].identity >= 0 else ("u", k) for k in order]
                        want = {idx.docs[k].identity if idx.docs[k].identity >= 0 else ("u", k) for k in inside}
                        rank = min((n for n, x in enumerate(ids, 1) if x in want), default=999)
                        kind = "ranked 5-8" if rank <= 8 else "ranked 9 or lower" if rank < 999 else "other"
                        kind = "shown frame of the slide misses the interval" if rank <= 4 else kind
                    miss.append((q["type"], kind))
    s2 = json.loads(Path("runs/v4/selections/S2m/dev2.json").read_text())
    hs2 = {q["qa_id"]: int(metrics.interval_hit(s2[q["qa_id"]][:4], io.spans(q))) for q in qs}
    base = hit["R7 (all three scores, one frame per slide)"]
    d = metrics.paired_difference(mid_hit, base, lec)
    md += ["", f"R7 showing each chosen state's middle frame instead of its representative frame (dev2): "
           f"{metrics.rate(mid_hit)} against {metrics.rate(base)}; difference {fmt(d)}.", "",
           "## A. Ablation of R7 (dev2, 501 questions T1-T3, hit@4)", "",
           "| Variant | all | T1 | T2 | T3 | minus R7 | minus S2m |", "|---|---|---|---|---|---|---|"]
    for v, h in hit.items():
        by = [metrics.rate({q["qa_id"]: h[q["qa_id"]] for q in qs if q["type"] == t}) for t in ("T1", "T2", "T3")]
        a = "-" if h is base else fmt(metrics.paired_difference(h, base, lec))
        md.append(f"| {v} | {metrics.rate(h)} | " + " | ".join(map(str, by)) +
                  f" | {a} | {fmt(metrics.paired_difference(h, hs2, lec))} |")
    md.append(f"| S2m | {metrics.rate(hs2)} | | | | | - |")
    md += ["", "## M. Where R7 loses (dev2)", "", "| reason | T1 | T2 | T3 | all |", "|---|---|---|---|---|"]
    cnt = collections.Counter(miss)
    for k in sorted({k for _, k in miss}):
        row = [cnt[(t, k)] for t in ("T1", "T2", "T3")]
        md.append(f"| {k} | {row[0]} | {row[1]} | {row[2]} | {sum(row)} |")
    tot = [sum(1 for t, _ in miss if t == x) for x in ("T1", "T2", "T3")]
    md.append(f"| total | {tot[0]} | {tot[1]} | {tot[2]} | {len(miss)} |")
    Path("reports/v5").mkdir(parents=True, exist_ok=True)
    Path("reports/v5/checks.md").write_text("\n".join(md) + "\n", encoding="utf-8", newline="\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
