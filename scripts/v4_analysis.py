"""Free analyses after the v4 close (plan step 1, review meeting 2026-11-26). CPU only, no model calls.

Reads the W20 answer records (runs/v4/qa/dev2/<model>/records.jsonl), the dev2 questions and the v4 caches, and writes
reports/v4/analysis_dev2.md:
  1a  conversion: accuracy when the labelled slide is among the four frames vs when it is not, by type and guessability;
  1b  figure questions (T2): does a hit change the answer? S2m -> R7 transitions;
  1d  word overlap: hit@4 by quartile of the share of question+option content words found in the lecture's
      slide text of the source states (a leakage check: questions were generated from slide text).
Usage: uv run --no-sync python scripts/v4_analysis.py
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from videoqa.v4 import io, labels, metrics  # noqa: E402
from videoqa.v4.features_plus import content_words  # noqa: E402
from videoqa.v4.signals import lecture_index  # noqa: E402

COH = "dev2"
SYSTEMS = ("S2m", "R5", "R7", "S7-lite")
OUT = Path("reports/v4/analysis_dev2.md")


def records(tag: str) -> dict[tuple[str, str], dict]:
    out = {}
    for line in open(f"runs/v4/qa/{COH}/{tag}/records.jsonl", encoding="utf-8"):
        r = json.loads(line)
        out[(r["condition"], r["qa_id"])] = r
    return out


def pct(xs) -> str:
    return f"{100 * np.mean(xs):.1f} ({len(xs)})" if len(xs) else "-"


def main() -> None:
    qs = [q for q in io.questions(COH) if q.get("type", "T1") != "T4"]
    qid = {q["qa_id"]: q for q in qs}
    lines = ["# Free analyses on dev2 (T1-T3, 501 questions)", "",
             "Plan step 1 of the review meeting of 2026-11-26. Saved answer records only; no new model calls. "
             "hit = one of the four shown frames lies in a labelled interval (1 s tolerance). Not guessable = "
             "guess_hits <= 1. Cells: percent correct (number of questions).", ""]
    hit = {}
    for tag in ("qwen3vl4b", "qwen3vl2b"):
        rec = records(tag)
        lines += [f"## 1a. Accuracy given hit and given miss ({tag})", "",
                  "| System | group | correct when hit | correct when missed | difference |", "|---|---|---|---|---|"]
        for s in SYSTEMS:
            groups = {"all": qs, "T1": [q for q in qs if q["type"] == "T1"], "T2": [q for q in qs if q["type"] == "T2"],
                      "T3": [q for q in qs if q["type"] == "T3"],
                      "not guessable": [q for q in qs if q.get("guess_hits", 0) <= 1]}
            for g, sub in groups.items():
                h, m = [], []
                for q in sub:
                    r = rec.get((s, q["qa_id"]))
                    if r is None:
                        continue
                    ok = int(metrics.interval_hit(r["frame_times"], io.spans(q)))
                    hit[(tag, s, q["qa_id"])] = ok
                    (h if ok else m).append(int(r["correct"]))
                d = 100 * (np.mean(h) - np.mean(m)) if h and m else float("nan")
                lines.append(f"| {s} | {g} | {pct(h)} | {pct(m)} | {d:+.1f} |")
        lines.append("")
        # 1b: T2 transitions S2m -> R7
        t2 = [q for q in qs if q["type"] == "T2"]
        cell = defaultdict(lambda: [0, 0, 0])            # (hit S2m, hit R7) -> [n, correct S2m, correct R7]
        for q in t2:
            a, b = rec.get(("S2m", q["qa_id"])), rec.get(("R7", q["qa_id"]))
            if not a or not b:
                continue
            k = (hit[(tag, "S2m", q["qa_id"])], hit[(tag, "R7", q["qa_id"])])
            cell[k][0] += 1
            cell[k][1] += int(a["correct"])
            cell[k][2] += int(b["correct"])
        lines += [f"## 1b. Figure questions (T2): S2m -> R7 ({tag})", "",
                  "| S2m shows the slide | R7 shows the slide | questions | S2m correct | R7 correct | net |",
                  "|---|---|---|---|---|---|"]
        for k in sorted(cell):
            n, ca, cb = cell[k]
            lines.append(f"| {'yes' if k[0] else 'no'} | {'yes' if k[1] else 'no'} | {n} | {ca} | {cb} | {cb - ca:+d} |")
        lines.append("")
    # 1b': within-question switches, pooled over system pairs and both readers (same question, slide shown by one
    # system and not by the other): change in correctness when the slide is gained
    lines += ["## 1b'. Within-question effect of showing the labelled slide (pooled)", "",
              "For every reader and every question where some of the four systems show the labelled slide and some do "
              "not: mean correct with the slide minus mean correct without it (one value per reader and question). "
              "Same question, so no question mix; the other frames differ too, so this is not a pure slide effect.",
              "", "| type | reader-question pairs | mean change in correctness (points) | 95% interval (lectures) |", "|---|---|---|---|"]
    rng = np.random.default_rng(0)
    for g in ("all", "T1", "T2", "T3"):
        diffs = defaultdict(list)
        for tag in ("qwen3vl4b", "qwen3vl2b"):
            rec = records(tag)
            for q in qs:
                if g != "all" and q["type"] != g:
                    continue
                w, wo = [], []
                for s in SYSTEMS:
                    r = rec.get((s, q["qa_id"]))
                    if r is not None:
                        (w if hit[(tag, s, q["qa_id"])] else wo).append(int(r["correct"]))
                if w and wo:                              # one value per reader and question (review 2026-11-30)
                    diffs[q["lecture"]].append(np.mean(w) - np.mean(wo))
        lec = list(diffs)
        allv = [x for v in diffs.values() for x in v]
        boot = [np.mean([x for l in rng.choice(lec, len(lec)) for x in diffs[l]]) for _ in range(2000)]
        lo, hi = np.percentile(boot, [2.5, 97.5])
        lines.append(f"| {g} | {len(allv)} | {100 * np.mean(allv):+.1f} | {100 * lo:+.1f}, {100 * hi:+.1f} |")
    lines.append("")
    # 1d: word overlap with the source slide text
    ov = {}
    for q in qs:
        idx = lecture_index(COH, q["lecture"])
        st = io_states(q["lecture"])
        ids = labels.source_states(q, st)
        words = {w for d in idx.docs if d.state_id in ids for w in d.ocr_words}
        qw = content_words(q["question"] + " " + " ".join(q["options"]))
        ov[q["qa_id"]] = len(qw & words) / max(len(qw), 1)
    bins = [("none (0)", lambda v: v == 0), ("low (0-0.25]", lambda v: 0 < v <= 0.25),
            ("mid (0.25-0.5]", lambda v: 0.25 < v <= 0.5), ("high (> 0.5)", lambda v: v > 0.5)]
    lines += ["## 1d. hit@4 by word overlap with the source slide's text (4B records' frames)", "",
              "Overlap = share of question+option content words found in the OCR words of the source states. "
              "Note: RapidOCR often glues neighbouring words (\"makingwaves\"), which lowers the measured overlap.", "",
              "| overlap | questions | " + " | ".join(f"{s} hit@4" for s in SYSTEMS) + " | R7 - S2m |",
              "|---|---|" + "---|" * (len(SYSTEMS) + 1)]
    for name, f in bins:
        sub = [i for i, v in ov.items() if f(v)]
        row = [100 * np.mean([hit[("qwen3vl4b", s, i)] for i in sub if ("qwen3vl4b", s, i) in hit]) for s in SYSTEMS]
        types = ", ".join(f"{t} {sum(qid[i]['type'] == t for i in sub)}" for t in ("T1", "T2", "T3"))
        lines.append(f"| {name} ({types}) | {len(sub)} | " + " | ".join(f"{x:.1f}" for x in row) +
                     f" | {row[2] - row[0]:+.1f} |")
    OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


def io_states(lecture: str):
    from videoqa.v4.states import load_states
    return load_states(f"cache/v4/states/{lecture}.json")


if __name__ == "__main__":
    main()
