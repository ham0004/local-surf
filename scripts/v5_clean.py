"""Cleaned dev2 evaluation after the data-quality meeting of 2026-12-05 (rules fixed in docs/v5/research_log.md step 15).

Filters (fixed before this script was run):
  W  picture-in-picture or decoration: the question names an inset, corner, banner, webcam, headshot, shirt, wearing, or a
     person/photograph; such a picture is on screen most of the time, so the slide label means little.
  S  answer said aloud: every content word of the correct option occurs in the speech of the source segment (the T3 rule
     of docs/v4/prompts.md applied to all types).
  G  guessable: the text-only guess was right in at least 2 of 3 option orders (guess_hits >= 2).
Clean set = T1-T3 without W and S. Reported: hit@4 on the clean set (options shown; options hidden from both selectors), by
type and by source (CHI / other); answer accuracy R7 - S2m for three readers on the clean set and on clean and not G.
CPU only; reads saved selections and answer records. Writes reports/v5/clean_dev2.md.
"""

from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from videoqa.v4 import io, metrics  # noqa: E402
from videoqa.v4.features_plus import content_words  # noqa: E402

PIP = re.compile(r"\b(inset|corner|banner|webcam|headshot|shirt|wearing|person|people|photograph|photo)\b", re.I)


def said_aloud(q):
    a, b = q["source_segment"]
    speech = " ".join(t for s, e, t in io.transcript("dev2", q["lecture"]) if s < b and e > a)
    w = content_words(q["options"][q["answer_index"]])
    return bool(w) and w <= content_words(speech)


def load(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def main():
    allq = [q for q in io.questions("dev2") if q.get("type") != "T4"]
    flags = {q["qa_id"]: {"W": bool(PIP.search(q["question"])), "S": said_aloud(q), "G": (q.get("guess_hits") or 0) >= 2}
             for q in allq}
    clean = [q for q in allq if not flags[q["qa_id"]]["W"] and not flags[q["qa_id"]]["S"]]
    lec = {q["qa_id"]: q["lecture"] for q in allq}
    sel = {"S2m": load("runs/v4/selections/S2m/dev2.json"), "R7": load("runs/v4/baselines/r7/dev2_zsum_1-1-1.json"),
           "S2m, options hidden": load("runs/v5/reworded/s2m_noopt.json"),
           "R7, options hidden": load("runs/v5/reworded/r7noopt_original.json")}
    hit = {k: {q["qa_id"]: int(metrics.interval_hit(v[q["qa_id"]][:4], io.spans(q))) for q in allq} for k, v in sel.items()}

    def d(a, b, ids):
        x = metrics.paired_difference({i: a[i] for i in ids}, {i: b[i] for i in ids}, {i: lec[i] for i in ids})
        return f"{x['diff']:+.1f} ({x['lo']:+.1f}, {x['hi']:+.1f})"

    n = len(allq)
    md = ["# dev2 after cleaning (rules: docs/v5/research_log.md step 15)", "",
          f"T1-T3: {n} questions. Removed: picture-in-picture or decoration {sum(f['W'] for f in flags.values())}, answer said aloud "
          f"{sum(f['S'] for f in flags.values())} (both {sum(f['W'] and f['S'] for f in flags.values())}). Clean: {len(clean)}. Of the clean "
          f"ones, guessable from text (2 or 3 of 3) {sum(flags[q['qa_id']]['G'] for q in clean)}. Development data; descriptive.", "",
          "## Finding the slide (hit@4)", "", "| group | questions | S2m | R7 | R7 - S2m | R7 - S2m, options hidden from both |",
          "|---|---|---|---|---|---|"]
    groups = {"all T1-T3 (before cleaning)": allq, "clean": clean}
    for t in ("T1", "T2", "T3"):
        groups[f"clean {t}"] = [q for q in clean if q["type"] == t]
    groups["clean CHI"] = [q for q in clean if q["lecture"].startswith("CHI")]
    groups["clean other sources"] = [q for q in clean if not q["lecture"].startswith("CHI")]
    groups["clean, not guessable"] = [q for q in clean if not flags[q["qa_id"]]["G"]]
    for g, qs in groups.items():
        ids = [q["qa_id"] for q in qs]
        md.append(f"| {g} | {len(ids)} | {metrics.rate({i: hit['S2m'][i] for i in ids})} | {metrics.rate({i: hit['R7'][i] for i in ids})} | "
                  f"{d(hit['R7'], hit['S2m'], ids)} | {d(hit['R7, options hidden'], hit['S2m, options hidden'], ids)} |")
    md += ["", "## Answer accuracy, R7 - S2m (refusal counts as wrong)", "", "| reader | clean | clean, not guessable |", "|---|---|---|"]
    for name, p in (("Qwen3-VL-4B", "runs/v4/qa/dev2/qwen3vl4b/records.jsonl"), ("Qwen3-VL-2B", "runs/v4/qa/dev2/qwen3vl2b/records.jsonl"),
                    ("Ministral-3-3B", "runs/v5/qa/dev2/ministral3b/records.jsonl")):
        rec = {(r["condition"], r["qa_id"]): int(r["correct"]) for r in map(json.loads, open(p, encoding="utf-8"))}
        acc = {c: {q["qa_id"]: rec[(c, q["qa_id"])] for q in allq} for c in ("S2m", "R7")}
        cells = []
        for qs in (clean, groups["clean, not guessable"]):
            ids = [q["qa_id"] for q in qs]
            cells.append(f"{metrics.rate({i: acc['R7'][i] for i in ids})} vs {metrics.rate({i: acc['S2m'][i] for i in ids})}: "
                         f"{d(acc['R7'], acc['S2m'], ids)}")
        md.append(f"| {name} | " + " | ".join(cells) + " |")
    Path("reports/v5/clean_dev2.md").write_text("\n".join(md) + "\n", encoding="utf-8", newline="\n")
    Path("runs/v5/clean_flags_dev2.json").write_text(json.dumps(flags), encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
