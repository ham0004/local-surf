"""Work order W18 report: every system on a cohort, by question type, with paired contrasts and the gates.

    uv run python scripts/v4_report.py --cohort dev2

Main numbers use question types T1-T3 (T4 needs two slides and is reported separately, as declared in
docs/v4/prompts.md). Selections are read from runs/v4/selections/<system>/<cohort>.json and
runs/v4/baselines/<rule>/<cohort>_<kept setting>.json. Development data only; nothing here chooses a setting.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from videoqa.v4.guard import force_cpu

force_cpu()

from videoqa.v4 import grids, io, labels, metrics, states  # noqa: E402

SYSTEMS = ["S1", "S2m", "R4", "R5", "R6", "R7", "R8", "S6", "S7", "S7-nh", "S7-lite", "S8"]
NAMES = {"S1": "S1 tuned pipeline (old)", "S2m": "S2m trained locator (old best)", "R4": "R4 option-aware dense",
         "R5": "R5 VSI-inspired", "R6": "R6 frame-text word match", "R7": "R7 simple fusion over states",
         "R8": "R8 dense text", "S6": "S6 new picker on S2m pools", "S7": "S7 wide pool (S2m + R5 + text)",
         "S7-nh": "S7-nh (S1 picture + R5 + text)", "S7-lite": "S7-lite (R5 + text)", "S8": "S8 trained picker"}


def load(cohort: str) -> dict:
    settings = json.loads(Path("docs/v4/settings.json").read_text(encoding="utf-8"))
    out = {}
    for s in SYSTEMS:
        if s in ("R6", "R7", "R8"):
            p = Path("runs/v4/baselines") / s.lower() / f"{cohort}_{grids.name_of(settings[s.lower()]['setting'])}.json"
        else:
            p = Path("runs/v4/selections") / s / f"{cohort}.json"
        if p.exists():
            out[s] = json.loads(p.read_text(encoding="utf-8"))
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--cohort", default="dev2")
    a = p.parse_args()
    qs_all = [q for q in io.questions(a.cohort) if (Path("cache/v4/ocr") / f"{q['lecture']}.json").exists()]
    sel = load(a.cohort)
    sel = {k: v for k, v in sel.items() if all(q["qa_id"] in v for q in qs_all)}
    main_qs = [q for q in qs_all if q.get("type", "T1") != "T4"]
    t4 = [q for q in qs_all if q.get("type") == "T4"]
    lec = {q["qa_id"]: q["lecture"] for q in qs_all}
    st_cache: dict = {}

    def st(l):
        if l not in st_cache:
            st_cache[l] = states.load_states(f"cache/v4/states/{l}.json")
        return st_cache[l]

    res = {}
    for s, ch in sel.items():
        h = {q["qa_id"]: int(metrics.interval_hit(ch[q["qa_id"]], io.spans(q))) for q in main_qs}
        hs = {q["qa_id"]: int(metrics.interval_hit(ch[q["qa_id"]], io.spans(q, strict=True))) for q in main_qs}
        sh = {q["qa_id"]: int(metrics.state_hit(ch[q["qa_id"]], st(q["lecture"]), labels.accepted_states(q, st(q["lecture"])))) for q in main_qs}
        both = {q["qa_id"]: int(metrics.interval_hit(ch[q["qa_id"]], [tuple(x) for x in q["visible_spans"]])
                                and metrics.interval_hit(ch[q["qa_id"]], [tuple(x) for x in q.get("visible_spans_b", [])])) for q in t4}
        res[s] = {"hit": h, "src": hs, "state": sh, "t4": both}
    types = ["T1", "T2", "T3"]
    by_t = {t: [q["qa_id"] for q in main_qs if q.get("type", "T1") == t] for t in types}
    ng = [q["qa_id"] for q in main_qs if q.get("guess_hits") is not None and q["guess_hits"] <= 1]
    md = [f"# All systems on {a.cohort} (W18; development data, settings frozen on old dev)", "",
          f"Main measure on {len(main_qs)} questions of types T1-T3 ({len({lec[q['qa_id']] for q in main_qs})} lectures); "
          f"T4 ({len(t4)} two-slide questions) reported separately as 'both slides shown'. "
          "hit@4 and S-src: automatic labelled intervals (1 s tolerance); state_hit@4: our slide states. Speaker "
          "separation from training lectures is unverified (M3AV has no speaker ids).", "",
          "| System | hit@4 | S-src | state_hit@4 | " + " | ".join(f"hit@4 {t} (n={len(by_t[t])})" for t in types)
          + (f" | hit@4 not guessable (n={len(ng)})" if ng else "") + f" | T4 both (n={len(t4)}) |",
          "|---|---|---|---|" + "---|" * len(types) + ("---|" if ng else "") + "---|"]
    for s in sel:
        r = res[s]
        cells = [metrics.rate(r["hit"]), metrics.rate(r["src"]), metrics.rate(r["state"])]
        cells += [metrics.rate({q: r["hit"][q] for q in by_t[t]}) for t in types]
        if ng:
            cells.append(metrics.rate({q: r["hit"][q] for q in ng}))
        cells.append(metrics.rate(r["t4"]) if t4 else "-")
        md.append(f"| {NAMES[s]} | " + " | ".join(str(c) for c in cells) + " |")
    md += ["", "## Paired differences (hit@4 on T1-T3, points, 95% interval, lectures resampled, uncorrected)", "",
           "| Contrast | all T1-T3 | T1 | T2 | T3 |", "|---|---|---|---|---|"]
    pairs = [("R7", "S2m"), ("R7", "R5"), ("S7-lite", "S2m"), ("S7-lite", "R7"), ("S6", "S2m"), ("R6", "R7"), ("R8", "R7"), ("S8", "S7-lite"), ("S8", "R7")]
    for x, y in pairs:
        if x in res and y in res:
            cells = []
            for ids in [list(res[x]["hit"])] + [by_t[t] for t in types]:
                d = metrics.paired_difference({q: res[x]["hit"][q] for q in ids}, {q: res[y]["hit"][q] for q in ids}, lec)
                cells.append(f"{d['diff']:+.1f} ({d['lo']:+.1f}, {d['hi']:+.1f})")
            md.append(f"| {x} - {y} | " + " | ".join(cells) + " |")
    gates = {}
    if "S2m" in res:
        frozen = json.loads(Path("docs/v4/settings.json").read_text(encoding="utf-8")).get("s7_pool", {}).get("value")
        best = {"lite": "S7-lite", "nh": "S7-nh", "full": "S7"}.get(frozen)   # chosen on old dev, never on this cohort
        if best in res:
            d = metrics.paired_difference(res[best]["hit"], res["S2m"]["hit"], lec)
            gates["G1"] = {"best": best, "minus_S2m": d, "pass": d["diff"] >= 3.0}
    kept_s8 = json.loads(Path("docs/v4/settings.json").read_text(encoding="utf-8")).get("s8", {}).get("kept")
    fin = "S8" if kept_s8 and "S8" in res else "S7-lite"      # W19 keep rule decides, not the file
    if fin in res and "R7" in res:
        d1 = metrics.paired_difference(res[fin]["hit"], res["R7"]["hit"], lec)
        d2 = metrics.paired_difference(res[fin]["state"], res["R7"]["state"], lec)
        gates["G3"] = {"finalist": fin, "hit_minus_R7": d1, "state_minus_R7": d2, "pass": max(d1["diff"], d2["diff"]) >= 1.5}
    md += ["", "## Gates (DIRECTION section 6)", "", "```", json.dumps(gates, indent=1), "```"]
    out = Path(f"reports/v4/upgrade_{a.cohort}.md")
    out.write_text("\n".join(md) + "\n", encoding="utf-8")
    Path(f"runs/v4/report_{a.cohort}.json").write_text(json.dumps({"gates": gates, "rates": {s: metrics.rate(r["hit"]) for s, r in res.items()}}), encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
