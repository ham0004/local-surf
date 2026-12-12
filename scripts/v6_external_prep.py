"""Published-method comparison (docs/v5/research_log.md step 34): inputs and scoring, run with the project venv.

prep:  runs/v6/external/manifest.json with, per dev2 question, the video, the query text and the slide states
       (representative time and identity) that ColQwen2 ranks. The query is io.qo_text(question, options), the same
       text R7 and S2m use (meeting rule: the same query for every selector).
score: hit@4 of every runs/v4/selections/<system>/dev2.json for QCA, FOCUS, ColQwen2 next to R7, R7-L, S2m, and paired
       differences from R7 (lectures resampled), written to reports/v6/external_dev2.md. Descriptive only.
CPU only.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
os.chdir(ROOT)

from videoqa.v4 import io, metrics, states  # noqa: E402

OUT = ROOT / "runs/v6/external"


def prep(cohort="dev2"):
    qs = io.questions(cohort)
    lectures = sorted({q["lecture"] for q in qs})
    lec = {}
    for name in lectures:
        st = states.load_states(str(ROOT / f"cache/v4/states/{name}.json"))
        lec[name] = dict(video=str(Path(io.video_path(cohort, name)).resolve()),
                         states=[dict(id=s.id, rep_time=s.rep_time, identity=s.identity) for s in st])
    rows = [dict(qa_id=q["qa_id"], lecture=q["lecture"], type=q.get("type", "T1"),
                 query=io.qo_text(q["question"], q["options"])) for q in qs]
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / ("manifest.json" if cohort == "dev2" else f"manifest_{cohort}.json")).write_text(json.dumps(dict(lectures=lec, questions=rows), indent=1), encoding="utf-8")
    print(f"{len(rows)} questions, {len(lec)} lectures ({cohort})")


SYSTEMS = {"R7": "runs/v4/baselines/r7/dev2_zsum_1-1-1.json", "S2m": "runs/v4/selections/S2m/dev2.json", "R7-L": "runs/v6/external/R7L.json",
           "QCA": "runs/v6/external/QCA.json", "FOCUS": "runs/v6/external/FOCUS.json",
           "ColQwen2": "runs/v6/external/ColQwen2.json"}


def score():
    qs = [q for q in io.questions("dev2") if q.get("type", "T1") in ("T1", "T2", "T3")]
    lec = {q["qa_id"]: q["lecture"] for q in qs}
    sel = {k: json.loads(Path(v).read_text(encoding="utf-8")) for k, v in SYSTEMS.items() if Path(v).exists()}
    hit = {k: {q["qa_id"]: int(metrics.interval_hit(v[q["qa_id"]][:4], io.spans(q))) for q in qs} for k, v in sel.items()}
    n4 = {k: sum(len(set(round(t, 1) for t in v[q["qa_id"]][:4])) for q in qs) / len(qs) for k, v in sel.items()}
    md = ["# Published methods on dev2 (T1-T3, 501 questions), hit@4", "",
          "Development data; descriptive. Same query text (question with options) for every system; 4 frames; authors' "
          "code and defaults otherwise (forced changes: docs/v5/research_log.md step 35).", "",
          "| System | hit@4 | mean distinct frames | minus R7, points (95% interval) |", "|---|---|---|---|"]
    for k in sel:
        if k == "R7":
            diff = "-"
        else:
            d = metrics.paired_difference(hit[k], hit["R7"], lec)
            diff = f"{d['diff']:+.1f} ({d['lo']:+.1f}, {d['hi']:+.1f})"
        md.append(f"| {k} | {metrics.rate(hit[k])} | {n4[k]:.2f} | {diff} |")
    out = ROOT / "reports/v6/external_dev2.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


def check():
    """Step 37: ColQwen2 on slide states minus ColQwen2 on uniform frames, train2 T1-T3, paired over lectures."""
    qs = {q["qa_id"]: q for q in io.questions("train2") if q.get("type", "T1") != "T4"}
    lec = {i: q["lecture"] for i, q in qs.items()}
    hit = {}
    for arm in ("states", "uniform"):
        sel = json.loads((OUT / f"ColQwen2_train2_{arm}.json").read_text(encoding="utf-8"))
        hit[arm] = {i: int(metrics.interval_hit(sel[i][:4], io.spans(q))) for i, q in qs.items()}
    d = metrics.paired_difference(hit["states"], hit["uniform"], lec)
    res = dict(states=metrics.rate(hit["states"]), uniform=metrics.rate(hit["uniform"]), diff=d, states_help=d["lo"] > 0)
    (OUT / "check_train2.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    {"prep": prep, "score": score, "check": check}[sys.argv[1]](*sys.argv[2:])
