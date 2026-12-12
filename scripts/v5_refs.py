"""V1 (docs/v5/PLAN_2026-11-26.md): answer accuracy floor and ceiling on dev2, with the frozen v4 answer stage.

Two reference conditions, four frames each, no transcript:
  U4      four evenly spaced frames, at (i + 0.5) / 4 of the lecture (floor: no selection at all);
  ORACLE  the midpoints of up to four labelled visible spans (longest first; T4 also its second slide's spans),
          filled with R7's frames when there are fewer than four spans (ceiling: the labelled slide is always shown).
The v4 answer stage (videoqa.v4.qa) runs unchanged; only its condition list and output folder are redirected to
runs/v5/qa/<cohort>/<model>/. Selections are written to runs/v5/selections/<name>/<cohort>.json.
Usage: uv run --no-sync python scripts/v5_refs.py [--model qwen3vl4b] [--limit N]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from videoqa.v4 import io, qa  # noqa: E402

COH = "dev2"


def uniform4(duration: float) -> list[float]:
    return [round((i + 0.5) / 4 * duration, 3) for i in range(4)]


def oracle(q: dict, fill: list[float]) -> list[float]:
    spans = [tuple(s) for s in q.get("visible_spans", [])] + [tuple(s) for s in q.get("visible_spans_b", [])]
    spans = sorted(set(spans), key=lambda s: s[0] - s[1])[:4]           # longest first
    times = [round((a + b) / 2, 3) for a, b in spans]
    for t in fill:
        if len(times) >= 4:
            break
        if all(abs(t - x) > 2.0 for x in times):
            times.append(t)
    return sorted(times)


def selections() -> dict[str, dict]:
    r7 = qa.conditions(COH)["R7"]
    u4, orc = {}, {}
    for q in io.questions(COH):
        times, _ = io.features(COH, q["lecture"])
        u4[q["qa_id"]] = uniform4(float(times[-1]) + 1.0)
        orc[q["qa_id"]] = oracle(q, r7.get(q["qa_id"], []))
    out = {"U4": u4, "ORACLE": orc}
    for name, sel in out.items():
        p = Path("runs/v5/selections") / name / f"{COH}.json"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(sel), encoding="utf-8")
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="qwen3vl4b", choices=sorted(qa.MODELS))
    p.add_argument("--limit", type=int, default=0)
    a = p.parse_args()
    sel = selections()
    qa.conditions = lambda cohort: sel                       # redirect: only the two references
    qa.CONTROLS = ()
    qa.root = lambda cohort, tag: Path(f"runs/v5/qa/{cohort}/{tag}")
    print(qa.run(COH, a.model, a.limit))


if __name__ == "__main__":
    main()
