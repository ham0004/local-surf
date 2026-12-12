"""E1 (docs/v5/research_log.md step 11): a non-Qwen answer model on the saved dev2 frames, with the v4 answer stage.

Conditions: question only, U4, S2m, R7, ORACLE. Output: runs/v5/qa/dev2/ministral3b/. Nothing of v4 is written.
Usage: uv run --no-sync python scripts/v5_reader2.py [--limit N] | --report
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from videoqa.v4 import io, metrics, qa  # noqa: E402

TAG, CONDS = "ministral3b", ("q_only", "U4", "S2m", "R7", "ORACLE")


def make(cfg):
    import torch
    from transformers import AutoModelForImageTextToText

    from videoqa.answerer_hf import HFVLMAnswerer

    class Reader(HFVLMAnswerer):
        def _load(self):                      # as the parent; Mistral3 names its image token differently
            self._torch = torch
            self._ensure_processor()
            self._model = AutoModelForImageTextToText.from_pretrained(
                self.model_id, dtype=getattr(torch, self.dtype), device_map=self.device, revision=self.revision,
                cache_dir=self.cache_dir).eval()
            c = self._model.config
            self._image_token_id = getattr(c, "image_token_id", None) or c.image_token_index

    a = cfg["answerer"]
    return Reader(model_id=a["model_id"], dtype=a["dtype"], max_new_tokens=a.get("max_new_tokens", 64),
                  revision=a["revision"], cache_dir="cache/hf/hub")


def run(limit):
    import videoqa.answerer as answerer

    v4 = qa.conditions("dev2")
    sel = {"S2m": v4["S2m"], "R7": v4["R7"]}
    for n in ("U4", "ORACLE"):
        sel[n] = json.loads(Path(f"runs/v5/selections/{n}/dev2.json").read_text(encoding="utf-8"))
    qa.MODELS[TAG] = "configs/v5_ministral3b.yaml"
    qa.conditions = lambda cohort: sel
    qa.CONTROLS = ("q_only",)
    qa.root = lambda cohort, tag: Path(f"runs/v5/qa/{cohort}/{tag}")
    answerer.make_answerer = make
    print(qa.run("dev2", TAG, limit))


def report():
    path = Path(f"runs/v5/qa/dev2/{TAG}/records.jsonl")
    rec = {(r["condition"], r["qa_id"]): r for r in map(json.loads, open(path, encoding="utf-8"))}
    qs = [q for q in io.questions("dev2") if q.get("type") != "T4"]
    lec = {q["qa_id"]: q["lecture"] for q in qs}
    acc = {c: {q["qa_id"]: int(rec[(c, q["qa_id"])]["correct"]) for q in qs} for c in CONDS}
    groups = {"all": qs, **{t: [q for q in qs if q["type"] == t] for t in ("T1", "T2", "T3")},
              "not guessable": [q for q in qs if q.get("guess_hits", 0) <= 1]}

    def diff(a, b, ids):
        d = metrics.paired_difference({i: acc[a][i] for i in ids}, {i: acc[b][i] for i in ids}, {i: lec[i] for i in ids})
        return f"{d['diff']:+.1f} ({d['lo']:+.1f}, {d['hi']:+.1f})"

    md = [f"# Second answer-model family: Ministral-3-3B (dev2, {len(qs)} questions T1-T3)", "",
          "Frames, prompt, decoding and scoring as in the Qwen runs. Rules fixed beforehand: docs/v5/research_log.md step 11.",
          "", "| Condition | " + " | ".join(f"{g} ({len(v)})" for g, v in groups.items())
          + " | forced letter | abstained | failed |", "|---|" + "---|" * (len(groups) + 3)]
    for c in CONDS:
        r = [rec[(c, q["qa_id"])] for q in qs]
        cells = [str(metrics.rate({q["qa_id"]: acc[c][q["qa_id"]] for q in v})) for v in groups.values()]
        md.append(f"| {c} | " + " | ".join(cells) + " | " + " | ".join(
            str(sum(bool(x[k]) for x in r)) for k in ("forced", "abstained", "failed")) + " |")
    md += ["", "| Difference | " + " | ".join(groups) + " |", "|---|" + "---|" * len(groups)]
    for a, b in (("ORACLE", "q_only"), ("R7", "S2m"), ("ORACLE", "R7"), ("R7", "U4")):
        md.append(f"| {a} - {b} | " + " | ".join(diff(a, b, [q["qa_id"] for q in v]) for v in groups.values()) + " |")
    t4 = [q["qa_id"] for q in io.questions("dev2") if q.get("type") == "T4"]
    md += ["", f"T4 (two slides, {len(t4)} questions, reported apart): " + ", ".join(
        f"{c} {metrics.rate({i: int(rec[(c, i)]['correct']) for i in t4})}" for c in CONDS) + "."]
    Path("reports/v5/reader2_dev2.md").write_text("\n".join(md) + "\n", encoding="utf-8", newline="\n")
    print("\n".join(md))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--report", action="store_true")
    a = p.parse_args()
    report() if a.report else run(a.limit)
