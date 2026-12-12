"""T5 pilot (docs/v5/T5_pilot.md): questions whose answer is spoken, not written. train2 lectures only.

  generate   Nemotron calls (cached in runs/v5/t5/gen_cache.jsonl, own ledger, cap 120 calls); filters F1, G1, G2, G3
  validate   GPU: Qwen3-VL-4B answers each kept question three ways (question only, slide frame only, speech only)
  report     reports/v5/t5_pilot.md
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import v4_questions as V  # noqa: E402
from m3av_questions import parse, segments, words  # noqa: E402
from videoqa.v2.budget import CallBudget  # noqa: E402
from videoqa.v4 import io  # noqa: E402

OUT = ROOT / "runs/v5/t5"
PROMPT = ROOT / "docs/v5/T5_pilot.md"
MAX_TRIED, TARGET = 60, 30


def prompt() -> str:
    t = PROMPT.read_text(encoding="utf-8")
    a = t.index("```", t.index("## Generator")) + 3
    a = t.index("\n", a) + 1
    return t[a:t.index("```", a)].rstrip("\n")


def cw(text: str) -> set[str]:
    return V.content_words(text)


class Gen(V.Gen):
    def __init__(self):  # same calling code as v4, own cache and ledger
        OUT.mkdir(parents=True, exist_ok=True)
        self.api = V.APIVLMAnswerer(V.MODEL, max_tokens=4096)
        self.budget = CallBudget(OUT / "budget.json", 120, 6 * 3600.0)
        self.cache_path, self.cache = OUT / "gen_cache.jsonl", {}
        if self.cache_path.exists():
            for line in self.cache_path.read_text(encoding="utf-8").splitlines():
                r = json.loads(line)
                self.cache[r["key"]] = r
        import threading
        self.lock = threading.Lock()


def candidates():
    lecs = json.loads((ROOT / "data/m3av2/cohorts.json").read_text(encoding="utf-8"))["train2"]
    out = []
    for lec in lecs:
        try:
            segs = segments(lec)
        except FileNotFoundError:
            continue
        ok = [i for i, s in enumerate(segs) if i > 0 and s["end"] - s["start"] >= 8 and len(words(s.get("speech_text", ""))) >= 40]
        if ok:
            i = min(ok, key=lambda i: hashlib.sha256(f"v5-t5:{lec}:{segs[i]['start']}".encode()).hexdigest())
            out.append((lec, segs, i))
    return sorted(out, key=lambda x: hashlib.sha256(f"v5-t5:{x[0]}:{x[1][x[2]]['start']}".encode()).hexdigest())


def check(q, seg):
    if not q or not isinstance(q.get("question"), str) or not isinstance(q.get("options"), list) or len(q["options"]) != 4:
        return "F1"
    opts = [str(o).strip() for o in q["options"]]
    if len({o.lower() for o in opts}) != 4 or not all(opts) or q.get("answer_index") not in (0, 1, 2, 3):
        return "F1"
    ev, speech, ocr = str(q.get("evidence_speech", "")), seg.get("speech_text", ""), seg.get("ocr_text", "")
    e = cw(ev)
    if not e or len(e & cw(speech)) / len(e) < 0.8:
        return "G1 not in speech"
    c = cw(opts[q["answer_index"]])
    if c and len(c & cw(ocr)) / len(c) >= 0.5:
        return "G2 on the slide"
    qw = cw(q["question"])
    if qw and len(qw & e) / len(qw) >= 0.6:
        return "G3 copied from speech"
    return ""


def generate():
    g, tmpl, rows = Gen(), prompt(), []
    path = OUT / "questions.jsonl"
    done = {json.loads(x)["qa_id"] for x in open(path, encoding="utf-8")} if path.exists() else set()
    kept = sum(json.loads(x)["kept"] for x in open(path, encoding="utf-8")) if path.exists() else 0
    for n, (lec, segs, i) in enumerate(candidates()[:MAX_TRIED]):
        seg = segs[i]
        qa_id = f"t5:{lec}:{seg['start']}"
        if qa_id in done:
            continue
        if kept >= TARGET:
            break
        text = tmpl.replace("{ocr}", seg.get("ocr_text", "")[:3000]).replace("{speech}", seg.get("speech_text", "")[:2500])
        reply = g.call(f"v5-t5:{qa_id}", [V._img(lec, seg), {"type": "text", "text": text}])
        q = parse(reply)
        why = check(q, seg)
        rec = {"qa_id": qa_id, "lecture": lec, "start": seg["start"], "end": seg["end"], "filter": why, "kept": not why}
        if not why:
            opts, key = V._order(qa_id, {"options": q["options"], "answer_index": q["answer_index"]})
            rec.update(question=q["question"], options=opts, answer_index=key, evidence_speech=q["evidence_speech"],
                       speech=seg.get("speech_text", ""), ocr=seg.get("ocr_text", ""))
            kept += 1
        with open(path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print(n + 1, qa_id, why or "kept", flush=True)
    print("kept", kept, "calls", g.budget.calls)


def validate():
    import torch  # noqa: F401

    from videoqa.answerer import AnswerRequest, make_answerer
    from videoqa.config import load_config
    from videoqa.frames import decode_at
    from videoqa.schemas import TranscriptSegment
    from videoqa.v4 import qa

    qa._no_allocator_warmup()
    model = make_answerer(load_config(qa.MODELS["qwen3vl4b"]))
    model.ensure_loaded()
    rows = [json.loads(x) for x in open(OUT / "questions.jsonl", encoding="utf-8")]
    out = []
    for r in rows:
        if not r["kept"]:
            continue
        mid = (r["start"] + r["end"]) / 2
        frames = decode_at(io.video_path("train2", r["lecture"]), [mid]).frames
        speech = [TranscriptSegment("s0", float(r["start"]), float(r["end"]), r["speech"])]
        res = {}
        for name, ex, fr in (("question_only", [], []), ("slide_only", [], frames), ("speech_only", speech, [])):
            ans, _ = model.answer(AnswerRequest(r["question"], r["options"], ex, fr))
            res[name] = ans.option_index == r["answer_index"]
        out.append(dict(r, validation=res, valid=res["speech_only"] and not res["slide_only"]))
        print(r["qa_id"], res, flush=True)
    (OUT / "validated.jsonl").write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in out), encoding="utf-8")


def report():
    rows = [json.loads(x) for x in open(OUT / "questions.jsonl", encoding="utf-8")]
    val = [json.loads(x) for x in open(OUT / "validated.jsonl", encoding="utf-8")] if (OUT / "validated.jsonl").exists() else []
    from collections import Counter
    f = Counter(r["filter"] or "kept by filters" for r in rows)
    good = [v for v in val if v["valid"]]
    md = ["# T5 pilot (rules: docs/v5/T5_pilot.md)", "", f"Tried {len(rows)} segments (one per train2 lecture).", "",
          "| outcome | count |", "|---|---|"] + [f"| {k} | {v} |" for k, v in f.most_common()]
    if val:
        md += ["", f"Validation by Qwen3-VL-4B on {len(val)} filtered questions: kept (speech right, slide wrong) {len(good)}; "
               f"speech only right {sum(v['validation']['speech_only'] for v in val)}; slide only right "
               f"{sum(v['validation']['slide_only'] for v in val)}; question only right {sum(v['validation']['question_only'] for v in val)} "
               f"(guessable share among kept: {sum(v['validation']['question_only'] for v in good)}/{len(good)}).",
               "", f"Kept share of tried segments: {100 * len(good) / max(1, len(rows)):.0f}% (go rule: at least 30%)."]
        md += ["", "## Kept questions", ""] + [f"- **{v['question']}** {v['options']} key {'ABCD'[v['answer_index']]}; speech: \"{v['evidence_speech']}\""
                                                 for v in good]
    (ROOT / "reports/v5").mkdir(parents=True, exist_ok=True)
    (ROOT / "reports/v5/t5_pilot.md").write_text("\n".join(md) + "\n", encoding="utf-8", newline="\n")
    print("\n".join(md))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=("generate", "validate", "report"))
    {"generate": generate, "validate": validate, "report": report}[p.parse_args().stage]()
