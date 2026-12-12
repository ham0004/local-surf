"""T5 pilot 2 (docs/v5/T5_pilot2.md). train2 only. Stages: generate, validate, report. Output runs/v5/t5b/."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import v5_t5 as P1  # noqa: E402
from m3av_questions import parse, segments, words  # noqa: E402
from videoqa.v2.budget import CallBudget  # noqa: E402
from videoqa.v4 import io  # noqa: E402

OUT = ROOT / "runs/v5/t5b"
RULES = ROOT / "docs/v5/T5_pilot2.md"
N_LECT = 38
BAD_SLIDE = re.compile(r"title|outline|agenda|acknowledg|thank|disclos|reference|question|contact", re.I)
ABS = re.compile(r"\b(always|only|every|never)\b", re.I)


def prompt():
    t = RULES.read_text(encoding="utf-8")
    a = t.index("```", t.index("## Generator")) + 3
    a = t.index("\n", a) + 1
    return t[a:t.index("```", a)].rstrip("\n")


class Gen(P1.Gen):
    def __init__(self):
        super().__init__()
        OUT.mkdir(parents=True, exist_ok=True)
        self.budget = CallBudget(OUT / "budget.json", 80, 4 * 3600.0)
        self.api.max_tokens = 16000          # 4096 was used up by the model's reasoning: empty replies (log step 28)
        self.cache_path, self.cache = OUT / "gen_cache.jsonl", {}
        if self.cache_path.exists():
            for line in self.cache_path.read_text(encoding="utf-8").splitlines():
                r = json.loads(line)
                self.cache[r["key"]] = r


def adds(seg):
    ocr = P1.cw(seg.get("ocr_text", ""))
    sents = [s for s in re.split(r"(?<=[.?!])\s+", seg.get("speech_text", "")) if len(words(s)) >= 8]
    return sum(1 for s in sents if P1.cw(s) and len(P1.cw(s) & ocr) / len(P1.cw(s)) < 0.2) >= 2


def lectures():
    used = {c[0] for c in P1.candidates()[:P1.MAX_TRIED]} | {json.loads(x)["lecture"] for x in open(P1.OUT / "questions.jsonl", encoding="utf-8")}
    lecs = json.loads((ROOT / "data/m3av2/cohorts.json").read_text(encoding="utf-8"))["train2"]
    out = []
    for lec in sorted(lecs, key=lambda x: hashlib.sha256(f"v5-t5b:{x}".encode()).hexdigest()):
        if lec in used:
            continue
        try:
            segs = segments(lec)
        except FileNotFoundError:
            continue
        ok = [i for i, s in enumerate(segs) if i > 0 and 15 <= s["end"] - s["start"] <= 90
              and 40 <= len(words(s.get("speech_text", ""))) <= 250 and not BAD_SLIDE.search(s.get("ocr_text", "")) and adds(s)]
        if ok:
            out.append((lec, segs, min(ok, key=lambda i: hashlib.sha256(f"v5-t5b:{lec}:{segs[i]['start']}".encode()).hexdigest())))
        if len(out) == N_LECT:
            break
    return out


def check(q, seg):
    if q and q.get("skip"):
        return "skip"
    why = P1.check(q, seg)
    if why:
        return why
    opts = [str(o).strip() for o in q["options"]]
    k = q["answer_index"]
    if any(abs(len(o.split()) - len(opts[k].split())) > 3 for o in opts):
        return "L lengths"
    if P1.cw(q["question"]) & P1.cw(opts[k]):
        return "S stem shares a word with the key"
    if any(ABS.search(o) for o in opts):
        return "A absolute word"
    return ""


def generate():
    g, tmpl = Gen(), prompt()
    path = OUT / "questions.jsonl"
    done = {json.loads(x)["qa_id"] for x in open(path, encoding="utf-8")} if path.exists() else set()
    for n, (lec, segs, i) in enumerate(lectures(), 1):
        seg = segs[i]
        qa_id = f"t5b:{lec}:{seg['start']}"
        if qa_id in done:
            continue
        text = tmpl.replace("{ocr}", seg.get("ocr_text", "")[:3000]).replace("{speech}", seg.get("speech_text", "")[:2500])
        q = parse(g.call(f"v5-t5b:{qa_id}", [P1.V._img(lec, seg), {"type": "text", "text": text}]))
        why = check(q, seg)
        rec = {"qa_id": qa_id, "lecture": lec, "start": seg["start"], "end": seg["end"], "filter": why, "kept": not why}
        if not why:
            opts, key = P1.V._order(qa_id, {"options": q["options"], "answer_index": q["answer_index"]})
            rec.update(question=q["question"], options=opts, answer_index=key, evidence_speech=q["evidence_speech"], fact=q.get("fact"),
                       speech=seg.get("speech_text", ""), ocr=seg.get("ocr_text", ""))
        with open(path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print(n, qa_id, why or "kept", flush=True)
    print("calls", g.budget.calls)


def validate():
    from videoqa.answerer import AnswerRequest, make_answerer
    from videoqa.config import load_config
    from videoqa.frames import decode_at
    from videoqa.schemas import TranscriptSegment
    from videoqa.v4 import qa

    qa._no_allocator_warmup()
    model = make_answerer(load_config(qa.MODELS["qwen3vl4b"]))
    model.ensure_loaded()
    out = []
    for r in (json.loads(x) for x in open(OUT / "questions.jsonl", encoding="utf-8")):
        if not r["kept"]:
            continue
        frames = decode_at(io.video_path("train2", r["lecture"]), [(r["start"] + r["end"]) / 2]).frames
        speech = [TranscriptSegment("s0", float(r["start"]), float(r["end"]), r["speech"])]
        res = {}
        for order in ("hash", "reverse"):
            opts = r["options"] if order == "hash" else r["options"][::-1]
            key = r["answer_index"] if order == "hash" else 3 - r["answer_index"]
            for name, ex, fr in (("question_only", [], []), ("slide_only", [], frames), ("speech_only", speech, [])):
                ans, _ = model.answer(AnswerRequest(r["question"], opts, ex, fr))
                res[f"{name}_{order}"] = ans.option_index == key
        valid = res["speech_only_hash"] and res["speech_only_reverse"] and not any(
            res[f"{n}_{o}"] for n in ("question_only", "slide_only") for o in ("hash", "reverse"))
        out.append(dict(r, validation=res, valid=valid))
        print(r["qa_id"], valid, flush=True)
    (OUT / "validated.jsonl").write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in out), encoding="utf-8")


def report():
    rows = [json.loads(x) for x in open(OUT / "questions.jsonl", encoding="utf-8")]
    val = [json.loads(x) for x in open(OUT / "validated.jsonl", encoding="utf-8")]
    good = [v for v in val if v["valid"]]
    rate = lambda n: 100 * sum(v["validation"][f"{n}_hash"] for v in val) / max(1, len(val))  # noqa: E731
    f = Counter(r["filter"] or "passed filters" for r in rows)
    go = len(good) >= 10 and rate("question_only") <= 45 and rate("speech_only") >= 80
    md = ["# T5 pilot 2 (rules: docs/v5/T5_pilot2.md)", "", f"Segments tried: {len(rows)}.", "", "| outcome | count |", "|---|---|"]
    md += [f"| {k} | {v} |" for k, v in f.most_common()]
    md += ["", f"Validation on {len(val)} questions (hash order): speech only right {rate('speech_only'):.0f}%, slide only right "
           f"{rate('slide_only'):.0f}%, question only right {rate('question_only'):.0f}%. Kept (all checks, both orders): {len(good)} of "
           f"{len(rows)}.", "", f"**Go rule (numbers part): {'met' if go else 'not met'}.** The 10-question reading check follows.", "",
           "## Kept questions (hash order)", ""]
    for v in sorted(good, key=lambda v: hashlib.sha256(v["qa_id"].encode()).hexdigest()):
        md.append(f"- **{v['question']}** {v['options']} key {'ABCD'[v['answer_index']]}; speech: \"{v['evidence_speech']}\"")
    (ROOT / "reports/v5/t5_pilot2.md").write_text("\n".join(md) + "\n", encoding="utf-8", newline="\n")
    print("\n".join(md))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=("generate", "validate", "report"))
    {"generate": generate, "validate": validate, "report": report}[p.parse_args().stage]()
