"""T5 pilot 3 (docs/v5/T5_pilot3.md): spoken-answer questions written by hand. train2 only.

Stages:
  segments  list the 38 segments (speech, OCR, slide image path) to runs/v5/t5c/segments.jsonl
  check     apply the pilot-2 code filters to runs/v5/t5c/written.jsonl -> questions.jsonl
  validate  Qwen3-VL-4B, two option orders (GPU; run alone)
  report    reports/v5/t5_pilot3.md
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import v5_t5 as P1  # noqa: E402
import v5_t5b as P2  # noqa: E402
from m3av_questions import segments, words  # noqa: E402

OUT = ROOT / "runs/v5/t5c"
RAW = ROOT / "data/m3av_raw/dataset_v1.0_noaudio"
N_LECT = 38
SALT = "v5-t5c"


def used_lectures():
    used = {c[0] for c in P1.candidates()[:P1.MAX_TRIED]}
    for path in (P1.OUT / "questions.jsonl", P2.OUT / "questions.jsonl"):
        used |= {json.loads(x)["lecture"] for x in open(path, encoding="utf-8")}
    return used


def lectures():
    used = used_lectures()
    lecs = json.loads((ROOT / "data/m3av2/cohorts.json").read_text(encoding="utf-8"))["train2"]
    out = []
    for lec in sorted(lecs, key=lambda x: hashlib.sha256(f"{SALT}:{x}".encode()).hexdigest()):
        if lec in used:
            continue
        try:
            segs = segments(lec)
        except FileNotFoundError:
            continue
        ok = [i for i, s in enumerate(segs) if i > 0 and 15 <= s["end"] - s["start"] <= 90
              and 40 <= len(words(s.get("speech_text", ""))) <= 250 and not P2.BAD_SLIDE.search(s.get("ocr_text", ""))
              and P2.adds(s)]
        if ok:
            out.append((lec, segs[min(ok, key=lambda i: hashlib.sha256(f"{SALT}:{lec}:{segs[i]['start']}".encode()).hexdigest())]))
        if len(out) == N_LECT:
            break
    return out


def stage_segments():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for lec, seg in lectures():
        rows.append({"qa_id": f"t5c:{lec}:{seg['start']}", "lecture": lec, "start": seg["start"], "end": seg["end"],
                     "image": str((RAW / lec / "ocr" / "seg_imgs" / seg["name"]).relative_to(ROOT)).replace("\\", "/"),
                     "ocr": seg.get("ocr_text", ""), "speech": seg.get("speech_text", "")})
    (OUT / "segments.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    print(len(rows), "segments; lectures excluded as used:", len(used_lectures()))


def stage_check():
    segs = {json.loads(x)["qa_id"]: json.loads(x) for x in open(OUT / "segments.jsonl", encoding="utf-8")}
    written = {json.loads(x)["qa_id"]: json.loads(x) for x in open(OUT / "written.jsonl", encoding="utf-8")}
    assert set(written) == set(segs), "one written entry (question or skip) per segment"
    rows = []
    for qa_id, s in segs.items():
        q = written[qa_id]
        seg = {"ocr_text": s["ocr"], "speech_text": s["speech"]}
        why = P2.check(q, seg)
        rec = {"qa_id": qa_id, "lecture": s["lecture"], "start": s["start"], "end": s["end"], "filter": why, "kept": not why}
        if not why:
            opts, key = P1.V._order(qa_id, {"options": q["options"], "answer_index": q["answer_index"]})
            rec.update(question=q["question"], options=opts, answer_index=key, evidence_speech=q["evidence_speech"], fact=q.get("fact"),
                       speech=s["speech"], ocr=s["ocr"])
        rows.append(rec)
        print(qa_id, why or "kept")
    (OUT / "questions.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    print(Counter(r["filter"] or "passed" for r in rows))


def stage_validate():
    P2.OUT = OUT
    P2.validate()


def stage_report():
    rows = [json.loads(x) for x in open(OUT / "questions.jsonl", encoding="utf-8")]
    val = [json.loads(x) for x in open(OUT / "validated.jsonl", encoding="utf-8")]
    good = [v for v in val if v["valid"]]
    rate = lambda n: 100 * sum(v["validation"][f"{n}_hash"] for v in val) / max(1, len(val))  # noqa: E731
    both = lambda n: 100 * sum(v["validation"][f"{n}_hash"] and v["validation"][f"{n}_reverse"] for v in val) / max(1, len(val))  # noqa: E731
    f = Counter(r["filter"] or "passed filters" for r in rows)
    go = len(good) >= 10 and rate("question_only") <= 45 and rate("speech_only") >= 80
    md = ["# T5 pilot 3: questions written by hand (rules: docs/v5/T5_pilot3.md)", "",
          f"Segments: {len(rows)}. Written file sha256: {hashlib.sha256((OUT / 'written.jsonl').read_bytes()).hexdigest()}.", "",
          "| outcome | count |", "|---|---|"]
    md += [f"| {k} | {v} |" for k, v in f.most_common()]
    md += ["", f"Validation with Qwen3-VL-4B on {len(val)} questions. Right in the hash order: speech only {rate('speech_only'):.0f}%, "
           f"slide only {rate('slide_only'):.0f}%, question only {rate('question_only'):.0f}%. Right in both orders: speech only "
           f"{both('speech_only'):.0f}%, slide only {both('slide_only'):.0f}%, question only {both('question_only'):.0f}%.", "",
           f"Kept (all checks, both orders): **{len(good)} of {len(rows)}**. Pilot 1 kept 7, pilot 2 kept 6.", "",
           f"**Go rule (numbers part): {'met' if go else 'not met'}.** The 10-question reading check follows.", "",
           "## Kept questions (hash order)", ""]
    for v in sorted(good, key=lambda v: hashlib.sha256(v["qa_id"].encode()).hexdigest()):
        md.append(f"- `{v['qa_id']}` **{v['question']}** {v['options']} key {'ABCD'[v['answer_index']]}; speech: \"{v['evidence_speech']}\"")
    (ROOT / "reports/v5/t5_pilot3.md").write_text("\n".join(md) + "\n", encoding="utf-8", newline="\n")
    print("\n".join(md))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=("segments", "check", "validate", "report"))
    {"segments": stage_segments, "check": stage_check, "validate": stage_validate, "report": stage_report}[p.parse_args().stage]()
