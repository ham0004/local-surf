"""E2 (docs/v5/research_log.md step 11): a stricter rewording of the dev2 questions by a non-Qwen model.

Phi-4-mini-instruct (local, text only) rewrites stem and options. Locked text stays verbatim. A rewording is accepted only
if the locked tokens are unchanged, four different options remain and at least 40% of the unlocked content words of the
question with options are gone. Questions without an accepted rewording are left out. Output: runs/v5/reworded2/.

  generate   GPU: questions.jsonl (every question: accepted or not, tries, share of unlocked words gone)
  select     GPU: R7 and S2m on the accepted questions (scripts/v5_reworded.py, unchanged code, other folder)
  report     CPU: reports/v5/reworded2.md
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402

import v5_reworded as R1  # noqa: E402
from videoqa.v4 import io, labels, metrics  # noqa: E402
from videoqa.v4.features_plus import content_words  # noqa: E402

OUT = Path("runs/v5/reworded2")
MODEL, MIN_GONE, TRIES = "microsoft/Phi-4-mini-instruct", 0.40, 3
PROMPT = """Rewrite this multiple-choice question so that it uses as many different words as possible but has exactly the same meaning and the same correct answer.
- Rewrite the question with synonyms and a different sentence structure.
- Rewrite each option the same way, except options listed as LOCKED, which you must copy exactly.
- Copy every LOCKED word or phrase exactly. Keep the order of the options. Do not answer the question.
Return only JSON: {{"question": "...", "options": ["...", "...", "...", "..."]}}

Question: {q}
Options: {o}
LOCKED words and phrases: {w}
LOCKED options (copy exactly): {l}"""


def locked_spans(text):
    """Numbers and formulas, single letters, acronyms, capitalised names (not the first word), quoted text."""
    out = re.findall(r"\"[^\"]+\"|“[^”]+”|(?<!\w)'[^']+'(?!\w)", text)
    words = text.split()
    for k, w in enumerate(words):
        bare = w.strip(".,;:?!()[]\"'“”")
        if bare and (any(c.isdigit() for c in bare) or re.search(r"[=<>^_/+%&#@]", bare) or (len(bare) == 1 and bare not in "aI" and not (bare == "A" and k == 0 and len(words) > 1))
                     or (len(bare) > 1 and any(c.isupper() for c in bare[1:])) or (k > 0 and bare[0].isupper())):
            out.append(bare)
    return list(dict.fromkeys(out))


def locked_option(o):
    return len(o.split()) <= 3


def check(text, q):
    """(question, options, share of unlocked content words gone) or (None, None, reason)."""
    m = re.search(r"\{.*\}", text, re.S)
    try:
        d = json.loads(m.group(0))
        qq, oo = d["question"].strip(), [str(x).strip() for x in d["options"]]
    except (AttributeError, ValueError, KeyError, TypeError):
        return None, None, "no JSON"
    if len(oo) != 4 or len({x.lower() for x in oo}) != 4 or not qq or not all(oo):
        return None, None, "options"
    for a, b in zip([q["question"], *q["options"]], [qq, *oo]):
        if any(s not in b for s in locked_spans(a)):
            return None, None, "locked text changed"
        if R1.numbers(a) != R1.numbers(b):
            return None, None, "numbers changed"
    if any(locked_option(a) and a != b for a, b in zip(q["options"], oo)):
        return None, None, "locked option changed"
    lock = content_words(" ".join(locked_spans(q["question"]) + [s for o in q["options"] for s in locked_spans(o)]
                                  + [o for o in q["options"] if locked_option(o)]))
    old = content_words(" ".join([q["question"], *q["options"]])) - lock
    if not old:
        return None, None, "nothing unlocked"
    gone = len(old - content_words(" ".join([qq, *oo]))) / len(old)
    return (qq, oo, gone) if gone >= MIN_GONE else (None, None, f"only {gone:.2f} gone")


def rows():
    return [json.loads(x) for x in open(OUT / "questions.jsonl", encoding="utf-8")]


def generate(limit):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from videoqa.v4 import qa

    OUT.mkdir(parents=True, exist_ok=True)
    qa._no_allocator_warmup()
    kw = dict(cache_dir="cache/hf/hub", local_files_only=True, revision="cfbefacb99257ffa30c83adab238a50856ac3083")
    tok = AutoTokenizer.from_pretrained(MODEL, **kw)
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16, device_map="cuda", **kw).eval()
    path = OUT / "questions.jsonl"
    done = {r["qa_id"] for r in rows()} if path.exists() else set()
    qs = [q for q in io.questions("dev2") if q.get("type") != "T4"]
    for n, q in enumerate(qs[:limit] if limit else qs, 1):
        if q["qa_id"] in done:
            continue
        spans = list(dict.fromkeys(s for t in [q["question"], *q["options"]] for s in locked_spans(t)))
        p = PROMPT.format(q=q["question"], o=json.dumps(q["options"], ensure_ascii=False), w=json.dumps(spans, ensure_ascii=False),
                          l=json.dumps([o for o in q["options"] if locked_option(o)], ensure_ascii=False))
        ids = tok.apply_chat_template([{"role": "user", "content": p}], add_generation_prompt=True, return_tensors="pt",
                                      return_dict=True).to("cuda")
        got, why = (None, None, None), []
        for k in range(TRIES):
            torch.manual_seed(k)
            with torch.no_grad():
                g = model.generate(**ids, max_new_tokens=400, **({"do_sample": False} if k == 0 else
                                                                {"do_sample": True, "temperature": 0.8, "top_p": 0.95}))
            got = check(tok.decode(g[0, ids["input_ids"].shape[1]:], skip_special_tokens=True), q)
            if got[0]:
                break
            why.append(got[2])
        r = {"qa_id": q["qa_id"], "reworded": bool(got[0]), "question": got[0] or q["question"], "options": got[1] or q["options"],
             "gone": got[2] if got[0] else None, "rejected": why}
        with open(path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        if n % 50 == 0:
            print(n, flush=True)
    rr = rows()
    print("questions", len(rr), "accepted", sum(r["reworded"] for r in rr), flush=True)


def select():
    R1.OUT = OUT
    R1.s2m()
    R1.r7()


def report():
    rr = {r["qa_id"]: r for r in rows()}
    qs = [q for q in io.questions("dev2") if q["qa_id"] in rr and rr[q["qa_id"]]["reworded"]]
    lec = {q["qa_id"]: q["lecture"] for q in qs}

    def load(p):
        return json.loads(Path(p).read_text(encoding="utf-8"))

    sel = {("R7", "as written"): load("runs/v4/baselines/r7/dev2_zsum_1-1-1.json"), ("R7", "reworded"): load(OUT / "r7_reworded.json"),
           ("S2m", "as written"): load("runs/v4/selections/S2m/dev2.json"), ("S2m", "reworded"): load(OUT / "s2m.json")}
    hit = {k: {q["qa_id"]: int(metrics.interval_hit(v[q["qa_id"]][:4], io.spans(q))) for q in qs} for k, v in sel.items()}

    def fmt(a, b, ids):
        d = metrics.paired_difference({i: a[i] for i in ids}, {i: b[i] for i in ids}, {i: lec[i] for i in ids})
        return f"{d['diff']:+.1f} ({d['lo']:+.1f}, {d['hi']:+.1f})"

    from videoqa.v4.signals import lecture_index
    from videoqa.v4.states import load_states
    ov = {"as written": [], "reworded": []}
    for q in qs:
        ids = labels.source_states(q, load_states(f"cache/v4/states/{q['lecture']}.json"))
        w = {x for d in lecture_index("dev2", q["lecture"]).docs if d.state_id in ids for x in d.ocr_words}
        for k, (a, b) in {"as written": (q["question"], q["options"]),
                          "reworded": (rr[q["qa_id"]]["question"], rr[q["qa_id"]]["options"])}.items():
            c = content_words(" ".join([a, *b]))
            ov[k].append(len(c & w) / max(1, len(c)))
    all_ids = [q["qa_id"] for q in qs]
    types = {t: [q["qa_id"] for q in qs if q["type"] == t] for t in ("T1", "T2", "T3")}
    opt = np.mean([rr[q["qa_id"]]["options"] != q["options"] for q in qs])
    md = ["# Stricter rewording (dev2, T1-T3)", "",
          f"{len(qs)} of {len(rr)} questions have an accepted rewording by {MODEL} (rules: docs/v5/research_log.md step 11); the others "
          f"are left out. On the accepted ones {100 * np.mean([rr[i]['gone'] for i in all_ids]):.1f}% of the unlocked content words are "
          f"gone on average, at least one option changed in {100 * opt:.1f}%, and the mean overlap with the source slide's text goes from "
          f"{np.mean(ov['as written']):.3f} to {np.mean(ov['reworded']):.3f}. Robustness check, not a leakage test. hit@4; intervals 95%.", "",
          "| System | as written | reworded | reworded - as written |", "|---|---|---|---|"]
    for s in ("S2m", "R7"):
        a, b = hit[(s, "as written")], hit[(s, "reworded")]
        md.append(f"| {s} | {metrics.rate(a)} | {metrics.rate(b)} | {fmt(b, a, all_ids)} |")
    md += ["", "| R7 - S2m | all | " + " | ".join(f"{t} ({len(v)})" for t, v in types.items()) + " |", "|---|---|---|---|---|"]
    for w in ("as written", "reworded"):
        md.append(f"| {w} | " + " | ".join(fmt(hit[("R7", w)], hit[("S2m", w)], ids) for ids in (all_ids, *types.values())) + " |")
    Path("reports/v5/reworded2.md").write_text("\n".join(md) + "\n", encoding="utf-8", newline="\n")
    print("\n".join(md))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=("generate", "select", "report"))
    p.add_argument("--limit", type=int, default=0)
    a = p.parse_args()
    {"generate": lambda: generate(a.limit), "select": select, "report": report}[a.stage]()
