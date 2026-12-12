"""Work order W17: lecture questions, version 2 (docs/v4/prompts.md), with labels for the v4 cohorts.

Stages (in order; every API reply is cached in runs/v4/gen_cache.jsonl and charged to one ledger,
runs/v4/budget_gen.json, hard cap GEN_CAP calls for train2 + dev2 together):

    uv run python scripts/v4_questions.py generate --cohort dev2      # T1-T4 by hash, filters F1/F2, repeats v2
    uv run python scripts/v4_questions.py guess    --cohort dev2      # guessability record (3 text-only calls)
    uv run python scripts/v4_questions.py visible  --cohort dev2      # filter F4 (the frozen study's rule, tau 0.55)

Output: data/m3av2/questions_<cohort>_labelled.jsonl, data/m3av2/attrition_q_<cohort>.json,
reports/v4/questions_<cohort>.md. The generator sees M3AV's slide image and OCR (and, for T3, the slide's speech);
these annotations build the questions and labels only; no system reads them (FOUNDATION rule 5).
Cohort "fresh" is refused until the confirmation protocol exists.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from m3av_questions import MODEL, critical, eligible, f1, grounded, parse, segments, words  # noqa: E402

from videoqa.answerer_api import APIVLMAnswerer, _jpeg  # noqa: E402
from videoqa.v2.budget import CallBudget  # noqa: E402

RAW = Path("data/m3av_raw/dataset_v1.0_noaudio")
RUN, NEW = Path("runs/v4"), Path("data/m3av2")
PROMPTS = Path("docs/v4/prompts.md")
GEN_CAP = (12_000, 200 * 3600.0)
QUOTA = {"dev2": 6, "train2": 6, "fresh": 6}
TRIES = 2                       # at most TRIES x quota segments tried per lecture
TAU_VIS, MIN_VISIBLE_S = 0.55, 2.0
SAME_SLIDE_COS = 0.90           # repeat rule v2: slide images must be near-duplicates
CUE_STOP = set("the a an of to in on at for and or is are was were be by with as that this which what how why when where who from".split())


def _prompt(name: str) -> str:
    """The fenced prompt under heading `## <name>` in docs/v4/prompts.md (frozen by sha256 before the first call)."""
    txt = PROMPTS.read_text(encoding="utf-8")
    i = txt.index(f"## {name}")
    a = txt.index("```", i) + 3
    a = txt.index("\n", a) + 1
    return txt[a:txt.index("```", a)].rstrip("\n")


def type_of(lecture: str, start: float) -> str:
    v = int(hashlib.sha256(f"v4-type:{lecture}:{start}".encode()).hexdigest(), 16) % 10
    return "T1" if v <= 3 else "T2" if v <= 6 else "T3" if v <= 8 else "T4"


def content_words(text: str) -> set[str]:
    return {w for w in words(text) if w not in CUE_STOP and len(w) > 1}


class Gen:
    def __init__(self) -> None:
        RUN.mkdir(parents=True, exist_ok=True)
        self.api = APIVLMAnswerer(MODEL, max_tokens=4096)
        self.budget = CallBudget(RUN / "budget_gen.json", *GEN_CAP)
        self.cache_path = RUN / "gen_cache.jsonl"
        self.cache = {}
        if self.cache_path.exists():
            for line in self.cache_path.read_text(encoding="utf-8").splitlines():
                r = json.loads(line)
                self.cache[r["key"]] = r
        self.lock = threading.Lock()

    def call(self, key: str, content: list) -> str:
        if key in self.cache:
            return self.cache[key]["text"]
        with self.lock:
            if not self.budget.reserve(1):
                raise RuntimeError("generation ledger exhausted")
        t0 = time.perf_counter()
        text = ""
        for attempt in range(4):
            try:
                out = self.api._post({"model": MODEL, "messages": [{"role": "user", "content": content}],
                                      "temperature": 0, "max_tokens": self.api.max_tokens})
                text = (out["choices"][0]["message"].get("content") or "").strip()
                break
            except Exception as e:  # noqa: BLE001 - network or rate limit: wait and retry (charged once)
                if attempt == 3:
                    text = f"__error__ {str(e)[:200]}"
                time.sleep(10 * (attempt + 1))
        rec = {"key": key, "text": text, "seconds": time.perf_counter() - t0}
        with self.lock:
            self.budget.charge(rec["seconds"])
            if not text.startswith("__error__"):
                self.cache[key] = rec
                with open(self.cache_path, "a", encoding="utf-8") as fh:
                    fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        return text


def slide_embeddings(lecture: str, segs: list[dict]) -> np.ndarray:
    """MobileCLIP image embeddings of M3AV's saved slide images (cache/v4/slide_emb), for repeat rule v2 and T4."""
    path = Path("cache/v4/slide_emb") / f"{lecture}.npz"
    if path.exists():
        z = np.load(path)
        if len(z["emb"]) == len(segs):
            return z["emb"]
    from PIL import Image  # noqa: PLC0415

    from videoqa.v4 import textenc  # noqa: PLC0415

    enc = textenc.model("mobileclip").enc
    have = [(RAW / lecture / "ocr" / "seg_imgs" / s["name"]).exists() for s in segs]
    got = enc.embed_images([Image.open(RAW / lecture / "ocr" / "seg_imgs" / s["name"]).convert("RGB")
                            for s, h in zip(segs, have, strict=True) if h])
    emb = np.zeros((len(segs), 512), np.float32)       # a segment without a saved image never counts as a repeat
    emb[np.array(have, dtype=bool)] = got
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, emb=emb.astype(np.float32))
    return emb


def _img(lecture: str, seg: dict):
    from PIL import Image  # noqa: PLC0415

    return {"type": "image_url", "image_url": {"url": _jpeg(Image.open(RAW / lecture / "ocr" / "seg_imgs" / seg["name"]), 1280)}}


def _order(qa_id: str, q: dict) -> tuple[list[str], int]:
    perm = sorted(range(4), key=lambda k: hashlib.sha256(f"m3av-options:{qa_id}:{k}".encode()).hexdigest())
    return [q["options"][k].strip() for k in perm], perm.index(q["answer_index"])


def repeats(segs: list[dict], i: int, emb: np.ndarray, evidence: str | None, need: set[str]) -> list[int]:
    """Valid segments, repeat rule v2: the source, plus segments whose slide image is a near-duplicate of the
    source's (cosine >= SAME_SLIDE_COS) and, when an evidence span exists, whose OCR passes the old word test."""
    out = [i]
    for j, s in enumerate(segs):
        if j == i or float(emb[i] @ emb[j]) < SAME_SLIDE_COS:
            continue
        if evidence is None or (grounded(evidence, s["ocr_text"]) and need <= set(words(s["ocr_text"]))):
            out.append(j)
    return sorted(out)


def build_one(g: Gen, lecture: str, segs: list[dict], i: int, emb: np.ndarray, elig: list[int]) -> tuple[dict | None, str]:
    """One question from segment i, or (None, reason)."""
    seg = segs[i]
    kind = type_of(lecture, seg["start"])
    ocr = seg["ocr_text"][:3000]
    speech = (seg.get("speech_text") or "")[:2000]
    partner = None
    if kind == "T3" and len(words(speech)) < 30:
        kind = "T1"
    if kind == "T4":
        near = sorted((j for j in elig if j != i), key=lambda j: abs(segs[j]["start"] - seg["start"]))[:6]
        cands = [j for j in near if float(emb[i] @ emb[j]) < SAME_SLIDE_COS]
        if cands:
            a, b = sorted([i, min(cands, key=lambda j: hashlib.sha256(f"v4-pair:{lecture}:{min(i, j)}:{max(i, j)}".encode()).hexdigest())])
            partner = b if a == i else a
            first, second = a, b
        else:
            kind = "T1"
    key = f"v4:{kind}:{lecture}:{seg['start']}" + (f":{segs[partner]['start']}" if partner is not None else "")
    if kind == "T1":
        content = [_img(lecture, seg), {"type": "text", "text": _prompt("T1 text fact").replace("{ocr}", ocr)}]
    elif kind == "T2":
        content = [_img(lecture, seg), {"type": "text", "text": _prompt("T2 figure or table").replace("{ocr}", ocr)}]
    elif kind == "T3":
        content = [_img(lecture, seg), {"type": "text", "text": _prompt("T3 speech-linked").replace("{ocr}", ocr).replace("{speech}", speech)}]
    else:
        content = [_img(lecture, segs[first]), _img(lecture, segs[second]),
                   {"type": "text", "text": _prompt("T4 two slides").replace("{ocr_a}", segs[first]["ocr_text"][:3000])
                    .replace("{ocr_b}", segs[second]["ocr_text"][:3000])}]
    q = parse(g.call(key, content))
    if kind == "T2" and q and q.get("skip"):
        kind = "T1"
        key = f"v4:T1:{lecture}:{seg['start']}"
        q = parse(g.call(key, [_img(lecture, seg), {"type": "text", "text": _prompt("T1 text fact").replace("{ocr}", ocr)}]))
    if kind == "T4":
        if not q or not all(isinstance(q.get(k), str) for k in ("evidence_a", "evidence_b")):
            return None, "F1"
        q["evidence_text"] = q["evidence_a"]
    if not f1(q):
        return None, "F1"
    qa_id = f"m3av2:{lecture}:{seg['start']:g}" + (":pair" if kind == "T4" else "")
    options, ans = _order(qa_id, q)
    rec = {"qa_id": qa_id, "lecture": lecture, "type": kind, "question": q["question"].strip(), "options": options,
           "answer_index": ans, "generated_answer_index": q["answer_index"], "source_segment": [seg["start"], seg["end"]],
           "source_image": seg["name"]}
    if kind in ("T1", "T3"):
        if not grounded(q["evidence_text"], seg["ocr_text"]):
            return None, "F2"
        if kind == "T3":
            anchor = q.get("speech_anchor") or ""
            if not isinstance(anchor, str) or not grounded(anchor, speech):
                return None, "F2_anchor"
            key_words = content_words(q["options"][q["answer_index"]])
            if key_words and key_words <= set(words(speech)):
                return None, "F2_said_aloud"
            rec["speech_anchor"] = anchor.strip()
        need = critical(q, seg["ocr_text"])
        rec.update(evidence_text=q["evidence_text"].strip(), critical_tokens=sorted(need),
                   valid_segments=[[segs[j]["start"], segs[j]["end"]] for j in repeats(segs, i, emb, q["evidence_text"], need)])
    elif kind == "T2":
        if q.get("figure_kind") not in ("chart", "plot", "diagram", "table", "photo"):
            return None, "F2_kind"
        if len(content_words(q["question"]) & content_words(seg["ocr_text"])) > 3:
            return None, "F2_copied"
        rec.update(evidence_text=q["evidence_text"].strip(), figure_kind=q["figure_kind"], critical_tokens=[],
                   valid_segments=[[segs[j]["start"], segs[j]["end"]] for j in repeats(segs, i, emb, None, set())])
    else:
        if not (grounded(q["evidence_a"], segs[first]["ocr_text"]) and grounded(q["evidence_b"], segs[second]["ocr_text"])):
            return None, "F2"
        rec.update(evidence_text=q["evidence_a"].strip(), evidence_b=q["evidence_b"].strip(), critical_tokens=[],
                   source_segment=[segs[first]["start"], segs[first]["end"]], source_image=segs[first]["name"],
                   partner_segment=[segs[second]["start"], segs[second]["end"]],
                   valid_segments=[[segs[j]["start"], segs[j]["end"]] for j in repeats(segs, first, emb, None, set())],
                   valid_segments_b=[[segs[j]["start"], segs[j]["end"]] for j in repeats(segs, second, emb, None, set())])
    return rec, "kept"


def stage_generate(a) -> None:
    sha = hashlib.sha256(PROMPTS.read_bytes()).hexdigest()
    settings_path = Path("docs/v4/settings.json")
    settings = json.loads(settings_path.read_text(encoding="utf-8"))
    if settings["prompts_sha256"]["value"] is None:
        import datetime  # noqa: PLC0415

        settings["prompts_sha256"] = {"value": sha, "chosen_by": "W17 (before the first generation call)",
                                      "date": datetime.date.today().isoformat()}
        settings_path.write_text(json.dumps(settings, indent=2) + "\n", encoding="utf-8")
    elif settings["prompts_sha256"]["value"] != sha:
        raise SystemExit("docs/v4/prompts.md changed after the first generation call; prompts are frozen")
    lectures = json.loads((NEW / "cohorts.json").read_text(encoding="utf-8"))[a.cohort][: a.limit or None]
    att_v = json.loads((NEW / "attrition_videos.json").read_text(encoding="utf-8"))
    lectures = [x for x in lectures if att_v.get(x, {}).get("ok")]
    g = Gen()
    quota = QUOTA[a.cohort]

    def lecture(lec: str):
        segs = segments(lec)
        elig = [i for i in eligible(segs, lec) if (RAW / lec / "ocr" / "seg_imgs" / segs[i]["name"]).exists()]
        if not elig:
            return [], {"lecture": lec, "eligible": 0, "tried": 0, "kept": 0}
        emb = slide_embeddings(lec, segs)
        out, stats = [], {"lecture": lec, "eligible": len(elig), "tried": 0, "kept": 0}
        for i in elig:
            if len(out) >= quota or stats["tried"] >= TRIES * quota:
                break
            stats["tried"] += 1
            rec, why = build_one(g, lec, segs, i, emb, elig)
            stats[why] = stats.get(why, 0) + 1
            if rec:
                out.append(rec)
        stats["kept"] = len(out)
        return out, stats

    # slide embeddings first, in this thread (GPU model is not shared across threads)
    for lec in lectures:
        slide_embeddings(lec, segments(lec))
    with ThreadPoolExecutor(a.workers) as ex:
        res = list(ex.map(lecture, lectures))
    qs = [q for r, _ in res for q in r]
    NEW.mkdir(parents=True, exist_ok=True)
    (NEW / f"questions_{a.cohort}_generated.jsonl").write_text("".join(json.dumps(q, ensure_ascii=False) + "\n" for q in qs), encoding="utf-8")
    (NEW / f"attrition_q_{a.cohort}.json").write_text(json.dumps([s for _, s in res], indent=1), encoding="utf-8")
    tot: dict = {}
    for _, s in res:
        for k, v in s.items():
            if k != "lecture":
                tot[k] = tot.get(k, 0) + v
    print(a.cohort, len(lectures), "lectures", tot, "types", {t: sum(q["type"] == t for q in qs) for t in ("T1", "T2", "T3", "T4")},
          "ledger calls", g.budget.calls)


def stage_guess(a) -> None:
    qs = [json.loads(x) for x in (NEW / f"questions_{a.cohort}_generated.jsonl").read_text(encoding="utf-8").splitlines()]
    g = Gen()
    tmpl = _prompt("Guessability record (all types; never a filter)")

    def one(q):
        hits = 0
        for r in range(3):
            opts = q["options"][r:] + q["options"][:r]
            key_pos = (q["answer_index"] - r) % 4
            text = tmpl.replace("{question}", q["question"])
            for k, L in enumerate("abcd"):
                text = text.replace("{" + L + "}", opts[k])
            reply = g.call(f"v4:guess:{q['qa_id']}:{r}", [{"type": "text", "text": text}])
            m = re.search(r"\b([ABCD])\b", reply.upper())
            hits += int(bool(m) and "ABCD".index(m.group(1)) == key_pos)
        return hits

    with ThreadPoolExecutor(a.workers) as ex:
        gh = list(ex.map(one, qs))
    for q, h in zip(qs, gh, strict=True):
        q["guess_hits"] = h
    (NEW / f"questions_{a.cohort}_generated.jsonl").write_text("".join(json.dumps(q, ensure_ascii=False) + "\n" for q in qs), encoding="utf-8")
    print(a.cohort, "guess_hits distribution", {k: gh.count(k) for k in range(4)}, "ledger calls", g.budget.calls)


def stage_visible(a) -> None:
    """Filter F4 exactly as the finished study (scripts/m3av_visibility.py: segment_curve, runs; tau 0.55; a
    neighbour that is itself a valid segment is not compared; keep if at least 2 s visible). Curves cached in
    runs/v4/curves_edge. T4 needs at least 2 s for each of its two slides."""
    from m3av_visibility import runs, segment_curve  # noqa: PLC0415

    qs = [json.loads(x) for x in (NEW / f"questions_{a.cohort}_generated.jsonl").read_text(encoding="utf-8").splitlines()]
    curves_dir = RUN / "curves_edge"
    curves_dir.mkdir(parents=True, exist_ok=True)
    by_lec: dict = {}
    for q in qs:
        by_lec.setdefault(q["lecture"], set()).update(tuple(v) for v in q["valid_segments"] + q.get("valid_segments_b", []))

    def curves_for(item):
        lec, spans = item
        path = curves_dir / f"{lec}.json"
        have = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        segs = segments(lec)
        index = {s["start"]: k for k, s in enumerate(segs)}
        for st, _ in sorted(spans):
            if str(st) not in have:
                have[str(st)] = segment_curve(lec, segs, index[st])
        path.write_text(json.dumps(have), encoding="utf-8")
        return lec

    with ThreadPoolExecutor(a.workers) as ex:
        for n, lec in enumerate(ex.map(curves_for, sorted(by_lec.items()))):
            if (n + 1) % 20 == 0:
                print(f"curves {n + 1}/{len(by_lec)}", flush=True)

    def spans_of(lec, valid, curves):
        segs = segments(lec)
        index = {s["start"]: k for k, s in enumerate(segs)}
        vset = {st for st, _ in valid}
        out = []
        for st, en in valid:
            k = index[st]
            prev_ok = k > 0 and segs[k - 1]["start"] not in vset
            next_ok = k + 1 < len(segs) and segs[k + 1]["start"] not in vset
            out += runs([(t, own >= TAU_VIS and not (prev_ok and prev is not None and prev > own)
                          and not (next_ok and nxt is not None and nxt > own))
                         for t, own, prev, nxt in curves[str(st)]], en)
        return out

    kept, dropped = [], {}
    for q in qs:
        curves = json.loads((curves_dir / f"{q['lecture']}.json").read_text(encoding="utf-8"))
        sp = spans_of(q["lecture"], q["valid_segments"], curves)
        q["visible_spans"], q["visible_s"] = sp, round(sum(e - s for s, e in sp), 2)
        ok = q["visible_s"] >= MIN_VISIBLE_S
        if q["type"] == "T4":
            spb = spans_of(q["lecture"], q["valid_segments_b"], curves)
            q["visible_spans_b"], q["visible_s_b"] = spb, round(sum(e - s for s, e in spb), 2)
            ok = ok and q["visible_s_b"] >= MIN_VISIBLE_S
        if ok:
            kept.append(q)
        else:
            dropped[q["type"]] = dropped.get(q["type"], 0) + 1
    (NEW / f"questions_{a.cohort}_labelled.jsonl").write_text("".join(json.dumps(q, ensure_ascii=False) + "\n" for q in kept), encoding="utf-8")
    types = {t: sum(q["type"] == t for q in kept) for t in ("T1", "T2", "T3", "T4")}
    gh = [q.get("guess_hits") for q in kept if q.get("guess_hits") is not None]
    md = [f"# Questions version 2, cohort {a.cohort} (W17)", "",
          f"Generated: {len(qs)}; kept after the visibility filter F4 (tau {TAU_VIS}, at least {MIN_VISIBLE_S} s): {len(kept)} "
          f"on {len({q['lecture'] for q in kept})} lectures; dropped by F4 per type: {dropped}.", "",
          "| Type | kept |", "|---|---|"] + [f"| {t} | {n} |" for t, n in types.items()]
    if gh:
        md += ["", f"Guessability (text-only model, 3 option orders): not guessable (at most 1 of 3 right) "
               f"{100 * sum(x <= 1 for x in gh) / len(gh):.1f}% of kept questions; all 3 right {100 * sum(x == 3 for x in gh) / len(gh):.1f}%."]
    att = json.loads((NEW / f"attrition_q_{a.cohort}.json").read_text(encoding="utf-8"))
    tot: dict = {}
    for s in att:
        for k, v in s.items():
            if k != "lecture":
                tot[k] = tot.get(k, 0) + v
    md += ["", f"Generation attrition (summed over lectures): {tot}."]
    Path("reports/v4").mkdir(parents=True, exist_ok=True)
    Path(f"reports/v4/questions_{a.cohort}.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("stage", choices=("generate", "guess", "visible"))
    p.add_argument("--cohort", required=True, choices=("dev2", "train2", "fresh"))
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--limit", type=int, default=0)
    a = p.parse_args()
    if a.cohort == "fresh":
        from v4_foundation import guard_fresh  # noqa: PLC0415

        guard_fresh("fresh")
    {"generate": stage_generate, "guess": stage_guess, "visible": stage_visible}[a.stage](a)


if __name__ == "__main__":
    main()
