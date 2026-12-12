"""Reworded-question test and same-machine timing (dev2; docs/v5 research log).

Questions were generated from slide text, so word match may profit from copied words. Here Qwen3-VL-4B (text only,
greedy, local) rewords question and options; R7 and S2m then choose frames for the reworded text. Labels and the
gold option index do not change. All outputs go to runs/v5/reworded/; nothing of v4 is written.

  generate   GPU: questions.jsonl (an invalid rewording is retried once, then the original is kept and flagged)
  s2m        GPU: S2m pools on the reworded questions with the frozen pool code; per-question timings are saved
  r7         GPU: R7 on the original and the reworded questions, query embeddings computed fresh and timed
  report     CPU: reports/v5/reworded.md
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys
import time
import types
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402

from videoqa.v4 import baselines, io, metrics, signals, statedocs  # noqa: E402
from videoqa.v4.features_plus import content_words  # noqa: E402

OUT = Path("runs/v5/reworded")
PROMPT = """Reword this multiple-choice question and its four options so that they use different words but mean exactly the same.
Rules: keep numbers, units, names of people, products and places, acronyms, code and single-letter labels unchanged. Keep the order of the options. Do not add or remove information. Do not answer the question.
Return only JSON: {{"question": "...", "options": ["...", "...", "...", "..."]}}

Question: {q}
Options: {o}"""
RETRY = "\nUse synonyms wherever possible. Return valid JSON with exactly four options."


def rows():
    return [json.loads(x) for x in open(OUT / "questions.jsonl", encoding="utf-8")]


def numbers(text):
    return sorted(re.findall(r"\d+(?:\.\d+)?", text))


def valid(text, q):
    """The reworded (question, options), or None when the automatic check fails."""
    m = re.search(r"\{.*\}", text, re.S)
    try:
        d = json.loads(m.group(0))
        qq, oo = d["question"].strip(), [str(x).strip() for x in d["options"]]
    except (AttributeError, ValueError, KeyError, TypeError):
        return None
    if len(oo) != 4 or len({x.lower() for x in oo}) != 4 or not qq or not all(oo) or qq == q["question"]:
        return None
    if numbers(qq) != numbers(q["question"]) or any(numbers(a) != numbers(b) for a, b in zip(oo, q["options"])):
        return None
    return qq, oo


def generate(limit):
    import torch

    from videoqa.answerer import make_answerer
    from videoqa.config import load_config
    from videoqa.v4 import qa

    OUT.mkdir(parents=True, exist_ok=True)
    qa._no_allocator_warmup()
    a = make_answerer(load_config(qa.MODELS["qwen3vl4b"]))
    a.ensure_loaded()
    path = OUT / "questions.jsonl"
    done = {r["qa_id"] for r in rows()} if path.exists() else set()
    qs = io.questions("dev2")
    for n, q in enumerate(qs[:limit] if limit else qs, 1):
        if q["qa_id"] in done:
            continue
        got = None
        for extra in ("", RETRY):
            p = PROMPT.format(q=q["question"], o=json.dumps(q["options"], ensure_ascii=False)) + extra
            inp = a._processor.apply_chat_template([{"role": "user", "content": [{"type": "text", "text": p}]}],
                                                   tokenize=True, add_generation_prompt=True, return_dict=True,
                                                   return_tensors="pt").to(a._model.device)
            with torch.no_grad():
                g = a._model.generate(**inp, max_new_tokens=400, do_sample=False)
            got = valid(a._processor.batch_decode(g[:, inp["input_ids"].shape[1]:], skip_special_tokens=True)[0], q)
            if got:
                break
        r = {"qa_id": q["qa_id"], "reworded": bool(got), "question": got[0] if got else q["question"],
             "options": got[1] if got else q["options"]}
        with open(path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        if n % 50 == 0:
            print(n, flush=True)
    rr = rows()
    print("questions", len(rr), "reworded", sum(r["reworded"] for r in rr), flush=True)


def new_questions():
    by = {r["qa_id"]: r for r in rows()}
    return [dict(q, question=by[q["qa_id"]]["question"], options=by[q["qa_id"]]["options"])
            for q in io.questions("dev2") if q["qa_id"] in by]


def s2m(noopt=False):
    """noopt: the original questions with the answer options hidden from every stage of S2m (fair partner of
    "R7 without options"; Head A was trained with options, so this is outside its training condition)."""
    import v3_baseline_cycle as V

    name = "noopt" if noopt else "reworded"
    root, src = OUT / ("data_noopt" if noopt else "data"), Path("data/m3av2/dev2")
    qs = [dict(q, options=[]) for q in io.questions("dev2")] if noopt else new_questions()
    (root / "videos").mkdir(parents=True, exist_ok=True)
    for d in ("transcripts", "features"):
        shutil.copytree(src / d, root / d, dirs_exist_ok=True)
    for lec in {q["lecture"] for q in qs}:
        dst = root / "videos" / f"{lec}.mp4"
        if not dst.exists():
            os.link(io.video_path("dev2", lec), dst)
    by = {q["qa_id"]: q for q in qs}
    with open(root / "qa.jsonl", "w", encoding="utf-8") as fh:
        for line in open(src / "qa.jsonl", encoding="utf-8"):
            r = json.loads(line)
            if r["qa_id"] in by:
                q = by[r["qa_id"]]
                if noopt:
                    r.update(options=[], gold_option_index=None)
                else:
                    r.update(question=q["question"], options=q["options"], gold_answer=q["options"][q["answer_index"]])
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    V.DATASETS[name] = (str(root), "dev2", None)
    V.FEATURES[name] = str(root / "features")
    V.RUN = OUT / "pools_old"
    V.stage_pools(types.SimpleNamespace(dataset=name, pool="hybrid_ahead_m3av"))
    from videoqa.v2.candidates import load_pool

    pd = V.pool_dir(name, "hybrid_ahead_m3av")
    qo = io.text_embeddings([q["question"] if noopt else io.qo_text(q["question"], q["options"]) for q in qs],
                            "mobileclip", f"v5_{name}_qo")
    sel = {q["qa_id"]: [c.time_s for c in V.select(load_pool(pd, q["qa_id"]), "mmropt", 4, np.asarray(e, np.float32))]
           for q, e in zip(qs, qo, strict=True)}
    (OUT / ("s2m_noopt.json" if noopt else "s2m.json")).write_text(json.dumps(sel), encoding="utf-8")
    tim = {q["qa_id"]: json.loads((pd / q["qa_id"].replace(":", "_").replace("/", "_") / "pool.json").read_text(
        encoding="utf-8"))["timings"] for q in qs}
    (OUT / ("s2m_noopt_timings.json" if noopt else "s2m_timings.json")).write_text(json.dumps(tim), encoding="utf-8")
    print("s2m done", len(sel), flush=True)


def r7():
    import torch

    from videoqa.frames import decode_at
    from videoqa.v4 import textenc

    mp, clip = textenc.model("mpnet"), textenc.model("mobileclip")
    for _ in range(5):
        mp.embed(["warm up"])
        clip.embed(["warm up"] * 4)
    vsi = signals._vsi()
    frozen = json.loads(Path("runs/v4/baselines/r7/dev2_zsum_1-1-1.json").read_text())
    for name, qs in (("original", io.questions("dev2")), ("reworded", new_questions())):
        sel, tim, same, sel_q = {}, {}, 0, {}
        for q in qs:
            idx = signals.lecture_index("dev2", q["lecture"])
            t0 = time.perf_counter()
            ev = statedocs.queries(q["question"], q["options"])["qo_each"]
            o = statedocs.ocr_bm25(idx.docs, ev)
            ts = np.zeros(len(idx.times))
            if len(idx.lines):
                qm = mp.embed([q["question"] + " " + " ".join(q["options"])])[0]
                ts = vsi.text_score(idx.times.astype(np.float64), [(a, b) for a, b, _ in idx.lines],
                                    idx.line_mpnet @ qm)
            s = np.array([ts[d.grid_idx[0]:d.grid_idx[1]].max() for d in idx.docs])
            v = statedocs.visual_scores(idx.docs, idx.emb, clip.embed(ev))
            times = baselines.r7_fusion(idx.docs, {"ocr_qo_each": o, "speech": s, "visual_qo_each": v})
            t1 = time.perf_counter()
            decode_at(io.video_path("dev2", q["lecture"]), sorted(times))
            tim[q["qa_id"]] = {"score": t1 - t0, "decode": time.perf_counter() - t1}
            sel[q["qa_id"]] = times
            # options hidden: every score sees the question only
            ts = np.zeros(len(idx.times))
            if len(idx.lines):
                ts = vsi.text_score(idx.times.astype(np.float64), [(a, b) for a, b, _ in idx.lines],
                                    idx.line_mpnet @ mp.embed([q["question"]])[0])
            sel_q[q["qa_id"]] = baselines.r7_fusion(idx.docs, {
                "ocr_qo_each": statedocs.ocr_bm25(idx.docs, [q["question"]]),
                "speech": np.array([ts[d.grid_idx[0]:d.grid_idx[1]].max() for d in idx.docs]),
                "visual_qo_each": statedocs.visual_scores(idx.docs, idx.emb, clip.embed([q["question"]]))})
            same += name == "original" and times == frozen[q["qa_id"]]
        (OUT / f"r7_{name}.json").write_text(json.dumps(sel), encoding="utf-8")
        (OUT / f"r7noopt_{name}.json").write_text(json.dumps(sel_q), encoding="utf-8")
        (OUT / f"r7_{name}_timings.json").write_text(json.dumps(tim), encoding="utf-8")
        print(name, len(sel), f"equal to frozen R7: {same}" if name == "original" else "",
              "cuda", torch.cuda.is_available(), flush=True)


def timing(n=150):
    """Both systems alone on the GPU, same questions, whole path from question to four decoded frames."""
    import v3_baseline_cycle as V
    from v3_head_a_eval import Reranker
    from v3_head_a_light import BGE

    from videoqa.frames import decode_at
    from videoqa.v2.candidates import PoolConfig, build_pool
    from videoqa.v2.encoders import FrozenEncoders
    from videoqa.v2.head_a import HotMomentScorer
    from videoqa.v3.head_a import LearnedMoments
    from videoqa.v4 import textenc

    V.DATASETS["m3av2_dev2"] = ("data/m3av2/dev2", "dev2", None)
    main = {q["qa_id"]: q for q in io.questions("dev2") if q.get("type") != "T4"}
    items = [it for it in V.items("m3av2_dev2") if it.qa.qa_id in main][:n + 5]
    for lec in {main[it.qa.qa_id]["lecture"] for it in items}:
        Path(io.video_path("dev2", lec)).read_bytes()
    settings = dict(V.POOLS["hybrid_ahead_m3av"])
    settings.pop("path_a")
    cfg = PoolConfig(**settings, excerpt_words=300, features_dir="data/m3av2/dev2/features")
    enc = FrozenEncoders(device="cuda", cache_dir="cache/open_clip", use_ocr=False)
    head = LearnedMoments(HotMomentScorer(device="cuda", cache_dir="cache/hf/hub"), V.HEAD_A_M3AV_CKPTS, bge=Reranker(BGE))
    saved = json.loads(Path("runs/v4/selections/S2m/dev2.json").read_text())
    rs, same = [], 0
    for k, it in enumerate(items):
        q = main[it.qa.qa_id]
        t0 = time.perf_counter()
        pool = build_pool(it.qa, it.transcript, it.video_path, enc, head, cfg)
        t1 = time.perf_counter()
        e = np.asarray(enc.embed_texts([io.qo_text(q["question"], q["options"])])[0], np.float32)
        chosen = [c.time_s for c in V.select(pool, "mmropt", 4, e)]
        t2 = time.perf_counter()
        if k >= 5:
            rs.append({"choose": (t1 - t0) - pool.timings["decode"] + (t2 - t1), "decode": pool.timings["decode"]})
            same += [round(float(x), 3) for x in chosen] == saved[q["qa_id"]]
    mp, clip, vsi = textenc.model("mpnet"), textenc.model("mobileclip"), signals._vsi()
    rr, load_s, frozen, eq = [], [], json.loads(Path("runs/v4/baselines/r7/dev2_zsum_1-1-1.json").read_text()), 0
    for k, it in enumerate(items):
        q = main[it.qa.qa_id]
        signals.lecture_index.cache_clear()
        t0 = time.perf_counter()
        idx = signals.lecture_index("dev2", q["lecture"])
        tl = time.perf_counter()
        ev = statedocs.queries(q["question"], q["options"])["qo_each"]
        o = statedocs.ocr_bm25(idx.docs, ev)
        ts = np.zeros(len(idx.times))
        if len(idx.lines):
            qm = mp.embed([q["question"] + " " + " ".join(q["options"])])[0]
            ts = vsi.text_score(idx.times.astype(np.float64), [(a, b) for a, b, _ in idx.lines], idx.line_mpnet @ qm)
        s = np.array([ts[d.grid_idx[0]:d.grid_idx[1]].max() for d in idx.docs])
        times = baselines.r7_fusion(idx.docs, {"ocr_qo_each": o, "speech": s,
                                               "visual_qo_each": statedocs.visual_scores(idx.docs, idx.emb, clip.embed(ev))})
        t1 = time.perf_counter()
        decode_at(io.video_path("dev2", q["lecture"]), sorted(times))
        if k >= 5:
            rr.append({"choose": t1 - tl, "decode": time.perf_counter() - t1})
            load_s.append(tl - t0)
            eq += times == frozen[q["qa_id"]]
    (OUT / "timing.json").write_text(json.dumps({"S2m": rs, "R7": rr, "index_load": load_s}), encoding="utf-8")
    print(f"S2m frames equal to saved: {same} of {len(rs)}; R7 equal to frozen: {eq} of {len(rr)}", flush=True)


def load(p):
    return json.loads((OUT / p).read_text(encoding="utf-8"))


def fmt(d):
    return f"{d['diff']:+.1f} ({d['lo']:+.1f}, {d['hi']:+.1f})"


def report():
    rr = {r["qa_id"]: r for r in rows()}
    qs = [q for q in io.questions("dev2") if q.get("type") != "T4" and q["qa_id"] in rr]
    sel = {("R7", "original"): load("r7_original.json"), ("R7", "reworded"): load("r7_reworded.json"),
           ("S2m", "original"): json.loads(Path("runs/v4/selections/S2m/dev2.json").read_text()),
           ("S2m", "reworded"): load("s2m.json"), ("R7 without options", "original"): load("r7noopt_original.json"),
           ("R7 without options", "reworded"): load("r7noopt_reworded.json")}
    lec = {q["qa_id"]: q["lecture"] for q in qs}
    hit = {k: {q["qa_id"]: int(metrics.interval_hit(v[q["qa_id"]][:4], io.spans(q))) for q in qs}
           for k, v in sel.items()}
    kept = []
    for q in qs:
        a = content_words(q["question"] + " " + " ".join(q["options"]))
        b = content_words(rr[q["qa_id"]]["question"] + " " + " ".join(rr[q["qa_id"]]["options"]))
        kept.append(len(a & b) / max(1, len(a)))
    n_rew = sum(rr[q["qa_id"]]["reworded"] for q in qs)
    md = ["# Reworded questions (dev2, T1-T3)", "",
          f"{len(qs)} questions; {n_rew} reworded by Qwen3-VL-4B (text only, greedy), the rest kept as written because "
          f"the rewording failed the automatic check. Mean share of the original content words still present: "
          f"{100 * np.mean(kept):.1f}%. hit@4, labelled intervals; intervals 95%, uncorrected.", "",
          "| System | original | reworded | reworded - original |", "|---|---|---|---|"]
    for s in ("S2m", "R7", "R7 without options"):
        a, b = hit[(s, "original")], hit[(s, "reworded")]
        md.append(f"| {s} | {metrics.rate(a)} | {metrics.rate(b)} | {fmt(metrics.paired_difference(b, a, lec))} |")

    def gap(w, ids):
        return fmt(metrics.paired_difference({i: hit[("R7", w)][i] for i in ids}, {i: hit[("S2m", w)][i] for i in ids},
                                             {i: lec[i] for i in ids}))

    md += ["", "| R7 - S2m | all | T1 | T2 | T3 |", "|---|---|---|---|---|"]
    for w in ("original", "reworded"):
        cells = [gap(w, [q["qa_id"] for q in qs if t in (None, q["type"])]) for t in (None, "T1", "T2", "T3")]
        md.append(f"| {w} | " + " | ".join(cells) + " |")
    for w in ("original", "reworded"):
        d = metrics.paired_difference(hit[("R7 without options", w)], hit[("S2m", w)], lec)
        md.append(f"| {w}, R7 without options (S2m still sees them) | {fmt(d)} | | | |")
    if (OUT / "s2m_noopt.json").exists():
        sn = load("s2m_noopt.json")
        hn = {q["qa_id"]: int(metrics.interval_hit(sn[q["qa_id"]][:4], io.spans(q))) for q in qs}
        hr = hit[("R7 without options", "original")]
        md += ["", "## Options hidden from both systems (original questions)", "",
               "| | all | T1 | T2 | T3 |", "|---|---|---|---|---|"]
        for lab, h in (("S2m without options", hn), ("R7 without options", hr)):
            md.append(f"| {lab} | " + " | ".join(str(metrics.rate({q["qa_id"]: h[q["qa_id"]] for q in qs
                                                                   if t in (None, q["type"])})) for t in (None, "T1", "T2", "T3")) + " |")
        cells = []
        for t in (None, "T1", "T2", "T3"):
            ids = [q["qa_id"] for q in qs if t in (None, q["type"])]
            cells.append(fmt(metrics.paired_difference({i: hr[i] for i in ids}, {i: hn[i] for i in ids}, {i: lec[i] for i in ids})))
        md.append("| R7 - S2m | " + " | ".join(cells) + " |")
        md.append(f"| S2m: hidden - shown | {fmt(metrics.paired_difference(hn, hit[('S2m', 'original')], lec))} | | | |")
        md.append(f"| R7: hidden - shown | {fmt(metrics.paired_difference(hr, hit[('R7', 'original')], lec))} | | | |")
    changed = np.mean([rr[q["qa_id"]]["options"] != q["options"] for q in qs])
    md += ["", f"Limit: the rewording changed at least one option in {100 * changed:.1f}% of questions only; quoted slide "
           "labels stay."]
    sub = [q["qa_id"] for q in qs if rr[q["qa_id"]]["reworded"]]
    md += ["", f"Only the {len(sub)} questions that were reworded: R7 - S2m {gap('original', sub)} as written, "
           f"{gap('reworded', sub)} reworded.", "",
           "## Time per question, same machine (seconds; GPU encoders; dev2, original questions)", "",
           "| System | choose | decode | total mean | total median |", "|---|---|---|---|---|"]
    if (OUT / "timing.json").exists():
        t = load("timing.json")
        for name in ("S2m", "R7"):
            dec = np.array([x["decode"] for x in t[name]])
            tot = np.array([sum(x.values()) for x in t[name]])
            md.append(f"| {name} | {np.mean(tot - dec):.3f} | {dec.mean():.3f} | {tot.mean():.3f} | {np.median(tot):.3f} |")
        md += ["", f"{len(t['R7'])} questions T1-T3, every step of both systems from the question to the four decoded frames "
               f"(S2m: pool, query embedding, selection; R7: scoring, decoding). Both warmed up on 5 questions, videos read "
               f"into the file cache first, nothing else on the GPU. R7's index load per lecture (from disk): mean "
               f"{np.mean(t['index_load']):.3f} s. Not included, once per video: R7's frame text (2.1-3.7 s per video minute on "
               "the CPU, three lectures), and the picture features both systems use."]
    Path("reports/v5/reworded.md").write_text("\n".join(md) + "\n", encoding="utf-8", newline="\n")
    print("\n".join(md))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=("generate", "s2m", "s2mnoopt", "r7", "timing", "report"))
    p.add_argument("--limit", type=int, default=0)
    a = p.parse_args()
    {"generate": lambda: generate(a.limit), "s2m": s2m, "s2mnoopt": lambda: s2m(True), "r7": r7, "timing": timing, "report": report}[a.stage]()
