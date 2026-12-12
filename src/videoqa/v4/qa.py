"""W20: answer accuracy on a development cohort, on top of the finished study's answer stage (scripts/m3av_qa.py).

Conditions (each shows K = 4 frames chosen by a system, in time order, and no transcript):
    S2m, R5          the finished study's systems (runs/v4/selections/<system>/<cohort>.json)
    R7               simple fusion over states (runs/v4/baselines/r7/<cohort>_<kept setting>.json)
    S7-lite, S8      the upgrade (S8 only when W19 kept it)
    q_only           question and options only
    t_only           no frames; 600 transcript words ranked by BM25 over the whole transcript (`bm25full`)

Same rules as the finished study:
- Frames are decoded at the chosen times from the lecture video; the answerer caps the longer side at 640 px.
- One record per (condition, question) in runs/v4/qa/<cohort>/<model tag>/records.jsonl with the frame times and
  pixel digests, the request key, the raw reply and the parsed option.
- An identical request (same answerer, prompt, frame digests and labels) is answered once; later conditions reuse
  the reply and record `reused_from`.
- Explicit abstention: scored wrong. No letter: the most likely letter, flagged `forced` (the existing parser).
- GPU out of memory: a `failed` record, scored wrong, never retried. Any other error stops the run; a restart
  resumes from the records.
- A ledger caps new answer calls (12 per question) and answer seconds; reaching it stops cleanly (INCOMPLETE).
- The allocator is capped at 92% of the card and peak memory is logged per session.
"""

from __future__ import annotations

import datetime
import hashlib
import json
import time
import types
from pathlib import Path

K = 4
MODELS = {   # tag -> config. The second model was chosen by the load test logged in research_log step 8.
    "qwen3vl4b": "configs/gpu_16gb_4b.yaml",
    "qwen3vl2b": "configs/gpu_12gb.yaml",
}
CONTROLS = ("q_only", "t_only")
T_WORDS = 600


def root(cohort: str, tag: str) -> Path:
    return Path(f"runs/v4/qa/{cohort}/{tag}")


def conditions(cohort: str) -> dict[str, dict]:
    """{condition: {qa_id: [times]}} for every system whose selection exists; controls map to empty lists."""
    from . import grids  # noqa: PLC0415

    settings = json.loads(Path("docs/v4/settings.json").read_text(encoding="utf-8"))
    out: dict[str, dict] = {}
    kept_s8 = bool(settings.get("s8", {}).get("kept"))
    for s in ("S2m", "R5", "S7-lite") + (("S8",) if kept_s8 else ()):    # S8 only if W19 kept it
        p = Path("runs/v4/selections") / s / f"{cohort}.json"
        if p.exists():
            out[s] = json.loads(p.read_text(encoding="utf-8"))
    p = Path("runs/v4/baselines/r7") / f"{cohort}_{grids.name_of(settings['r7']['setting'])}.json"
    if p.exists():
        out["R7"] = json.loads(p.read_text(encoding="utf-8"))
    return out


def load_records(path: Path) -> list[dict]:
    rows = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()] if path.exists() else []
    seen, keys = set(), {}
    for r in rows:
        if (r["condition"], r["qa_id"]) in seen:
            raise SystemExit(f"repeated record: {r['condition']} {r['qa_id']}")
        seen.add((r["condition"], r["qa_id"]))
        a = (r["option"], r["raw"], r["failed"])
        if keys.setdefault(r["request_key"], a) != a:
            raise SystemExit(f"two different replies to one request: {r['request_key']}")
    return rows


def _segments(cohort: str, lecture: str) -> list:
    from videoqa.schemas import TranscriptSegment  # noqa: PLC0415

    from . import io  # noqa: PLC0415

    return [TranscriptSegment(id=f"{lecture}:{i}", start_s=max(0.0, a), end_s=max(a, b, 0.0), text=t)
            for i, (a, b, t) in enumerate(io.transcript(cohort, lecture))]


def request_key(q: dict, frames: list, ex: list, identity: dict) -> str:
    from videoqa.answerer import AnswerRequest, build_prompt_text  # noqa: PLC0415

    prompt = build_prompt_text(AnswerRequest(q["question"], q["options"], ex, []))
    payload = {"identity": identity, "prompt": prompt,
               "frames": [[f.digest, f"Frame at {f.requested_s:.2f}s:"] for f in sorted(frames, key=lambda f: f.requested_s)]}
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def _no_allocator_warmup() -> None:
    """transformers reserves the whole model on the GPU in one block before loading (a loading-speed step). On
    Windows that block also counts against system commit, and together with the shard read buffers it exceeded the
    machine's commit limit (os error 1455, 2026-11-22). Skipping it changes neither the weights nor the replies."""
    import transformers.modeling_utils as mu  # noqa: PLC0415

    mu.caching_allocator_warmup = lambda *args, **kwargs: None


def run(cohort: str, tag: str, limit: int = 0, mem_fraction: float = 0.92) -> dict:
    """One writer per records file: a lock with the writer's process id (two runs once appended to the same file,
    2026-11-22; the two duplicated rows had identical replies and were removed)."""
    import os  # noqa: PLC0415

    import psutil  # noqa: PLC0415

    lock = root(cohort, tag) / "run.lock"
    lock.parent.mkdir(parents=True, exist_ok=True)
    if lock.exists():
        pid = int(lock.read_text() or 0)
        if pid and psutil.pid_exists(pid):
            raise SystemExit(f"another answer run (pid {pid}) is writing {lock.parent}")
        lock.unlink()
    lock.write_text(str(os.getpid()))
    try:
        return _run(cohort, tag, limit, mem_fraction)
    finally:
        lock.unlink(missing_ok=True)


def _run(cohort: str, tag: str, limit: int = 0, mem_fraction: float = 0.92) -> dict:
    import sys  # noqa: PLC0415

    import torch  # noqa: PLC0415

    from videoqa.answerer import AnswerRequest, make_answerer  # noqa: PLC0415
    from videoqa.config import load_config  # noqa: PLC0415
    from videoqa.frames import decode_at  # noqa: PLC0415
    from videoqa.v2.teacher import answerer_identity  # noqa: PLC0415

    from . import io  # noqa: PLC0415

    sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts"))
    from v3_baseline_cycle import transcript_for  # noqa: PLC0415

    cfg = load_config(MODELS[tag])
    identity = answerer_identity(cfg)
    qs = [q for q in io.questions(cohort) if (Path("cache/v4/ocr") / f"{q['lecture']}.json").exists()]
    qs = qs[:limit] if limit else qs
    conds = conditions(cohort)
    names = list(conds) + list(CONTROLS)
    out = root(cohort, tag)
    out.mkdir(parents=True, exist_ok=True)
    rec_path = out / "records.jsonl"
    rows = load_records(rec_path)
    done = {(r["condition"], r["qa_id"]) for r in rows}
    by_key = {}
    for r in rows:
        by_key.setdefault(r["request_key"], r)
    led_path = out / "ledger.json"
    led = json.loads(led_path.read_text()) if led_path.exists() else {"calls": 0, "seconds": 0.0}
    max_calls, max_seconds = 12 * len(qs), 48 * 3600.0
    if torch.cuda.is_available():
        torch.cuda.set_per_process_memory_fraction(mem_fraction)
        torch.cuda.reset_peak_memory_stats()
    session = {"start": datetime.datetime.now().isoformat(timespec="seconds"), "cohort": cohort, "model": tag,
               "identity": identity, "questions": len(qs), "conditions": names, "calls": 0, "reused": 0, "failed": 0}
    model, stop = None, False
    todo = [q for q in qs if any((c, q["qa_id"]) not in done for c in names)]
    for n, q in enumerate(todo, 1):
        qid, segs = q["qa_id"], None
        video = io.video_path(cohort, q["lecture"])
        for cond in names:
            if (cond, qid) in done:
                continue
            times = sorted(float(t) for t in conds[cond][qid][:K]) if cond in conds else []
            t0 = time.perf_counter()
            frames = decode_at(video, times, video_id=q["lecture"]).frames if times else []
            t_dec = time.perf_counter() - t0
            ex = []
            if cond == "t_only":
                segs = segs if segs is not None else _segments(cohort, q["lecture"])
                ex = transcript_for("bm25full", T_WORDS, types.SimpleNamespace(question=q["question"], options=q["options"]),
                                    segs, [])
            key = request_key(q, frames, ex, identity)
            rec = {"condition": cond, "qa_id": qid, "lecture": q["lecture"], "type": q.get("type", "T1"),
                   "frame_times": [round(t, 3) for t in times], "decoded_times": [round(f.decoded_pts_s, 3) for f in frames],
                   "frame_digests": [f.digest for f in frames], "text_line_ids": [s.id for s in ex],
                   "text_words": sum(len(s.text.split()) for s in ex), "request_key": key,
                   "decode_seconds": round(t_dec, 3)}
            if key in by_key:
                old = by_key[key]
                rec.update({f: old[f] for f in ("raw", "option", "abstained", "forced", "failed", "visual_tokens",
                                                "generated_tokens", "answer_seconds")})
                rec["reused_from"] = old.get("reused_from") or old["condition"]
                session["reused"] += 1
            else:
                if led["calls"] >= max_calls or led["seconds"] >= max_seconds:
                    stop = True
                    break
                if model is None:
                    t0 = time.perf_counter()
                    _no_allocator_warmup()
                    model = make_answerer(cfg)
                    model.ensure_loaded()
                    session["model_load_seconds"] = round(time.perf_counter() - t0, 1)
                t0 = time.perf_counter()
                try:
                    ans, use = model.answer(AnswerRequest(q["question"], q["options"], ex, frames))
                    failed = None
                except RuntimeError as e:
                    if "out of memory" not in str(e):
                        raise
                    torch.cuda.empty_cache()
                    ans, use, failed = None, None, "gpu out of memory"
                spent = time.perf_counter() - t0
                led = {"max_calls": max_calls, "max_seconds": max_seconds, "calls": led["calls"] + 1,
                       "seconds": led["seconds"] + spent}
                led_path.write_text(json.dumps(led, indent=1))
                session["calls"] += 1
                session["failed"] += failed is not None
                rec.update({"raw": ans.text if ans else None, "option": ans.option_index if ans else -1,
                            "abstained": bool(ans and ans.abstained), "forced": bool(ans and ans.forced_choice),
                            "failed": failed, "visual_tokens": use.visual_tokens if use else None,
                            "generated_tokens": use.generated_tokens if use else None,
                            "answer_seconds": round(spent, 3), "reused_from": None})
                by_key[key] = rec
            rec["correct"] = rec["option"] == q["answer_index"]
            with open(rec_path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec) + "\n")
            done.add((cond, qid))
        if stop:
            break
        if n % 10 == 0 or n == len(todo):
            print(f"{n}/{len(todo)} questions; calls {session['calls']}, reused {session['reused']}", flush=True)
    session.update({"end": datetime.datetime.now().isoformat(timespec="seconds"), "status": "budget stop" if stop else "done",
                    "ledger": led})
    if torch.cuda.is_available():
        session.update({"torch_peak_allocated_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2),
                        "torch_peak_reserved_gb": round(torch.cuda.max_memory_reserved() / 2**30, 2),
                        "gpu": torch.cuda.get_device_name(0)})
    with open(out / "sessions.jsonl", "a", encoding="utf-8") as fh:
        fh.write(json.dumps(session) + "\n")
    if stop:
        raise SystemExit("ledger limit reached; the run is INCOMPLETE")
    return session


def report(cohort: str, tags: list[str], finalist: str) -> str:
    """Accuracy per condition and question type; paired finalist - S2m per model (rule: lower bound above -1.0)."""
    from . import io, metrics  # noqa: PLC0415

    qs = {q["qa_id"]: q for q in io.questions(cohort)}
    lec = {k: q["lecture"] for k, q in qs.items()}
    md = [f"# Answer accuracy on {cohort} (W20; development data)", "",
          "Each condition shows four frames chosen by a system (no transcript); q_only shows nothing but the question "
          "and options; t_only shows 600 transcript words ranked by BM25. Accuracy in percent; main columns on types "
          "T1-T3. Paired differences: lectures resampled, 10,000 draws, uncorrected.", ""]
    verdicts = {}
    for tag in tags:
        rows = load_records(root(cohort, tag) / "records.jsonl")
        acc: dict[str, dict] = {}
        for r in rows:
            acc.setdefault(r["condition"], {})[r["qa_id"]] = int(r["correct"])
        main = [k for k in qs if qs[k].get("type", "T1") != "T4" and all(k in v for v in acc.values())]
        ng = [k for k in main if qs[k].get("guess_hits") is not None and qs[k]["guess_hits"] <= 1]
        md += [f"## {tag}", "", "| Condition | T1-T3 | T1 | T2 | T3 | not guessable | T4 |", "|---|---|---|---|---|---|---|"]
        for c, v in acc.items():
            cells = [metrics.rate({k: v[k] for k in main})]
            cells += [metrics.rate({k: v[k] for k in main if qs[k].get("type", "T1") == t}) for t in ("T1", "T2", "T3")]
            cells.append(metrics.rate({k: v[k] for k in ng}))
            t4 = {k: v[k] for k in v if qs.get(k, {}).get("type") == "T4"}
            cells.append(metrics.rate(t4) if t4 else "-")
            md.append(f"| {c} | " + " | ".join(str(x) for x in cells) + " |")
        md += ["", "| Contrast | T1-T3 | not guessable |", "|---|---|---|"]
        pairs = [(finalist, "S2m"), (finalist, "R7"), ("R7", "S2m"), ("S7-lite", "R7"), ("S7-lite", "S2m"),
                 (finalist, "q_only"), (finalist, "t_only")]
        for x, y in dict.fromkeys(p for p in pairs if p[0] != p[1]):
            if x in acc and y in acc:
                cells = []
                for ids in (main, ng):
                    d = metrics.paired_difference({k: acc[x][k] for k in ids}, {k: acc[y][k] for k in ids}, lec)
                    cells.append(f"{d['diff']:+.1f} ({d['lo']:+.1f}, {d['hi']:+.1f})")
                    if ids is main and y == "S2m" and x == finalist:
                        verdicts[tag] = {"diff": d, "pass": d["lo"] > -1.0}
                md.append(f"| {x} - {y} | " + " | ".join(cells) + " |")
        md.append("")
    md += ["## Rule (W20)", "", f"{finalist} - S2m accuracy must have a lower interval bound above -1.0 point.", "",
           "```", json.dumps(verdicts, indent=1), "```"]
    return "\n".join(md) + "\n"
