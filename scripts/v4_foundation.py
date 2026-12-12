"""Phase 0 of docs/v4/FOUNDATION.md as one command with stages. SKELETON: every stage raises NotImplementedError.

Run the stages in this order. CPU stages call force_cpu() and are safe while the GPU is busy. GPU stages refuse to
start without `--gpu-ok yes` (one GPU job at a time).

    uv run python scripts/v4_foundation.py cohorts                       # F1  CPU
    uv run python scripts/v4_foundation.py videos    --cohort dev2        # F2  network, no GPU
    uv run python scripts/v4_foundation.py features  --cohort dev2 --gpu-ok yes   # F3 input, GPU
    uv run python scripts/v4_foundation.py states    --cohort train --tune      # F3  CPU: choose tau_b on train
    uv run python scripts/v4_foundation.py states    --cohort dev2        # F3  CPU
    uv run python scripts/v4_foundation.py ocr       --cohort train --tune      # F4  CPU: choose the OCR scale
    uv run python scripts/v4_foundation.py ocr       --cohort dev2        # F4  CPU
    uv run python scripts/v4_foundation.py questions --cohort dev2        # F5  hosted API, ledger with a hard cap
    uv run python scripts/v4_foundation.py labels    --cohort dev2        # F6  CPU
    uv run python scripts/v4_foundation.py baselines --cohort dev2 --rule r6   # F7  CPU (r6, r7, r8); r9 GPU
    uv run python scripts/v4_foundation.py report    --cohort dev2        # F8  CPU: tables + gate G0
    uv run python scripts/v4_foundation.py packets   --cohort dev2 --n 100     # F9  CPU: human review packets

Cohort names: train, dev, test (old study; read-only), train2, dev2, fresh (new). `fresh` is refused by every stage
until docs/v4/confirmation_protocol.md and both freeze files exist (FOUNDATION section 6).
"""

from __future__ import annotations

import argparse

OLD = {"train": "data/m3av/questions_train.jsonl", "dev": "data/m3av/questions_dev_visible.jsonl",
       "test": "data/m3av/questions_test_visible.jsonl"}      # frozen; never written
NEW = "data/m3av2"                                             # cohorts.json, questions_<cohort>.jsonl, attrition
SETTINGS = "docs/v4/settings.json"                             # frozen thresholds (tau_b, ocr_scale, ...), with dates



def cohort_lectures(cohort: str, limit: int | None = None) -> list[str]:
    """Lecture ids of a cohort. Old cohorts from the frozen question files (train: also --limit N by
    sha256("v4-tune:" + id)); new cohorts from data/m3av2/cohorts.json. "fresh" is refused by main()."""
    import hashlib  # noqa: PLC0415
    import json  # noqa: PLC0415
    from pathlib import Path  # noqa: PLC0415

    if cohort in OLD:
        ids = sorted({json.loads(x)["lecture"] for x in Path(OLD[cohort]).read_text(encoding="utf-8").splitlines() if x.strip()})
        if limit:
            ids = sorted(ids, key=lambda x: hashlib.sha256(("v4-tune:" + x).encode()).hexdigest())[:limit]
        return ids
    ids = json.loads((Path(NEW) / "cohorts.json").read_text(encoding="utf-8"))[cohort]
    return ids[:limit] if limit else ids



SETTINGS_FILE_NOTE = "docs/v4/settings.json holds every chosen value"


def gold_boundaries(segs: list[dict], t0: float) -> list[float]:
    """Annotated slide boundaries of a TRAIN lecture (W06 tuning only): segment starts after the first, segment
    ends followed by a gap of more than 2 s, and the first start if it is more than 4 s after the first grid time."""
    out = []
    for k, sg in enumerate(segs):
        if k == 0:
            if sg["start"] > t0 + 4.0:
                out.append(float(sg["start"]))
        else:
            out.append(float(sg["start"]))
        if k + 1 < len(segs) and segs[k + 1]["start"] - sg["end"] > 2.0:
            out.append(float(sg["end"]))
    return sorted(set(round(x, 3) for x in out))


def link_states(a, settings: dict) -> None:
    """--link (W08): identities and build chains from the OCR cache; rewrites cache/v4/states/<lecture>.json."""
    import json  # noqa: PLC0415
    from pathlib import Path  # noqa: PLC0415

    import numpy as np  # noqa: PLC0415

    from videoqa.v4 import io, ocr_cache, states  # noqa: PLC0415

    n = 0
    for lec in cohort_lectures(a.cohort, a.limit):
        sp, op = Path("cache/v4/states") / f"{lec}.json", Path("cache/v4/ocr") / f"{lec}.json"
        if not (sp.exists() and op.exists()):
            continue
        st = states.load_states(str(sp))
        ocr = ocr_cache.load(str(op))
        words = [ocr_cache.state_words(ocr.get(s.id, [])) for s in st]
        times, emb = io.features(a.cohort, lec)
        mean = np.stack([emb[(times >= s.start) & (times < s.end)].mean(0) if np.any((times >= s.start) & (times < s.end))
                         else emb[int(np.argmin(np.abs(times - s.rep_time)))] for s in st])
        states.mark_builds(st, words, settings["build_containment"]["value"])
        states.link_identities(st, mean, words, settings["tau_id"]["value"], settings["jaccard_id"]["value"])
        for s in st:                                  # a build continues its slide: same identity as its predecessor
            if s.build_prev is not None:
                s.identity = st[s.build_prev].identity
        tau = json.loads(sp.read_text(encoding="utf-8")).get("tau_b")
        states.save_states(st, str(sp), lec, tau)
        n += 1
    print(f"{a.cohort}: linked {n} lectures")


def guard_fresh(cohort: str) -> None:
    """Refuse cohort "fresh" unless docs/v4/confirmation_protocol.md, docs/v4/freeze.json and either
    docs/v5/freeze.json or docs/v5/CLOSED.md exist. Exit with a clear message otherwise."""
    from pathlib import Path  # noqa: PLC0415

    need = [Path("docs/v4/confirmation_protocol.md"), Path("docs/v4/freeze.json")]
    v5 = Path("docs/v5/freeze.json").exists() or Path("docs/v5/CLOSED.md").exists()
    missing = [str(p) for p in need if not p.exists()] + ([] if v5 else ["docs/v5/freeze.json or docs/v5/CLOSED.md"])
    if missing:
        raise SystemExit("cohort 'fresh' is sealed until the joint confirmation run; missing: " + ", ".join(missing))


def stage_cohorts(a) -> None:
    """F1. videoqa.v4.cohorts: unused_train_lectures -> split -> (optional) move_shared_speakers -> check_disjoint.
    Write data/m3av2/cohorts.json (lists + sha256 + date) and print counts per source. Refuse to overwrite an
    existing cohorts.json."""
    import collections  # noqa: PLC0415
    import datetime  # noqa: PLC0415
    import json  # noqa: PLC0415
    from pathlib import Path  # noqa: PLC0415

    from videoqa.v4 import cohorts  # noqa: PLC0415

    out = Path(NEW) / "cohorts.json"
    if out.exists():
        raise SystemExit(f"{out} exists; it is never rewritten")
    set_split = json.loads(Path("data/m3av_raw/set_split.json").read_text(encoding="utf-8"))
    old = {s: {r["lecture"] for r in json.loads(Path(f"data/m3av/attrition_{s}.json").read_text(encoding="utf-8"))}
           for s in ("train", "dev", "test")}
    unused = cohorts.unused_train_lectures(set_split, old)
    c = cohorts.split(unused)
    c = cohorts.move_shared_speakers(c, None, old["train"])      # no speaker ids in M3AV (checked 2026-11-21)
    cohorts.check_disjoint(c, old)
    doc = dict(cohorts.to_json(c), date=datetime.date.today().isoformat(), salt=cohorts.SALT, ratio=cohorts.RATIO,
               unused=len(unused), speaker_rule="not applied: M3AV ships no speaker ids; 0 duplicate paper DOIs and "
               "0 duplicate video URLs across all lectures; speaker separation of fresh lectures is unverified")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(doc, indent=1), encoding="utf-8")
    for name in ("fresh", "dev2", "train2"):
        print(name, len(getattr(c, name)), dict(sorted(collections.Counter(x.split("-")[0] for x in getattr(c, name)).items())))
    print("sha256", c.sha256)


def stage_videos(a) -> None:
    """F2. Download the 360p stream of each cohort lecture exactly as the old study did (see
    scripts/m3av_video_check.py and research log step on M3AV videos); verify duration against the transcript;
    write data/m3av2/attrition_videos.json. No GPU.

    Cohorts: train2, dev2, and "train" with --limit N (the N old train lectures with the smallest
    sha256("v4-tune:" + id); used only to tune segmentation and OCR, W06/W07). Never fresh (sealed).
    Files: data/m3av_videos/<youtube id>.f605.mp4, the name scripts/m3av_video_check.py:video_of expects; the
    format actually received is recorded in the attrition file. Resumable."""
    import datetime  # noqa: PLC0415
    import json  # noqa: PLC0415
    import sys  # noqa: PLC0415
    import time  # noqa: PLC0415
    from pathlib import Path  # noqa: PLC0415

    import yt_dlp  # noqa: PLC0415

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from m3av_video_check import video_of  # noqa: PLC0415

    import concurrent.futures as cf  # noqa: PLC0415
    import threading  # noqa: PLC0415

    lectures = cohort_lectures(a.cohort, a.limit)
    att_path = Path(NEW) / "attrition_videos.json"
    att = json.loads(att_path.read_text(encoding="utf-8")) if att_path.exists() else {}
    lock = threading.Lock()

    def one(lec: str) -> str:
        dest = video_of(lec)
        if dest.exists() and dest.stat().st_size > 0:
            with lock:
                att.setdefault(lec, {"ok": True, "cached": True})
            return lec
        url = next((Path("data/m3av_raw/dataset_v1.0_noaudio") / lec / "raw").glob("*.ytbUrl")).read_text(encoding="utf-8").strip()
        opts = {"format": "605/bv*[height<=360][ext=mp4]/bv*[height<=480][ext=mp4]", "outtmpl": str(dest),
                "quiet": True, "no_warnings": True, "noprogress": True, "retries": 3,
                "concurrent_fragment_downloads": 4}
        t0 = time.perf_counter()
        try:
            with yt_dlp.YoutubeDL(opts) as ydl:
                info = ydl.extract_info(url, download=True)
            rec = {"ok": dest.exists(), "format_id": info.get("format_id"), "height": info.get("height"),
                   "duration_s": info.get("duration"), "bytes": dest.stat().st_size if dest.exists() else 0,
                   "seconds": round(time.perf_counter() - t0, 1), "date": datetime.date.today().isoformat()}
        except Exception as e:  # noqa: BLE001 - every failure reason is recorded; a missing video is dropped
            rec = {"ok": False, "error": str(e)[:300], "date": datetime.date.today().isoformat()}
        with lock:
            att[lec] = rec
            att_path.write_text(json.dumps(att, indent=1, sort_keys=True), encoding="utf-8")
        return lec

    with cf.ThreadPoolExecutor(max(1, a.workers)) as ex:
        for n, lec in enumerate(ex.map(one, lectures)):
            print(f"{n + 1}/{len(lectures)} {lec} ok={att.get(lec, {}).get('ok')}", flush=True)
    with lock:
        att_path.write_text(json.dumps(att, indent=1, sort_keys=True), encoding="utf-8")
    ok = sum(att.get(x, {}).get("ok", False) for x in lectures)
    print(f"{a.cohort}: {ok} of {len(lectures)} videos present")


def stage_features(a) -> None:
    """F3 input. GPU. Dense MobileCLIP-S2 features on a 2 s grid for each lecture of the cohort, by calling the
    existing scripts/v3_features.py logic; output data/m3av2/features/<lecture>.npz. Requires --gpu-ok yes
    (or --cpu: same encoder on the CPU, slow). Old dev/test lectures already have features and are skipped.
    Lectures without a video (see data/m3av2/attrition_videos.json) are skipped and listed."""
    import os  # noqa: PLC0415
    import sys  # noqa: PLC0415
    import time  # noqa: PLC0415
    from pathlib import Path  # noqa: PLC0415

    import numpy as np  # noqa: PLC0415

    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from v3_features import video_features  # noqa: PLC0415

    from videoqa.v2.encoders import FrozenEncoders  # noqa: PLC0415
    from videoqa.v4 import io  # noqa: PLC0415

    if a.cohort in ("dev", "test"):
        raise SystemExit("old dev/test lectures already have features (data/m3av_<split>/features)")
    enc = FrozenEncoders(device="cpu" if a.cpu else "cuda", cache_dir="cache/open_clip", use_ocr=False)
    out = Path(NEW) / "features"
    out.mkdir(parents=True, exist_ok=True)
    lectures, missing = cohort_lectures(a.cohort, a.limit), []
    for n, lec in enumerate(lectures):
        dest = out / f"{lec}.npz"
        if dest.exists():
            continue
        v = Path(io.video_path(a.cohort, lec))
        if not v.exists():
            missing.append(lec)
            continue
        t0 = time.perf_counter()
        times, emb, dur = video_features(enc, v, 2.0)
        np.savez_compressed(dest, times=times, emb=emb, duration=np.float32(dur), step=np.float32(2.0))
        print(f"{n + 1}/{len(lectures)} {lec}: {len(times)} frames, {time.perf_counter() - t0:.0f} s", flush=True)
    print(f"{a.cohort}: features for {len(lectures) - len(missing)} lectures; no video: {len(missing)} {missing[:10]}")


def stage_states(a) -> None:
    """F3. With --tune (cohort train only): grid over tau_b in 0.02..0.30, boundary_f1 against M3AV's annotated
    segment starts, write reports/v4/states_validation.md and store the best tau_b in SETTINGS. Without --tune:
    segment every lecture of the cohort with the stored tau_b; write cache/v4/states/<lecture>.json.
    After OCR exists, rerun with --link to fill identities and build chains."""
    import datetime  # noqa: PLC0415
    import json  # noqa: PLC0415
    from pathlib import Path  # noqa: PLC0415

    import numpy as np  # noqa: PLC0415

    from videoqa.v4 import io, states  # noqa: PLC0415

    settings_path = Path(SETTINGS)
    settings = json.loads(settings_path.read_text(encoding="utf-8"))
    cache = Path("cache/v4/states")
    if a.link:
        return link_states(a, settings)
    if a.tune:
        if a.cohort != "train":
            raise SystemExit("tau_b is tuned on train lectures only (FOUNDATION rule 5)")
        lectures = [x for x in cohort_lectures("train", a.limit or 60) if (Path(NEW) / "features" / f"{x}.npz").exists()]
        data = []
        for lec in lectures:
            times, emb = io.features("train", lec)
            segs = json.loads((Path("data/m3av_raw/dataset_v1.0_noaudio") / lec / "ocr" / "seg_speech_ocr.json").read_text(encoding="utf-8"))
            gold = gold_boundaries(segs, float(times[0]))
            data.append((lec, times, emb, gold))
        grid = [round(x, 3) for x in np.arange(0.02, 0.301, 0.01)]
        rows = []
        for tau in grid:
            tp = npred = ngold = 0
            for lec, times, emb, gold in data:
                st = states.segment(times, emb, tau)
                r = states.boundary_f1([x.start for x in st[1:]], gold, 2.0)
                tp, npred, ngold = tp + r["tp"], npred + r["n_pred"], ngold + r["n_gold"]
            p, r_ = tp / max(npred, 1), tp / max(ngold, 1)
            rows.append((tau, p, r_, 2 * p * r_ / (p + r_) if p + r_ else 0.0, npred, ngold))
        best = max(rows, key=lambda x: x[3])
        md = [f"# Slide-state boundaries against M3AV's annotated segments (train lectures, W06)", "",
              f"{len(data)} train lectures (the {a.limit or 60} with the smallest sha256(\"v4-tune:\" + id) that have a video). "
              "Gold boundaries: annotated segment starts after the first, plus segment ends followed by a gap of more than "
              "2 s, plus the first start if it is more than 4 s into the video. Matching: one-to-one within 2 s. Micro "
              "precision, recall and F1 over all lectures.", "",
              "| tau_b | precision | recall | F1 | predicted | gold |", "|---|---|---|---|---|---|"]
        md += [f"| {t:.2f} | {p:.3f} | {r:.3f} | {f1:.3f} | {npd} | {ng} |" for t, p, r, f1, npd, ng in rows]
        md += ["", f"Chosen tau_b = {best[0]:.2f} (F1 {best[3]:.3f}, precision {best[1]:.3f}, recall {best[2]:.3f})."]
        Path("reports/v4").mkdir(parents=True, exist_ok=True)
        Path("reports/v4/states_validation.md").write_text("\n".join(md) + "\n", encoding="utf-8")
        settings["tau_b"] = {"value": best[0], "chosen_by": "W06", "on": f"{len(data)} train lectures",
                             "f1": round(best[3], 3), "precision": round(best[1], 3), "recall": round(best[2], 3),
                             "date": datetime.date.today().isoformat()}
        settings_path.write_text(json.dumps(settings, indent=2) + "\n", encoding="utf-8")
        print("tau_b", best)
        return
    tau = settings["tau_b"]["value"]
    if tau is None:
        raise SystemExit("choose tau_b first: states --cohort train --tune")
    lectures = cohort_lectures(a.cohort, a.limit)
    done = 0
    for lec in lectures:
        try:
            times, emb = io.features(a.cohort, lec)
        except FileNotFoundError:
            continue
        st = states.segment(times, emb, tau)
        states.save_states(st, str(cache / f"{lec}.json"), lec, tau)
        done += 1
    print(f"{a.cohort}: states for {done} of {len(lectures)} lectures (tau_b {tau})")


def stage_ocr(a) -> None:
    """F4. With --tune (cohort train only): on 30 hash-chosen train lectures, try OCR_SCALES and compare
    state_words with M3AV's slide OCR words (word_recall); write reports/v4/ocr_validation.md; store the scale.
    Without --tune: lecture_ocr for every lecture; write cache/v4/ocr/<lecture>.json. Resumable.
    --workers N runs N processes (each with its own onnxruntime session). Env V4_OCR_GPU=1 runs the same
    models on the GPU (2026-11-22; ocr_cache._gpu_runtime), about 5x faster per frame."""
    import datetime  # noqa: PLC0415
    import json  # noqa: PLC0415
    from pathlib import Path  # noqa: PLC0415

    from videoqa.v4 import io, ocr_cache, states  # noqa: PLC0415
    from videoqa.retrieval import tokenize  # noqa: PLC0415

    settings_path = Path(SETTINGS)
    settings = json.loads(settings_path.read_text(encoding="utf-8"))
    if a.tune:
        if a.cohort != "train":
            raise SystemExit("the OCR scale is chosen on train lectures only (FOUNDATION rule 5)")
        lectures = [x for x in cohort_lectures("train", 60) if (Path("cache/v4/states") / f"{x}.json").exists()][: a.limit or 20]
        import concurrent.futures as cf  # noqa: PLC0415

        rows = []
        for scale in (1.0,):          # see the note in settings.json (W07)
            with cf.ProcessPoolExecutor(max(1, a.workers)) as ex:
                parts = list(ex.map(_ocr_tune_one, [(lec, scale) for lec in lectures]))
            hit, tot = sum(p[0] for p in parts), sum(p[1] for p in parts)
            rows.append((scale, hit / max(tot, 1), tot))
            print("scale", scale, "recall", round(hit / max(tot, 1), 3), flush=True)
        best = max(rows, key=lambda r: r[1])
        md = ["# OCR quality against M3AV's slide OCR (train lectures, W07)", "",
              "Scale fixed at 1.0: RapidOCR's detector rescales every 360p frame so that its shorter side is 736 px, "
              "so an upscale changes only the crops the recogniser reads; the planned three-scale comparison did not "
              "fit the machine's memory and time (research log step 6).", "",
              f"{len(lectures)} train lectures. For each annotated segment, the state shown 1 s before the segment ends "
              "(when M3AV saved its slide image) is read at the given upscale with RapidOCR (CPU); recall = share of the "
              "segment's distinct OCR words (M3AV, PaddleOCR on the original slide image) that we also read, micro over "
              "segments.", "", "| scale | word recall | reference words |", "|---|---|---|"]
        md += [f"| {sc} | {r:.3f} | {t} |" for sc, r, t in rows]
        md += ["", f"Chosen scale = {best[0]} (recall {best[1]:.3f})."]
        Path("reports/v4/ocr_validation.md").write_text("\n".join(md) + "\n", encoding="utf-8")
        settings["ocr_scale"] = {"value": best[0], "chosen_by": "W07", "on": f"{len(lectures)} train lectures",
                                 "recall": round(best[1], 3), "date": datetime.date.today().isoformat()}
        settings_path.write_text(json.dumps(settings, indent=2) + "\n", encoding="utf-8")
        return
    scale = settings["ocr_scale"]["value"]
    if scale is None:
        raise SystemExit("choose the OCR scale first: ocr --cohort train --tune")
    todo = [x for x in cohort_lectures(a.cohort, a.limit)
            if (Path("cache/v4/states") / f"{x}.json").exists() and not (Path("cache/v4/ocr") / f"{x}.json").exists()]
    if a.workers > 1:
        import concurrent.futures as cf  # noqa: PLC0415

        with cf.ProcessPoolExecutor(a.workers) as ex:
            for n, lec in enumerate(ex.map(_ocr_one, [(a.cohort, x, scale) for x in todo])):
                print(f"{n + 1}/{len(todo)} {lec}", flush=True)
    else:
        for n, x in enumerate(todo):
            _ocr_one((a.cohort, x, scale))
            print(f"{n + 1}/{len(todo)} {x}", flush=True)
    print(f"{a.cohort}: OCR done for {len(todo)} lectures")


def _ocr_tune_one(job) -> tuple[int, int]:
    """W07 tuning for one train lecture at one scale: (reference words read, reference words)."""
    import json  # noqa: PLC0415
    import os  # noqa: PLC0415
    from pathlib import Path  # noqa: PLC0415

    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    from videoqa.retrieval import tokenize  # noqa: PLC0415
    from videoqa.v4 import io, ocr_cache, states  # noqa: PLC0415

    lec, scale = job
    st = states.load_states(f"cache/v4/states/{lec}.json")
    segs = json.loads((Path("data/m3av_raw/dataset_v1.0_noaudio") / lec / "ocr" / "seg_speech_ocr.json").read_text(encoding="utf-8"))
    want = sorted({states.state_of_time(st, float(sg["end"]) - 1.0) for sg in segs})
    sub = [st[i] for i in want]
    for x in sub:
        x.mid_time = x.rep_time
    ocr = ocr_cache.lecture_ocr(io.video_path("train", lec), sub, scale)
    hit = tot = 0
    for sg in segs:
        ref = set(tokenize(sg.get("ocr_text") or ""))
        ours = ocr_cache.state_words(ocr[st[states.state_of_time(st, float(sg["end"]) - 1.0)].id])
        hit += len(ours & ref)
        tot += len(ref)
    return hit, tot


def _ocr_one(job) -> str:
    """One lecture's OCR (module-level so worker processes can run it)."""
    import os  # noqa: PLC0415

    if os.environ.get("V4_OCR_GPU") != "1":     # GPU OCR: see ocr_cache._gpu_runtime
        os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    os.environ.setdefault("OMP_NUM_THREADS", "2")
    from videoqa.v4 import io, ocr_cache, states  # noqa: PLC0415

    cohort, lec, scale = job
    st = states.load_states(f"cache/v4/states/{lec}.json")
    ocr = ocr_cache.lecture_ocr(io.video_path(cohort, lec), st, scale)
    ocr_cache.save(f"cache/v4/ocr/{lec}.json", lec, scale, ocr)
    return lec


def stage_questions(a) -> None:
    """F5. Question generation, version 2, on top of scripts/m3av_questions.py:
    - type by hash of (lecture, segment): T1 text fact, T2 figure or table, T3 speech-linked, T4 two slides;
      the prompts are in docs/v4/prompts.md (to be written and frozen BEFORE the first call);
    - same grounding filters and hash option order as v3; repeat rule version 2 (word test AND image cosine);
    - guessability: three text-only calls per kept question with rotated options; store the count of correct
      replies as `guess_hits`; never filter by it;
    - one call ledger with a declared hard cap for the whole task (runs/v4/gen_ledger.json)."""
    raise NotImplementedError("v4 skeleton F5")


def stage_labels(a) -> None:
    """F6. Run the v3 visibility filter unchanged; then add `source_states` (states overlapping the source visible
    span by >= 2 s) and `identity_states` to each question; write questions_<cohort>_labelled.jsonl."""
    raise NotImplementedError("v4 skeleton F6")


def stage_baselines(a) -> None:
    """F7. For --rule r6 | r7 | r8 | r9: build state documents, score, select; write
    runs/v4/baselines/<rule>/<cohort>_<setting>.json ({qa_id: [times]}) for every development setting (at most
    12), and a JSON list of the settings tried. On dev cohorts choose the best setting by labelled-interval hit@4
    and store it in SETTINGS; on other cohorts run only the stored setting."""
    import datetime  # noqa: PLC0415
    import json  # noqa: PLC0415
    from pathlib import Path  # noqa: PLC0415

    from videoqa.v4 import baselines, grids, io, metrics, signals  # noqa: PLC0415

    rules = ["r6", "r7", "r8"] if a.rule in (None, "all") else [a.rule]
    qs = [q for q in io.questions(a.cohort) if (Path("cache/v4/ocr") / f"{q['lecture']}.json").exists()]
    if not qs:
        raise SystemExit("no question has states and OCR yet")
    sig = {}
    for n, q in enumerate(qs):
        sig[q["qa_id"]] = signals.question_signals(a.cohort, q)
        if (n + 1) % 100 == 0:
            print(f"signals {n + 1}/{len(qs)}", flush=True)
    settings_path = Path(SETTINGS)
    settings = json.loads(settings_path.read_text(encoding="utf-8"))
    tune = a.cohort in ("dev", "dev2") and a.tune
    for rule in rules:
        grid = {"r6": grids.R6, "r7": grids.R7, "r8": grids.R8}[rule]
        if not tune:
            grid = [settings[rule]["setting"]]
        scores = {}
        for st in grid:
            chosen = {}
            for q in qs:
                idx = signals.lecture_index(a.cohort, q["lecture"])
                g = sig[q["qa_id"]]
                if rule == "r6":
                    t = baselines.r6_ocr_bm25(idx.docs, g, st["query"], st["b"], st["fuzzy"])
                elif rule == "r7":
                    t = baselines.r7_fusion(idx.docs, g, tuple(st["w"]), st["fusion"])
                else:
                    t = baselines.r8_dense_text(idx.docs, signals.dense_text(a.cohort, q, idx, st["fields"], st["query"]), g)
                chosen[q["qa_id"]] = t
            name = grids.name_of(st)
            path = Path("runs/v4/baselines") / rule / f"{a.cohort}_{name}.json"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(chosen), encoding="utf-8")
            h = {q["qa_id"]: int(metrics.interval_hit(chosen[q["qa_id"]], io.spans(q))) for q in qs}
            hs = {q["qa_id"]: int(metrics.interval_hit(chosen[q["qa_id"]], io.spans(q, strict=True))) for q in qs}
            scores[name] = {"setting": st, "hit@4": metrics.rate(h), "s_src": metrics.rate(hs), "n": len(qs)}
            print(rule, name, scores[name]["hit@4"], scores[name]["s_src"], flush=True)
        if tune:
            best = max(scores.values(), key=lambda r: (r["hit@4"], r["s_src"]))
            settings[rule] = {"setting": best["setting"], "dev_scores": {k: [v["hit@4"], v["s_src"]] for k, v in scores.items()},
                              "chosen_by": "W10", "on": f"{a.cohort} ({len(qs)} questions)",
                              "date": datetime.date.today().isoformat()}
            settings_path.write_text(json.dumps(settings, indent=2) + "\n", encoding="utf-8")
            print(rule, "best", grids.name_of(best["setting"]), best["hit@4"])


def stage_report(a) -> None:
    """F8. reports/v4/baselines_<cohort>.md: one row per system (old systems re-read from their selection files),
    columns hit@4, S-src, state_hit@4, frames shown, search work; paired differences against R5 and S2m; by
    question type and by guessability. Ends with the gate G0 table filled in and the decision it implies."""
    import json  # noqa: PLC0415
    from pathlib import Path  # noqa: PLC0415

    from videoqa.v4 import grids, io, labels, metrics, states  # noqa: PLC0415

    settings = json.loads(Path(SETTINGS).read_text(encoding="utf-8"))
    qs = [q for q in io.questions(a.cohort) if (Path("cache/v4/ocr") / f"{q['lecture']}.json").exists()]
    lec = {q["qa_id"]: q["lecture"] for q in qs}
    systems = {}
    for name in ("S1", "S2m", "R4", "R5"):
        p = Path("runs/v4/selections") / name / f"{a.cohort}.json"
        if p.exists():
            systems[name] = json.loads(p.read_text(encoding="utf-8"))
    for rule in ("r6", "r7", "r8"):
        if settings.get(rule, {}).get("setting"):
            p = Path("runs/v4/baselines") / rule / f"{a.cohort}_{grids.name_of(settings[rule]['setting'])}.json"
            if p.exists():
                systems[rule.upper()] = json.loads(p.read_text(encoding="utf-8"))
    st_cache = {}
    res = {}
    for name, chosen in systems.items():
        h, hs, sh, nshown = {}, {}, {}, []
        for q in qs:
            t = chosen[q["qa_id"]]
            if q["lecture"] not in st_cache:
                st_cache[q["lecture"]] = states.load_states(f"cache/v4/states/{q['lecture']}.json")
            st = st_cache[q["lecture"]]
            h[q["qa_id"]] = int(metrics.interval_hit(t, io.spans(q)))
            hs[q["qa_id"]] = int(metrics.interval_hit(t, io.spans(q, strict=True)))
            sh[q["qa_id"]] = int(metrics.state_hit(t, st, labels.accepted_states(q, st)))
            nshown.append(len({states.state_of_time(st, x) for x in t}))
        res[name] = {"hit": h, "src": hs, "state": sh, "distinct_states": round(sum(nshown) / len(nshown), 2)}
    md = [f"# Baselines and old systems on {a.cohort} (W10)", "",
          f"{len(qs)} questions on {len(set(lec.values()))} lectures. Development data; the old dev cohort was used to "
          "choose the frozen study's settings, so these are development numbers, not test results. hit@4 and S-src: "
          "automatic labelled intervals with the 1 s tolerance; state_hit@4: a shown frame in a source state or a "
          "state of the same slide identity (labels from our own slide states, `src/videoqa/v4/labels.py`). Distinct "
          "states: mean number of different states among the shown frames.", "",
          "| System | hit@4 | S-src | state_hit@4 | distinct states |", "|---|---|---|---|---|"]
    for name, r in res.items():
        md.append(f"| {name} | {metrics.rate(r['hit'])} | {metrics.rate(r['src'])} | {metrics.rate(r['state'])} | {r['distinct_states']} |")
    md += ["", "## Paired differences (hit@4, points, 95% interval; lectures resampled; uncorrected, development)", "",
           "| Contrast | hit@4 | S-src |", "|---|---|---|"]
    for x in [n for n in res if n.startswith("R") and n not in ("R4", "R5")]:
        for y in ("S2m", "R5"):
            if y in res:
                d1 = metrics.paired_difference(res[x]["hit"], res[y]["hit"], lec)
                d2 = metrics.paired_difference(res[x]["src"], res[y]["src"], lec)
                md.append(f"| {x} - {y} | {d1['diff']:+.1f} ({d1['lo']:+.1f}, {d1['hi']:+.1f}) | {d2['diff']:+.1f} ({d2['lo']:+.1f}, {d2['hi']:+.1f}) |")
    for rule in ("r6", "r7", "r8"):
        sc = settings.get(rule, {}).get("dev_scores")
        if sc:
            md += ["", f"## {rule.upper()} development settings (hit@4, S-src)", "", "| Setting | hit@4 | S-src |", "|---|---|---|"]
            md += [f"| {k} | {v[0]} | {v[1]} |" for k, v in sc.items()]
    out = Path("reports/v4") / f"baselines_{a.cohort}.md"
    out.write_text("\n".join(md) + "\n", encoding="utf-8")
    Path("runs/v4").mkdir(parents=True, exist_ok=True)
    (Path("runs/v4") / f"baseline_hits_{a.cohort}.json").write_text(
        json.dumps({k: {m: v[m] for m in ("hit", "src", "state")} for k, v in res.items()}), encoding="utf-8")
    print("\n".join(md[:12 + len(res)]))


def _review_sheets(out, lecture, states):
    from PIL import Image, ImageDraw, ImageFont

    from videoqa.frames import decode_at
    from videoqa.v4 import io

    def timestamp(seconds):
        minutes, seconds = divmod(int(seconds), 60)
        return f"{minutes:02d}:{seconds:02d}"

    video = io.video_path("dev2", lecture)
    paths = []
    font = ImageFont.load_default(size=20)
    for offset in range(0, len(states), 24):
        page = states[offset:offset + 24]
        frames = decode_at(video, [s.rep_time for s in page]).frames      # native 640x360: legibility is judged
        tw = 640
        heights = [round(tw * f.height / f.width) for f in frames]
        row_height = max(heights) + 32
        sheet = Image.new("RGB", (4 * tw, ((len(page) + 3) // 4) * row_height), "white")
        draw = ImageDraw.Draw(sheet)
        for i, (s, frame, height) in enumerate(zip(page, frames, heights, strict=True)):
            x, y = (i % 4) * tw, (i // 4) * row_height
            sheet.paste(frame.image.resize((tw, height), Image.Resampling.LANCZOS), (x, y))
            label = f"S{offset + i + 1}  {timestamp(s.start)}-{timestamp(s.end)}"
            draw.text((x + 6, y + height + 3), label, fill="black", font=font)
        suffix = f"_{offset // 24 + 1}" if len(states) > 24 else ""
        path = f"sheets/{lecture}{suffix}.jpg"
        sheet.save(out / path, quality=88)
        paths.append(path)
    return paths


def stage_packets(a) -> None:
    """F9. Draw --n questions by hash (one per lecture first), build review packets (question, options, key, a
    numbered contact sheet of the lecture's state representative frames; no system output) under
    runs/v4/review/<cohort>/ (not in git)."""
    import json
    from collections import Counter
    from pathlib import Path

    from videoqa.v4 import io, labels, states

    if a.cohort != "dev2":
        raise SystemExit("review packets require --cohort dev2")
    out = Path("runs/v4/review/dev2")
    manifest = out / "packets.json"
    if manifest.exists() and not a.force:
        raise SystemExit(f"{manifest} exists; use --force to regenerate")
    chosen = labels.draw_review(io.questions("dev2"), a.n)
    (out / "sheets").mkdir(parents=True, exist_ok=True)
    lectures, packets, auto = {}, [], {}
    sheets = tiles = 0
    for i, q in enumerate(chosen, 1):
        lecture = q["lecture"]
        if lecture not in lectures:
            ordered = sorted(states.load_states(f"cache/v4/states/{lecture}.json"), key=lambda s: s.start)
            paths = _review_sheets(out, lecture, ordered)
            rows = [dict(k=k, state_id=s.id, start=s.start, end=s.end, rep_time=s.rep_time)
                    for k, s in enumerate(ordered, 1)]
            lectures[lecture] = ordered, rows, paths, io.transcript("dev2", lecture)
            sheets += len(paths)
            tiles += len(rows)
        ordered, rows, paths, lines = lectures[lecture]
        start, end = q["source_segment"]
        packet = {key: q[key] for key in ("qa_id", "lecture", "type", "question", "options")}
        packets.append(dict(packet, pid=f"P{i:03d}", key_index=q["answer_index"], sheets=paths, states=rows,
                            transcript_excerpt=[line for line in lines if line[0] < end and start < line[1]]))
        auto[q["qa_id"]] = dict(accepted_states=sorted(labels.accepted_states(q, ordered)),
                                source_states=sorted(labels.source_states(q, ordered)))
    (out / "auto_labels.json").write_text(json.dumps(auto, indent=2), encoding="utf-8")
    manifest.write_text(json.dumps(packets, indent=2, ensure_ascii=False), encoding="utf-8")
    types = dict(sorted(Counter(q.get("type", "T1") for q in chosen).items()))
    print(f"{len(packets)} questions, {len(lectures)} lectures, types {types}, {sheets} sheets, {tiles} total tiles")


def stage_r5(a) -> None:
    """R5's frozen rule (scripts/m3av_vsi.py, setting lam0.5_qo_max) on a cohort's questions, from the v4 embedding
    cache: runs/v4/r5/<cohort>.json = {qa_id: [up to 96 ranked times]}. The rebuild matches the saved dev ranking
    (W09). Needed by S7 and by the trained picker on cohorts the finished study never ran."""
    import json  # noqa: PLC0415
    import sys  # noqa: PLC0415
    from pathlib import Path  # noqa: PLC0415

    import numpy as np  # noqa: PLC0415

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from m3av_vsi import ranked, text_score, z  # noqa: PLC0415

    from videoqa.v4 import io  # noqa: PLC0415

    out = {}
    for q in io.questions(a.cohort):
        try:
            times, emb = io.features(a.cohort, q["lecture"])
        except FileNotFoundError:
            continue
        lines = io.transcript(a.cohort, q["lecture"])
        lm = io.text_embeddings([t for _, _, t in lines], "mpnet", f"lines_{q['lecture']}")
        qm = io.text_embeddings([q["question"] + " " + " ".join(q["options"])], "mpnet", f"queries_{a.cohort}")[0]
        st = z(text_score(times.astype(np.float64), [(x, y) for x, y, _ in lines], lm @ qm))
        qoe = io.text_embeddings([q["question"] + " " + o for o in q["options"]], "mobileclip", f"queries_{a.cohort}")
        out[q["qa_id"]] = ranked(times.astype(np.float64), 0.5 * st + 0.5 * z((emb @ qoe.T).max(1)))
    p = Path("runs/v4/r5") / f"{a.cohort}.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out), encoding="utf-8")
    print(f"R5 rankings for {len(out)} questions -> {p}")


STAGES = {"r5": stage_r5, "cohorts": stage_cohorts, "videos": stage_videos, "features": stage_features, "states": stage_states,
          "ocr": stage_ocr, "questions": stage_questions, "labels": stage_labels, "baselines": stage_baselines,
          "report": stage_report, "packets": stage_packets}
GPU_STAGES = {"features"}                                      # plus `baselines --rule r9`


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("stage", choices=sorted(STAGES))
    p.add_argument("--cohort", choices=("train", "dev", "test", "train2", "dev2", "fresh"))
    p.add_argument("--rule", choices=("r6", "r7", "r8", "r9", "all"))
    p.add_argument("--tune", action="store_true")
    p.add_argument("--link", action="store_true")
    p.add_argument("--n", type=int, default=100)
    p.add_argument("--force", action="store_true", help="replace existing review packets")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--cpu", action="store_true", help="features stage: run the encoder on the CPU")
    p.add_argument("--gpu-ok", default=None)
    a = p.parse_args()

    from videoqa.v4.guard import force_cpu, require_gpu_ticket  # noqa: PLC0415

    if a.stage in GPU_STAGES or (a.stage == "baselines" and a.rule == "r9"):
        require_gpu_ticket(a.gpu_ok)
    else:
        force_cpu()
    if a.cohort == "fresh":
        guard_fresh(a.cohort)
    STAGES[a.stage](a)


if __name__ == "__main__":
    main()
