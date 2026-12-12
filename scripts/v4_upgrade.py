"""The upgrade tasks A1-A7 of docs/v4/DIRECTION.md as one command with stages. SKELETON: stages raise NotImplementedError.

    uv run python scripts/v4_upgrade.py audit   --cohort dev                 # A1  CPU
    uv run python scripts/v4_upgrade.py s6      --cohort dev --tune          # A2  CPU (at most 12 settings)
    uv run python scripts/v4_upgrade.py s6      --cohort dev2                # A2  CPU, frozen setting
    uv run python scripts/v4_upgrade.py widen   --cohort dev                 # A3  CPU: widened pools + recall
    uv run python scripts/v4_upgrade.py s7      --cohort dev2                # A3  CPU
    uv run python scripts/v4_upgrade.py pools   --cohort train2 --gpu-ok yes # A4 input: S2m-style pools, cross-fitted Head A (GPU)
    uv run python scripts/v4_upgrade.py train                                # A4  CPU: 5-fold CV + final 3 seeds
    uv run python scripts/v4_upgrade.py s8      --cohort dev2                # A4  CPU
    uv run python scripts/v4_upgrade.py qa      --cohort dev2 --gpu-ok yes   # A6  GPU: answers, two models, controls
    uv run python scripts/v4_upgrade.py report  --cohort dev2                # tables, gates G1-G3
    uv run python scripts/v4_upgrade.py freeze                               # A7  writes docs/v4/freeze.json

Selections are written as runs/v4/selections/<system>/<cohort>.json: {qa_id: [frame times]} (at most four).
Old inputs are read-only: runs/v3_baseline/m3av_dev/hybrid_ahead_m3av/pools (S2m pools), runs/m3av/vsi (R5 times).
"""

from __future__ import annotations

import argparse

SELECTIONS = "runs/v4/selections"
CKPT = "runs/v4/picker/ckpt"
SETTINGS = "docs/v4/settings.json"
MAX_SETTINGS = 12
S8_MIN_GAIN = 1.5        # points of hit@4 on dev2 that S8 must gain over S7, with a paired interval above zero
G1_MIN_GAIN = 3.0        # best of S6/S7 over S2m on dev2
G3_MIN_GAIN = 1.5        # finalist over R7 on dev2
QA_MAX_DROP = -1.0       # lower interval bound of finalist - S2m answer accuracy on dev2 must be above this


def stage_audit(a) -> None:
    """A1. videoqa.v4.audit D1-D3 on the old dev cohort; write reports/v4/audit_dev.md and .json."""
    import datetime  # noqa: PLC0415
    import json  # noqa: PLC0415
    from pathlib import Path  # noqa: PLC0415

    from videoqa.v4 import grids, io, metrics, signals, upgrade_run as U  # noqa: PLC0415

    settings = json.loads(Path(SETTINGS).read_text(encoding="utf-8"))
    qs = [q for q in io.questions(a.cohort) if (Path("cache/v4/ocr") / f"{q['lecture']}.json").exists()]
    lec = {q["qa_id"]: q["lecture"] for q in qs}
    sig = {q["qa_id"]: signals.question_signals(a.cohort, q) for q in qs}
    fuzzy = bool(settings["r6"]["setting"]["fuzzy"])
    import numpy as np  # noqa: PLC0415

    from videoqa.v4 import labels  # noqa: PLC0415
    from videoqa.v4.states import load_states, state_of_time  # noqa: PLC0415
    from videoqa.v4.statedocs import top_distinct, z  # noqa: PLC0415

    tables = U.s2m_tables(a.cohort, qs, sig)
    s2m = json.loads(Path(f"runs/v4/selections/S2m/{a.cohort}.json").read_text(encoding="utf-8"))
    r5 = io.old_r5_ranking(a.cohort)
    md = [f"# Audits D1-D4 on {a.cohort} (W11; development, descriptive)", ""]
    # D1 candidate misses of S2m: rank of the first accepted state under each route
    miss = [q for q in qs if not metrics.interval_hit(list(tables[q["qa_id"]].times), io.spans(q))]
    rec = {"ocr": 0, "speech": 0, "visual": 0, "R5 ranked times": 0}
    for q in miss:
        idx = signals.lecture_index(a.cohort, q["lecture"])
        st = load_states(f"cache/v4/states/{q['lecture']}.json")
        acc = labels.accepted_states(q, st)
        g = sig[q["qa_id"]]
        ocr = z(g["ocr_qo_each"]) + z(g["ocr_fuzzy"]) if fuzzy else g["ocr_qo_each"]
        for name, sc in (("ocr", ocr), ("speech", g["speech"]), ("visual", g["visual_qo_each"])):
            top = top_distinct(idx.docs, sc, 10)
            rec[name] += any(idx.docs[i].state_id in acc for i in top)
        rs = []
        for t in r5[q["qa_id"]]:
            si = state_of_time(st, t)
            if si not in rs:
                rs.append(si)
            if len(rs) == 10:
                break
        rec["R5 ranked times"] += any(i in acc for i in rs)
    md += ["## D1. S2m's candidate misses: share recovered by each route's 10 best states", "",
           f"{len(miss)} of {len(qs)} questions ({100 * len(miss) / len(qs):.1f}%) have no S2m candidate in a labelled interval.", "",
           "| Route | recovered in top 10 states |", "|---|---|"]
    md += [f"| {k} | {v} ({100 * v / max(len(miss), 1):.1f}%) |" for k, v in rec.items()]
    # D2 selection misses
    sel = [q for q in qs if metrics.interval_hit(list(tables[q["qa_id"]].times), io.spans(q)) and not metrics.interval_hit(s2m[q["qa_id"]], io.spans(q))]
    best_ocr = same_id = 0
    for q in sel:
        ct = tables[q["qa_id"]]
        inside = [i for i, t in enumerate(ct.times) if metrics.interval_hit([t], io.spans(q))]
        o = U.text_score(ct, fuzzy)
        best_ocr += int(np.argmax(o)) in inside
        chosen_states = {ct.state[i] for i, t in enumerate(ct.times) if any(abs(t - x) < 1e-6 for x in s2m[q["qa_id"]])}
        same_id += any(ct.identity[i] in {ct.identity[j] for j in chosen_states if j < len(ct.identity)} for i in inside)
    md += ["", "## D2. S2m's selection misses", "",
           f"{len(sel)} questions ({100 * len(sel) / len(qs):.1f}%) have a candidate inside but no chosen frame inside.",
           f"In {best_ocr} of them ({100 * best_ocr / max(len(sel), 1):.1f}%) the pool's best frame-text match is an inside candidate."]
    # D3 redundancy
    md += ["", "## D3. Different states among the four shown frames", "", "| System | mean different states | share with 4 |", "|---|---|---|"]
    for name in ("S1", "S2m", "R5"):
        ch = json.loads(Path(f"runs/v4/selections/{name}/{a.cohort}.json").read_text(encoding="utf-8"))
        nd = []
        for q in qs:
            st = load_states(f"cache/v4/states/{q['lecture']}.json")
            nd.append(len({st[state_of_time(st, t)].identity if st[state_of_time(st, t)].identity >= 0 else ("u", state_of_time(st, t)) for t in ch[q["qa_id"]]}))
        md.append(f"| {name} | {np.mean(nd):.2f} | {100 * np.mean([x == 4 for x in nd]):.1f}% |")
    # D4 route complementarity
    routes = U.route_top4(qs, sig, a.cohort, fuzzy, settings["r7"]["setting"])
    hits = {k: {q["qa_id"]: int(metrics.interval_hit(v[q["qa_id"]], io.spans(q))) for q in qs} for k, v in routes.items()}
    base3 = ["ocr", "speech", "visual"]
    union = metrics.rate({q: int(any(hits[k][q] for k in base3)) for q in hits["ocr"]})
    md += ["", "## D4. Route complementarity (each route's own four frames over all states)", "",
           "| Route | hit@4 | only this route hits |", "|---|---|---|"]
    for k in routes:
        only = metrics.rate({q: int(hits[k][q] and not any(hits[o][q] for o in base3 if o != k)) for q in hits[k]}) if k in base3 else "-"
        md.append(f"| {k} | {metrics.rate(hits[k])} | {only} |")
    best1 = max(metrics.rate(hits[k]) for k in base3)
    md += ["", f"Union of the three routes (12 frames, not a system): {union}. Best single route: {best1}. "
           f"Room for hedging: {union - best1:.1f} points (rule of thumb fixed in the plan: under 3 points means little room)."]
    Path(f"reports/v4/audit_{a.cohort}.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


def stage_s6(a) -> None:
    """A2. features_plus.candidate_features on S2m's saved pools; picker.fused_pick. With --tune (old dev only):
    the 12 settings listed in DIRECTION A2; keep the best by labelled-interval hit@4; store it in SETTINGS with
    all 12 scores. Without --tune: run the stored setting. Write the selection file and the loss table
    (metrics.loss_table) next to S2m's."""
    import datetime  # noqa: PLC0415
    import json  # noqa: PLC0415
    from pathlib import Path  # noqa: PLC0415

    from videoqa.v4 import grids, io, metrics, signals, upgrade_run as U  # noqa: PLC0415

    settings = json.loads(Path(SETTINGS).read_text(encoding="utf-8"))
    qs = [q for q in io.questions(a.cohort) if (Path("cache/v4/ocr") / f"{q['lecture']}.json").exists()]
    lec = {q["qa_id"]: q["lecture"] for q in qs}
    sig = {q["qa_id"]: signals.question_signals(a.cohort, q) for q in qs}
    fuzzy = bool(settings["r6"]["setting"]["fuzzy"])
    tables = U.s2m_tables(a.cohort, qs, sig)
    grid = grids.S6 if a.tune else [settings["s6"]["setting"]]
    if a.tune and a.cohort not in ("dev", "dev2"):
        raise SystemExit("S6 is tuned on development data only")
    scores, runs = {}, {}
    for st in grid:
        chosen = {q["qa_id"]: U.pick(tables[q["qa_id"]], st, fuzzy) for q in qs}
        ev = U.evaluate(qs, chosen, a.cohort)
        name = grids.name_of(st)
        runs[name] = (st, chosen, ev)
        scores[name] = [metrics.rate(ev["hit"]), metrics.rate(ev["src"]), metrics.rate(ev["state"])]
        print("S6", name, scores[name], flush=True)
    best = max(runs, key=lambda n: (scores[n][0], scores[n][1]))
    st, chosen, ev = runs[best]
    io.write_selection("S6", a.cohort, chosen)
    if a.tune:
        settings["s6"] = {"setting": st, "dev_scores": scores, "chosen_by": "W12", "on": f"{a.cohort} ({len(qs)} questions)",
                          "date": datetime.date.today().isoformat()}
        Path(SETTINGS).write_text(json.dumps(settings, indent=2) + "\n", encoding="utf-8")
    loss = U.loss_counts(qs, tables, chosen)
    s2m = {q["qa_id"]: io.old_hits(a.cohort, "S2m")[q["qa_id"]] for q in qs} if a.cohort in ("dev", "test") else None
    Path("runs/v4").mkdir(parents=True, exist_ok=True)
    Path(f"runs/v4/s6_{a.cohort}.json").write_text(json.dumps({"best": best, "scores": scores, "loss": loss}), encoding="utf-8")
    print("S6 best", best, scores[best], "loss", loss)
    if s2m:
        print("S6 - S2m", metrics.paired_difference(ev["hit"], s2m, lec))


def stage_widen(a) -> None:
    """A3. candidates_plus.union_pool for every question; save pools to runs/v4/pools/<cohort>/; report candidate
    recall against S2m's pool and by source route."""
    import datetime  # noqa: PLC0415
    import json  # noqa: PLC0415
    from pathlib import Path  # noqa: PLC0415

    from videoqa.v4 import grids, io, metrics, signals, upgrade_run as U  # noqa: PLC0415

    settings = json.loads(Path(SETTINGS).read_text(encoding="utf-8"))
    qs = [q for q in io.questions(a.cohort) if (Path("cache/v4/ocr") / f"{q['lecture']}.json").exists()]
    lec = {q["qa_id"]: q["lecture"] for q in qs}
    sig = {q["qa_id"]: signals.question_signals(a.cohort, q) for q in qs}
    fuzzy = bool(settings["r6"]["setting"]["fuzzy"])
    r5 = io.old_r5_ranking(a.cohort) if a.cohort in ("dev", "test") else json.loads(Path(f"runs/v4/r5/{a.cohort}.json").read_text(encoding="utf-8"))
    base = U.s2m_tables(a.cohort, qs, sig)
    wide = U.wide_tables(a.cohort, qs, sig, r5, with_head=True)
    nohead = U.wide_tables(a.cohort, qs, sig, r5, with_head=False)
    import numpy as np  # noqa: PLC0415

    out = {"S2m pool": [U.candidate_recall(qs, base), float(np.mean([len(t.times) for t in base.values()]))],
           "S7 pool": [U.candidate_recall(qs, wide), float(np.mean([len(t.times) for t in wide.values()]))],
           "S7-nh pool": [U.candidate_recall(qs, nohead), float(np.mean([len(t.times) for t in nohead.values()]))]}
    Path(f"runs/v4/widen_{a.cohort}.json").write_text(json.dumps(out), encoding="utf-8")
    for k, v in out.items():
        print(k, "candidate recall", v[0], "mean candidates", round(v[1], 1))


def stage_s7(a) -> None:
    """A3. The A2 picker with its frozen setting on the widened pools."""
    import datetime  # noqa: PLC0415
    import json  # noqa: PLC0415
    from pathlib import Path  # noqa: PLC0415

    from videoqa.v4 import grids, io, metrics, signals, upgrade_run as U  # noqa: PLC0415

    settings = json.loads(Path(SETTINGS).read_text(encoding="utf-8"))
    qs = [q for q in io.questions(a.cohort) if (Path("cache/v4/ocr") / f"{q['lecture']}.json").exists()]
    lec = {q["qa_id"]: q["lecture"] for q in qs}
    sig = {q["qa_id"]: signals.question_signals(a.cohort, q) for q in qs}
    fuzzy = bool(settings["r6"]["setting"]["fuzzy"])
    r5 = io.old_r5_ranking(a.cohort) if a.cohort in ("dev", "test") else json.loads(Path(f"runs/v4/r5/{a.cohort}.json").read_text(encoding="utf-8"))
    st = settings["s6"]["setting"]
    res = {}
    for name, head in (("S7", True), ("S7-nh", False), ("S7-lite", None)):
        tables = U.wide_tables(a.cohort, qs, sig, r5, with_head=head)
        chosen = {q["qa_id"]: U.pick(tables[q["qa_id"]], st, fuzzy) for q in qs}
        ev = U.evaluate(qs, chosen, a.cohort)
        res[name] = (ev, U.loss_counts(qs, tables, chosen), U.candidate_recall(qs, tables))
        io.write_selection(name, a.cohort, chosen)
        print(name, metrics.rate(ev["hit"]), metrics.rate(ev["src"]), metrics.rate(ev["state"]), "loss", res[name][1], flush=True)
    d = metrics.paired_difference(res["S7-nh"][0]["hit"], res["S7"][0]["hit"], lec)
    print("S7-nh - S7", d)
    print("S7-lite - S7", metrics.paired_difference(res["S7-lite"][0]["hit"], res["S7"][0]["hit"], lec))
    if a.cohort == "dev":
        keep_head = not (d["diff"] >= -0.5)
        settings["s7_uses_head_a"] = {"value": keep_head, "s7_hit": metrics.rate(res["S7"][0]["hit"]),
                                      "s7_nh_hit": metrics.rate(res["S7-nh"][0]["hit"]), "difference": d,
                                      "rule": "S7-nh replaces S7 if within 0.5 points of hit@4 on old dev",
                                      "chosen_by": "W13", "date": datetime.date.today().isoformat()}
        Path(SETTINGS).write_text(json.dumps(settings, indent=2) + "\n", encoding="utf-8")
        print("keep Head A in S7:", keep_head)
    Path(f"runs/v4/s7_{a.cohort}.json").write_text(json.dumps({k: {"loss": v[1], "recall": v[2]} for k, v in res.items()}), encoding="utf-8")


def stage_pools(a) -> None:
    """A4 input. GPU. Build S2m-style pools for train and train2 with Head A cross-fitted over 4 lecture folds
    (picker.crossfit_folds; train the fold models with the v3 Head A recipe, scripts/run_s2m.sh), and for dev2
    with the old S2m checkpoints. Requires --gpu-ok yes."""
    raise NotImplementedError("v4 skeleton A4")


def stage_train(a) -> None:
    """A4. picker.ListwiseScorer: 5-fold cross-validation by lecture on train + train2 (report hit@4 per fold
    against the fused picker on the same folds), then train SEEDS final models on all of it; save to CKPT."""
    import datetime  # noqa: PLC0415
    import hashlib  # noqa: PLC0415
    import json  # noqa: PLC0415
    import pickle  # noqa: PLC0415
    from pathlib import Path  # noqa: PLC0415

    import numpy as np  # noqa: PLC0415

    from videoqa.v4 import features_plus as FP, grids, hedge, io, metrics, picker, upgrade_run as U  # noqa: PLC0415
    from videoqa.v4.statedocs import z  # noqa: PLC0415

    settings = json.loads(Path(SETTINGS).read_text(encoding="utf-8"))
    cache = Path("runs/v4/picker/train_pools.pkl")
    if cache.exists():
        data = pickle.loads(cache.read_bytes())
    else:
        data = []
        for cohort in ("train", "train2"):
            try:
                qs = io.questions(cohort)
            except FileNotFoundError:
                print(cohort, "has no questions yet; skipped", flush=True)
                continue
            qs = [q for q in qs if q.get("type", "T1") != "T4"
                  and (Path("cache/v4/ocr") / f"{q['lecture']}.json").exists()]
            r5 = io.old_r5_ranking(cohort) if cohort != "train" else json.loads(Path("runs/v4/r5/train.json").read_text(encoding="utf-8"))
            qs = [q for q in qs if q["qa_id"] in r5]
            data += U.pool_data(cohort, qs, r5)
            print(cohort, len(qs), "pools", flush=True)
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_bytes(pickle.dumps(data))
    fold = {d["lecture"]: int(hashlib.sha256(f"v4-s8cv:{d['lecture']}".encode()).hexdigest(), 16) % 5 for d in data}
    s6 = settings["s6"]["setting"]
    results = {}
    for st in grids.S8_CV:
        names = FP.FEATURES if st["features"] == "all" else FP.NO_CUES
        cols = [FP.FEATURES.index(n) for n in names]
        hits, base = [], []
        for k in range(5):
            tr = [d for d in data if fold[d["lecture"]] != k]
            te = [d for d in data if fold[d["lecture"]] == k]
            m = picker.ListwiseScorer(len(cols), st["hidden"])
            m.fit([d["X"][:, cols] for d in tr], [d["w"] for d in tr], [d["lecture"] for d in tr], seed=0, epochs=30)
            calib = None
            if st["select"] != "top":
                sc = np.concatenate([m.score(d["X"][:, cols]) for d in tr])
                calib = hedge.calibrate(sc, np.concatenate([(d["w"] > 0).astype(float) for d in tr]))
            for d in te:
                t = U.s8_select(m, d, cols, "top" if st["select"] == "top" else "greedy_any", calib)
                hits.append(int(metrics.interval_hit(t, io.spans(d["q"]))))
                base.append(int(metrics.interval_hit(U.pick(d["ct"], s6, bool(settings["r6"]["setting"]["fuzzy"])), io.spans(d["q"]))))
        results[grids.name_of(st)] = {"setting": st, "cv_hit": round(100 * float(np.mean(hits)), 1),
                                      "fused_same_folds": round(100 * float(np.mean(base)), 1), "n": len(hits)}
        print("S8 CV", grids.name_of(st), results[grids.name_of(st)], flush=True)
    best = max(results.values(), key=lambda r: r["cv_hit"])
    st = best["setting"]
    names = FP.FEATURES if st["features"] == "all" else FP.NO_CUES
    cols = [FP.FEATURES.index(n) for n in names]
    m = picker.ListwiseScorer(len(cols), st["hidden"])
    hist = [m.fit([d["X"][:, cols] for d in data], [d["w"] for d in data], [d["lecture"] for d in data], seed=s, epochs=30)
            for s in picker.SEEDS]
    calib = None
    if st["select"] != "top":
        sc = np.concatenate([m.score(d["X"][:, cols]) for d in data])
        calib = hedge.calibrate(sc, np.concatenate([(d["w"] > 0).astype(float) for d in data]))
    m.save(str(Path(CKPT) / "s8.pt"))
    settings["s8"] = dict(settings.get("s8", {}), cv_setting=st, cv_results={k: [v["cv_hit"], v["fused_same_folds"]] for k, v in results.items()},
                          calibration=calib, features=names, train_pools=len(data),
                          final_inner_top1=[h["best_inner_top1"] for h in hist], date=datetime.date.today().isoformat())
    Path(SETTINGS).write_text(json.dumps(settings, indent=2) + "\n", encoding="utf-8")
    md = ["# S8 trained picker: cross-validation on training lectures (W19)", "",
          f"{len(data)} training pools (S7-lite candidates) from the old train and train2 cohorts, T4 excluded; 5 folds by "
          "lecture. 'fused' is S6's training-free picker on the same held-out folds. Labels: candidate inside the "
          "source segment's span (weight 1) or a valid repeat's span (0.5).", "",
          "| Setting | CV hit@4 (S8) | CV hit@4 (fused) |", "|---|---|---|"]
    md += [f"| {k} | {v['cv_hit']} | {v['fused_same_folds']} |" for k, v in results.items()]
    md += ["", f"Kept: `{grids.name_of(st)}`; final model: 3 seeds on all pools, `runs/v4/picker/ckpt/s8.pt`."]
    Path("reports/v4/s8_cv.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


def stage_s8(a) -> None:
    """A4. Learned score + greedy one-per-identity on the widened pools; write the selection file."""
    import datetime  # noqa: PLC0415
    import json  # noqa: PLC0415
    from pathlib import Path  # noqa: PLC0415

    from videoqa.v4 import features_plus as FP, io, metrics, picker, upgrade_run as U  # noqa: PLC0415

    settings = json.loads(Path(SETTINGS).read_text(encoding="utf-8"))
    st = settings["s8"]["cv_setting"]
    cols = [FP.FEATURES.index(n) for n in settings["s8"]["features"]]
    m = picker.ListwiseScorer.load(str(Path(CKPT) / "s8.pt"))
    qs = [q for q in io.questions(a.cohort) if (Path("cache/v4/ocr") / f"{q['lecture']}.json").exists()]
    r5 = io.old_r5_ranking(a.cohort)
    qs = [q for q in qs if q["qa_id"] in r5]
    data = U.pool_data(a.cohort, qs, r5)
    sel = "top" if st["select"] == "top" else "greedy_any"
    chosen = {d["qa_id"]: U.s8_select(m, d, cols, sel, settings["s8"].get("calibration")) for d in data}
    io.write_selection("S8", a.cohort, chosen)
    ev = U.evaluate(qs, chosen, a.cohort)
    print("S8", a.cohort, metrics.rate(ev["hit"]), metrics.rate(ev["src"]), metrics.rate(ev["state"]))
    p7 = Path(f"runs/v4/selections/S7-lite/{a.cohort}.json")
    if p7.exists():
        s7 = json.loads(p7.read_text(encoding="utf-8"))
        lec = {q["qa_id"]: q["lecture"] for q in qs}
        e7 = U.evaluate(qs, s7, a.cohort)
        d = metrics.paired_difference(ev["hit"], e7["hit"], lec)
        print("S8 - S7-lite", d)
        if a.cohort == "dev2":
            keep = d["diff"] >= S8_MIN_GAIN and d["lo"] > 0
            settings["s8"].update(kept=keep, s8_minus_s7_dev2=d, date_dev2=datetime.date.today().isoformat())
            Path(SETTINGS).write_text(json.dumps(settings, indent=2) + "\n", encoding="utf-8")
            print("S8 kept:", keep)


def stage_qa(a) -> None:
    """A6. GPU. Answer accuracy for the finalist, S2m, R5, R7 and both controls with two frozen answer models, one
    model at a time, reusing scripts/m3av_qa.py (same prompt, 640 px cap, failure rule decided in code before the
    run, memory logged and the allocator capped). Requires --gpu-ok yes."""
    import json  # noqa: PLC0415
    from pathlib import Path  # noqa: PLC0415

    from videoqa.v4 import qa  # noqa: PLC0415

    if a.cohort in ("test", "fresh"):
        raise SystemExit("answer accuracy runs on development cohorts only")
    if a.report:
        settings = json.loads(Path(SETTINGS).read_text(encoding="utf-8"))
        fin = "S8" if settings.get("s8", {}).get("kept") else "S7-lite"
        if Path("docs/v4/CLOSED.md").exists():      # closing rule (DIRECTION section 6): R7 is the finalist
            fin = "R7"
        tags = [t for t in qa.MODELS if (qa.root(a.cohort, t) / "records.jsonl").exists()]
        md = qa.report(a.cohort, tags, fin)
        Path(f"reports/v4/qa_{a.cohort}.md").write_text(md, encoding="utf-8")
        print(md)
        return
    print(qa.run(a.cohort, a.model, a.limit))


def stage_report(a) -> None:
    """reports/v4/upgrade_<cohort>.md: every system (hit@4, S-src, state_hit@4, frames shown, decoded frames,
    loss table), paired differences, and gates G1-G3 of DIRECTION section 6 filled in with pass or fail."""
    raise NotImplementedError("v4 skeleton")


def stage_freeze(a) -> None:
    """A7. Refuse unless gates G1 and G3 are recorded as passed (or docs/v4/CLOSED.md exists and R7 is the
    finalist). Write docs/v4/freeze.json: git commit, SETTINGS content, sha256 of every checkpoint and of
    data/m3av2/cohorts.json, the finalist's name. Refuse to overwrite."""
    import datetime  # noqa: PLC0415
    import hashlib  # noqa: PLC0415
    import json  # noqa: PLC0415
    import subprocess  # noqa: PLC0415
    from pathlib import Path  # noqa: PLC0415

    out = Path("docs/v4/freeze.json")
    if out.exists():
        raise SystemExit(f"{out} exists; a freeze is never overwritten")
    settings = json.loads(Path(SETTINGS).read_text(encoding="utf-8"))
    gates = settings.get("gates", {})
    closed = Path("docs/v4/CLOSED.md").exists()
    passed = all((gates.get(g) or {}).get("pass") for g in ("G1", "G3"))
    if not passed and not closed:
        raise SystemExit("gates G1 and G3 are not both passed and the branch is not closed")
    if subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], capture_output=True, text=True,
                      check=True).stdout.strip():
        raise SystemExit("commit every tracked change first: the freeze names one commit")
    finalist = "R7" if closed else ("S8" if settings.get("s8", {}).get("kept") else "S7-lite")
    # every file the finalist's frames depend on (R7: states, frame text, the three signals, the fusion)
    code = ["src/videoqa/v4/baselines.py", "src/videoqa/v4/statedocs.py", "src/videoqa/v4/signals.py",
            "src/videoqa/v4/states.py", "src/videoqa/v4/ocr_cache.py", "src/videoqa/v4/fuzzy.py",
            "src/videoqa/v4/textenc.py", "src/videoqa/v4/io.py", "src/videoqa/retrieval.py", "src/videoqa/frames.py",
            "src/videoqa/v2/encoders.py", "scripts/m3av_vsi.py", "scripts/m3av_head_a_data.py", "scripts/v4_foundation.py",
            "data/m3av2/cohorts.json", SETTINGS, "docs/v4/prompts.md"]
    if finalist != "R7":
        code += ["src/videoqa/v4/picker.py", "src/videoqa/v4/features_plus.py", "src/videoqa/v4/candtable.py",
                 "src/videoqa/v4/upgrade_run.py", "src/videoqa/v4/hedge.py"]
    ckpts = sorted(str(p) for p in Path(CKPT).glob("*.pt")) if finalist == "S8" else []

    def sha(p: str) -> str:
        return hashlib.sha256(Path(p).read_bytes()).hexdigest()

    import importlib.metadata as md  # noqa: PLC0415

    freeze = {"date": datetime.date.today().isoformat(), "branch_closed": closed, "finalist": finalist,
              "finalist_setting": settings["r7"]["setting"] if finalist == "R7" else settings.get("s8", {}).get("cv_setting"),
              "commit": subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip(),
              "settings": settings, "files_sha256": {p: sha(p) for p in code}, "checkpoints_sha256": {p: sha(p) for p in ckpts},
              "frame_text_engine": {"package": "rapidocr-onnxruntime", "version": md.version("rapidocr-onnxruntime"),
                                    "onnxruntime": md.version("onnxruntime"), "device": "CPU (V4_OCR_GPU unset), as for "
                                    "every cache read so far", "use_cls": False, "scale": settings["ocr_scale"]["value"]},
              "rule": "no change to code, settings or checkpoints of the finalist after this file; the fresh cohort is "
                      "opened once in the joint confirmation run (FOUNDATION section 6)"}
    out.write_text(json.dumps(freeze, indent=2) + "\n", encoding="utf-8")
    print(f"frozen {finalist} at {freeze['commit'][:7]} -> {out}")


def stage_repro(a) -> None:
    """A0b. CPU. Trust check before any new number: recompute the frames S2m and S1 showed on the cohort
    (videoqa.v4.io.old_chosen_times, MobileCLIP text tower on the CPU) and R4's and R5's from their pools; compute
    hit@4 and S-src per question with videoqa.v4.metrics; compare with reports/m3av/hits_<split>.json
    (videoqa.v4.io.old_hits). Every question must agree for all four systems. Write reports/v4/repro_<cohort>.md
    with the counts. If any question differs: stop, list the ids, change nothing else."""
    import json  # noqa: PLC0415
    from pathlib import Path  # noqa: PLC0415

    from videoqa.v4 import io, metrics  # noqa: PLC0415

    split = a.cohort
    qs = io.questions(split)
    qo = io.text_embeddings([io.qo_text(q["question"], q["options"]) for q in qs], "mobileclip", f"{split}_qo")
    rows, bad, chosen = [], {}, {}
    for system in ("S1", "S2m", "R4", "R5"):
        saved, saved_s = io.old_hits(split, system), io.old_hits(split, system, strict=True)
        agree = agree_s = 0
        chosen[system] = {}
        for q, e in zip(qs, qo, strict=True):
            times = io.old_chosen_times(split, system, q["qa_id"], e)
            chosen[system][q["qa_id"]] = times
            h = int(metrics.interval_hit(times, io.spans(q)))
            hs = int(metrics.interval_hit(times, io.spans(q, strict=True)))
            agree += h == saved[q["qa_id"]]
            agree_s += hs == saved_s[q["qa_id"]]
            if h != saved[q["qa_id"]] or hs != saved_s[q["qa_id"]]:
                bad.setdefault(system, []).append(q["qa_id"])
        rows.append((system, len(qs), agree, agree_s, metrics.rate(saved), metrics.rate(saved_s)))
        io.write_selection(system, split, chosen[system])
        print(system, rows[-1], flush=True)
    out = Path("reports/v4"); out.mkdir(parents=True, exist_ok=True)
    md = [f"# Reproduction of the frozen systems on old {split} (work order W04)", "",
          "Recomputed chosen frames (S1, S2m: the frozen `select(pool, \"mmropt\", 4, qo_emb)`; R4, R5: their pools) "
          "against the saved per-question hits in `reports/m3av/hits_" + split + ".json`.", "",
          "| System | Questions | hit@4 agree | S-src agree | saved hit@4 | saved S-src |", "|---|---|---|---|---|---|"]
    md += [f"| {s} | {n} | {x} | {y} | {h} | {hs} |" for s, n, x, y, h, hs in rows]
    md += ["", "Disagreeing questions: " + (json.dumps(bad) if bad else "none") + "."]
    (out / f"repro_{split}.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    if bad:
        raise SystemExit(f"reproduction failed: {{k: len(v) for k, v in bad.items()}}")
    print("reproduction exact for all systems")


def stage_ablate(a) -> None:
    """A2b. CPU, old dev only. With S6's kept setting: drop one signal at a time (frame text, speech, picture),
    drop the one-frame-per-slide rule, and switch the fuzzy match off; report hit@4, S-src and the paired
    difference to full S6 for each. Descriptive; it chooses nothing. reports/v4/ablation_dev.md."""
    import datetime  # noqa: PLC0415
    import json  # noqa: PLC0415
    from pathlib import Path  # noqa: PLC0415

    from videoqa.v4 import grids, io, metrics, signals, upgrade_run as U  # noqa: PLC0415

    settings = json.loads(Path(SETTINGS).read_text(encoding="utf-8"))
    qs = [q for q in io.questions(a.cohort) if (Path("cache/v4/ocr") / f"{q['lecture']}.json").exists()]
    lec = {q["qa_id"]: q["lecture"] for q in qs}
    sig = {q["qa_id"]: signals.question_signals(a.cohort, q) for q in qs}
    fuzzy = bool(settings["r6"]["setting"]["fuzzy"])
    tables = U.s2m_tables(a.cohort, qs, sig)
    base = dict(settings["s6"]["setting"])
    variants = {"full S6": (base, fuzzy)}
    w = list(base["w"])
    for i, nm in enumerate(("picture", "speech", "frame text")):
        if w[i]:
            ww = list(w); ww[i] = 0
            variants[f"without {nm}"] = (dict(base, w=ww), fuzzy)
    variants["fuzzy match switched " + ("off" if fuzzy else "on")] = (base, not fuzzy)
    variants["S2m's own MMR picker (reference)"] = None
    res = {}
    for name, v in variants.items():
        if v is None:
            chosen = json.loads(Path(f"runs/v4/selections/S2m/{a.cohort}.json").read_text(encoding="utf-8"))
        else:
            chosen = {q["qa_id"]: U.pick(tables[q["qa_id"]], v[0], v[1]) for q in qs}
        res[name] = U.evaluate(qs, chosen, a.cohort)
    nodist = dict(base)
    chosen = {}
    for q in qs:
        ct = tables[q["qa_id"]]
        import numpy as np  # noqa: PLC0415
        from videoqa.v4.statedocs import z  # noqa: PLC0415

        sc = base["w"][0] * z(ct.visual) + base["w"][1] * z(ct.speech) + base["w"][2] * U.text_score(ct, fuzzy)
        idx = list(np.argsort(-sc, kind="stable")[:4])
        chosen[q["qa_id"]] = [float(ct.rep_time[i] if base["frame"] == "rep" else ct.times[i]) for i in idx]
    res["without one-frame-per-slide"] = U.evaluate(qs, chosen, a.cohort)
    md = [f"# Ablation of S6 on {a.cohort} (W12; development, descriptive)", "",
          f"S6's kept setting: `{grids.name_of(base)}`; frame text with fuzzy match: {fuzzy}. {len(qs)} questions.", "",
          "| Variant | hit@4 | S-src | state_hit@4 | hit@4 vs full S6 (95% interval) |", "|---|---|---|---|---|"]
    full = res["full S6"]
    for name, ev in res.items():
        d = metrics.paired_difference(ev["hit"], full["hit"], lec) if name != "full S6" else None
        md.append(f"| {name} | {metrics.rate(ev['hit'])} | {metrics.rate(ev['src'])} | {metrics.rate(ev['state'])} | "
                  + (f"{d['diff']:+.1f} ({d['lo']:+.1f}, {d['hi']:+.1f})" if d else "-") + " |")
    Path(f"reports/v4/ablation_{a.cohort}.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


def stage_oldsys(a) -> None:
    """W18. GPU. The frozen systems S1, S2m, R4 and R5 on a NEW cohort, built by the frozen pool code
    (scripts/v3_baseline_cycle.py:stage_pools) with its settings unchanged. Only the data entries are added here,
    at run time, and the output folder is runs/v4/pools_old (the frozen runs/v3_baseline is never written).
    Steps: (1) layout data/m3av2/<cohort>/ (qa.jsonl in the project format, transcripts, video links, features);
    (2) pools for hybrid (S1), hybrid_ahead_m3av (S2m), dense4ox (R4), vsi4x (R5; its times from
    runs/v4/r5/<cohort>.json); (3) chosen frames written to runs/v4/selections/<system>/<cohort>.json."""
    import json  # noqa: PLC0415
    import os  # noqa: PLC0415
    import shutil  # noqa: PLC0415
    import sys  # noqa: PLC0415
    import types  # noqa: PLC0415
    from pathlib import Path  # noqa: PLC0415

    from videoqa.v4 import io  # noqa: PLC0415

    if a.cohort in ("dev", "test", "train"):
        raise SystemExit("old cohorts already have the frozen pools")
    cohort = a.cohort
    root = Path("data/m3av2") / cohort
    (root / "videos").mkdir(parents=True, exist_ok=True)
    (root / "transcripts").mkdir(exist_ok=True)
    (root / "features").mkdir(exist_ok=True)
    qs = io.questions(cohort)
    rows = [{"qa_id": q["qa_id"], "video_id": q["lecture"], "question": q["question"],
             "gold_answer": q["options"][q["answer_index"]], "options": q["options"], "gold_option_index": q["answer_index"],
             "evidence_intervals_s": q["visible_spans"], "source_dataset": "M3AV", "source_split": cohort,
             "provenance_and_license": "CC BY-NC-SA 4.0 (M3AV v1.0); source videos keep their own rights",
             "evidence_type": "visual_support", "official_split": "train", "experiment_split": cohort, "is_synthetic": True}
            for q in qs]
    for lec in sorted({q["lecture"] for q in qs}):
        dst = root / "videos" / f"{lec}.mp4"
        if not dst.exists():
            os.link(io.video_path(cohort, lec), dst)
        (root / "transcripts" / f"{lec}.json").write_text(
            json.dumps([{"start": x, "end": y, "text": t} for x, y, t in io.transcript(cohort, lec)], ensure_ascii=False), encoding="utf-8")
        fd = root / "features" / f"{lec}.npz"
        if not fd.exists():
            shutil.copyfile(Path("data/m3av2/features") / f"{lec}.npz", fd)
    (root / "qa.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import v3_baseline_cycle as V  # noqa: PLC0415

    ds = f"m3av2_{cohort}"
    V.DATASETS[ds] = (str(root), cohort, None)
    V.FEATURES[ds] = str(root / "features")
    V.RUN = Path("runs/v4/pools_old")
    V.POOLS["vsi4x"] = dict(V.POOLS["vsi4x"], times_file=f"runs/v4/r5/{cohort}.json")
    for pool in ("hybrid", "hybrid_ahead_m3av", "dense4ox", "vsi4x"):
        print("pools", pool, flush=True)
        V.stage_pools(types.SimpleNamespace(dataset=ds, pool=pool))
    qo = io.text_embeddings([io.qo_text(q["question"], q["options"]) for q in qs], "mobileclip", f"{cohort}_qo")
    for system in ("S1", "S2m", "R4", "R5"):
        chosen = {q["qa_id"]: io.old_chosen_times(cohort, system, q["qa_id"], e) for q, e in zip(qs, qo, strict=True)}
        io.write_selection(system, cohort, chosen)
        print(system, "selections written", flush=True)


STAGES = {"oldsys": stage_oldsys, "repro": stage_repro, "ablate": stage_ablate, "audit": stage_audit, "s6": stage_s6, "widen": stage_widen, "s7": stage_s7, "pools": stage_pools,
          "train": stage_train, "s8": stage_s8, "qa": stage_qa, "report": stage_report, "freeze": stage_freeze}
GPU_STAGES = {"pools", "qa", "oldsys"}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("stage", choices=sorted(STAGES))
    p.add_argument("--cohort", choices=("train", "dev", "test", "train2", "dev2", "fresh"))
    p.add_argument("--tune", action="store_true")
    p.add_argument("--gpu-ok", default=None)
    p.add_argument("--model", default="qwen3vl4b", help="qa: answer model tag (videoqa.v4.qa.MODELS)")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--report", action="store_true")
    a = p.parse_args()

    from videoqa.v4.guard import force_cpu, require_gpu_ticket  # noqa: PLC0415

    if a.stage in GPU_STAGES:
        require_gpu_ticket(a.gpu_ok)
    else:
        force_cpu()
    if a.cohort in ("test", "fresh") and a.tune:
        raise SystemExit("tuning on a test cohort is forbidden (docs/v4/FOUNDATION.md, rules 3 and 4)")
    if a.cohort == "fresh":
        import sys  # noqa: PLC0415
        from pathlib import Path  # noqa: PLC0415

        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from v4_foundation import guard_fresh  # noqa: PLC0415

        guard_fresh(a.cohort)
    STAGES[a.stage](a)


if __name__ == "__main__":
    main()
