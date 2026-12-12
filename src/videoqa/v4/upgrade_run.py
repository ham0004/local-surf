"""The upgrade's systems on a cohort: S6 (fused picker on S2m's pools), S7 / S7-nh (wider candidates), the
ablation of S6 and the audits D1-D4. Implemented in W11-W13. Times only; nothing is decoded here.

Frame-text score of a candidate = the text rule kept for baseline R6 on development data: OCR BM25 of
"question + option k" (best over k), plus the option trigram containment when R6's kept setting uses it.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from . import baselines, candtable, grids, hedge, io, labels, metrics, picker, signals
from .statedocs import top_distinct, z

MERGE_GAP_S, MAX_CAND, OCR_TOP = 4.0, 96, 10


def old_pool_light(split: str, system: str, qa_id: str):
    """(times, emb (n, 512), paths) of an old pool without loading its images."""
    d = io._pool_dir(split, system) / qa_id.replace(":", "_").replace("/", "_")
    meta = json.loads((d / "pool.json").read_text(encoding="utf-8"))
    e = np.load(d / "emb.npz")
    cs = meta["candidates"]
    emb = np.stack([e[f"{c['id']}|emb"] for c in cs]).astype(np.float32) if cs else np.zeros((0, 512), np.float32)
    return [c["time_s"] for c in cs], emb, [tuple(c["paths"]) for c in cs]


def text_score(ct, use_fuzzy: bool) -> np.ndarray:
    return z(ct.ocr) + z(ct.ocr_fuzzy) if use_fuzzy else ct.ocr


def pick(ct, setting: dict, use_fuzzy: bool, k: int = 4) -> list[float]:
    """One S6 setting on one candidate table; returns the frame times to show."""
    w = setting["w"]
    v, s, o = ct.visual, ct.speech, text_score(ct, use_fuzzy)
    if setting["picker"] == "top":
        idx = picker.greedy_distinct(w[0] * z(v) + w[1] * z(s) + w[2] * z(o), ct.identity, k)
    else:
        orders = {"visual": list(np.argsort(-v, kind="stable")), "speech": list(np.argsort(-s, kind="stable")),
                  "ocr": list(np.argsort(-o, kind="stable"))}
        orders["fused"] = list(np.argsort(-(w[0] * z(v) + w[1] * z(s) + w[2] * z(o)), kind="stable"))
        if setting["picker"] == "rrf":
            r = hedge.rrf([orders["visual"], orders["speech"], orders["ocr"]])
            sc = np.array([r.get(i, 0.0) for i in range(len(v))])
            idx = picker.greedy_distinct(sc, ct.identity, k)
        else:
            idx = hedge.round_robin([orders[x] for x in setting["slots"]], ct.identity, k)
    return [float(ct.rep_time[i] if setting["frame"] == "rep" else ct.times[i]) for i in idx]


def s2m_tables(cohort: str, qs: list[dict], sig: dict, system: str = "S2m") -> dict:
    out = {}
    for q in qs:
        times, emb, paths = old_pool_light(cohort, system, q["qa_id"])
        idx = signals.lecture_index(cohort, q["lecture"])
        out[q["qa_id"]] = candtable.build(cohort, q, idx, sig[q["qa_id"]], times, emb,
                                          [("speech" if "A" in p else "",) + (("picture",) if "B" in p else ()) for p in paths])
    return out


def wide_tables(cohort: str, qs: list[dict], sig: dict, r5: dict, with_head: bool = True) -> dict:
    """S7 pools: S2m's candidates (or, for S7-nh, S1's picture-path candidates only), then alternately R5's ranked
    times and the representative times of the OCR_TOP best OCR-matched states, merged when in the same state and
    within MERGE_GAP_S, capped at MAX_CAND."""
    out = {}
    for q in qs:
        idx = signals.lecture_index(cohort, q["lecture"])
        g = sig[q["qa_id"]]
        if with_head is None:                     # "S7-lite": R5 and frame-text routes only, no old-pipeline pool
            t0, e0, p0, keep = [], np.zeros((0, 512), np.float32), [], []
        elif with_head:
            t0, e0, p0 = old_pool_light(cohort, "S2m", q["qa_id"])
            keep = list(range(len(t0)))
        else:
            t0, e0, p0 = old_pool_light(cohort, "S1", q["qa_id"])
            keep = [i for i, p in enumerate(p0) if "B" in p]
        times = [t0[i] for i in keep]
        embs = [e0[i] for i in keep]
        srcs = [("speech",) * ("A" in p0[i]) + ("picture",) * ("B" in p0[i]) for i in keep]
        st_of = candtable.build(cohort, q, idx, g, times, np.stack(embs) if embs else None).state.tolist() if times else []
        ocr_order = top_distinct(idx.docs, g["ocr_qo_each"], OCR_TOP)
        r5t = list(r5[q["qa_id"]])
        ocrt = [idx.docs[i].rep_time for i in ocr_order]
        alt = []
        for a, b in zip(r5t + [None] * max(0, len(ocrt) - len(r5t)), ocrt + [None] * max(0, len(r5t) - len(ocrt))):
            if a is not None:
                alt.append((a, "r5"))
            if b is not None:
                alt.append((b, "ocr"))
        from .states import state_of_time  # noqa: PLC0415

        docs_states = [type("S", (), {"start": d.start})() for d in idx.docs]
        for t, src in alt:
            if len(times) >= MAX_CAND:
                break
            s = state_of_time(docs_states, t)
            hit = next((j for j, (tt, ss) in enumerate(zip(times, st_of)) if ss == s and abs(tt - t) < MERGE_GAP_S), None)
            if hit is not None:
                if src not in srcs[hit]:
                    srcs[hit] = srcs[hit] + (src,)
                continue
            times.append(float(t))
            gi = int(np.argmin(np.abs(idx.times - t)))
            embs.append(idx.emb[gi])
            srcs.append((src,))
            st_of.append(s)
        out[q["qa_id"]] = candtable.build(cohort, q, idx, g, times, np.stack(embs) if embs else None, srcs)
    return out


def evaluate(qs: list[dict], chosen: dict, cohort: str) -> dict:
    from .states import load_states  # noqa: PLC0415

    h, hs, sh = {}, {}, {}
    cache = {}
    for q in qs:
        t = chosen[q["qa_id"]]
        if q["lecture"] not in cache:
            cache[q["lecture"]] = load_states(f"cache/v4/states/{q['lecture']}.json")
        st = cache[q["lecture"]]
        h[q["qa_id"]] = int(metrics.interval_hit(t, io.spans(q)))
        hs[q["qa_id"]] = int(metrics.interval_hit(t, io.spans(q, strict=True)))
        sh[q["qa_id"]] = int(metrics.state_hit(t, st, labels.accepted_states(q, st)))
    return {"hit": h, "src": hs, "state": sh}


def candidate_recall(qs: list[dict], tables: dict) -> float:
    return metrics.rate({q["qa_id"]: int(metrics.interval_hit(list(tables[q["qa_id"]].times), io.spans(q))) for q in qs})


def loss_counts(qs: list[dict], tables: dict, chosen: dict) -> dict:
    c = {"hit": 0, "selection": 0, "candidate": 0}
    for q in qs:
        c[metrics.loss_table(list(tables[q["qa_id"]].times), chosen[q["qa_id"]], io.spans(q))] += 1
    return {k: round(100 * v / len(qs), 1) for k, v in c.items()}


def route_top4(qs: list[dict], sig: dict, cohort: str, use_fuzzy: bool, r7_setting: dict) -> dict:
    """D4: the four frames each route shows on its own over ALL states (one per slide identity)."""
    out = {"ocr": {}, "speech": {}, "visual": {}, "fused (R7)": {}}
    for q in qs:
        idx = signals.lecture_index(cohort, q["lecture"])
        g = sig[q["qa_id"]]
        ocr = z(g["ocr_qo_each"]) + z(g["ocr_fuzzy"]) if use_fuzzy else g["ocr_qo_each"]
        for name, sc in (("ocr", ocr), ("speech", g["speech"]), ("visual", g["visual_qo_each"])):
            out[name][q["qa_id"]] = [idx.docs[i].rep_time for i in top_distinct(idx.docs, sc, 4)]
        out["fused (R7)"][q["qa_id"]] = baselines.r7_fusion(idx.docs, g, tuple(r7_setting["w"]), r7_setting["fusion"])
    return out


# --------------------------------------------------------------------------------------------------- S8 (W19)
def pool_data(cohort: str, qs: list[dict], r5: dict) -> list[dict]:
    """S7-lite pools with picker features and label weights for each question (training or evaluation)."""
    from . import features_plus as FP  # noqa: PLC0415
    from .fuzzy import genericness  # noqa: PLC0415

    sig = {q["qa_id"]: signals.question_signals(cohort, q) for q in qs}
    tables = wide_tables(cohort, qs, sig, r5, with_head=None)
    gen_cache, out = {}, []
    for q in qs:
        idx = signals.lecture_index(cohort, q["lecture"])
        if q["lecture"] not in gen_cache:
            gen_cache[q["lecture"]] = genericness([set(d.ocr_words) for d in idx.docs])
        ct = tables[q["qa_id"]]
        X = FP.candidate_features(ct, idx.docs, q["question"], gen_cache[q["lecture"]], float(idx.times[-1]))
        src = io.spans(q, strict=True)
        rep = [x for x in io.spans(q) if x not in src]
        w = picker.labels_for(ct.times, src, rep)
        out.append({"qa_id": q["qa_id"], "lecture": q["lecture"], "X": X, "w": w, "ct": ct, "q": q})
    return out


def s8_select(model, d: dict, cols: list[int], select: str, calib=None, k: int = 4) -> list[float]:
    ct = d["ct"]
    sc = model.score(d["X"][:, cols])
    if select == "top":
        idx = picker.greedy_distinct(sc, ct.identity, k)
    else:
        a, b = calib
        p = 1 / (1 + np.exp(-(a * sc + b)))
        routes = np.array([0 if "ocr" in s_ else 1 for s_ in ct.sources])
        idx = hedge.greedy_any(p, ct.identity, routes, rho=0.5, k=k)
    return [float(ct.rep_time[i]) for i in idx]
