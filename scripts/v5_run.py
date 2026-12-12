"""CPU evaluation of frozen R7 and v5 train2 ablations."""

import argparse
import hashlib
import json
import os
import sys
from dataclasses import asdict, dataclass
from itertools import groupby, product
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np

from videoqa.v4 import baselines, io, labels, metrics, signals, statedocs
from videoqa.v4.features_plus import content_words
from videoqa.v4.states import load_states
from videoqa.v5 import align, builds, fusion, wordfix

EVAL = Path("runs/v5/eval")
FROZEN = Path("runs/v4/baselines/r7/dev2_zsum_1-1-1.json")
MAIN_TYPES = ("T1", "T2", "T3")
LAGS = (0, 2, 4, 8)
BETAS = (0.5, 1.0, 2.0)


@dataclass(frozen=True)
class Setting:
    keep: bool | None = None
    gate: tuple | None = None
    window: tuple | None = None
    beta: float | None = None
    frame: str = "own"


def fold(lecture):
    return int.from_bytes(hashlib.sha256(lecture.encode()).digest(), "big") % 5


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def b0(cohort):
    frozen = json.loads(FROZEN.read_text(encoding="utf-8"))
    actual = {}
    for q in sorted(io.questions(cohort), key=lambda q: q["lecture"]):
        idx = signals.lecture_index(cohort, q["lecture"])
        actual[q["qa_id"]] = baselines.r7_fusion(idx.docs, signals.question_signals(cohort, q, idx))
    mismatches = sum(actual.get(i) != frozen.get(i) for i in actual.keys() | frozen.keys())
    print(f"B0 mismatches: {mismatches}")
    return int(bool(mismatches))


def overlap_group(docs, q, states):
    source = labels.source_states(q, states)
    ocr = {w for d in docs if d.state_id in source for w in d.ocr_words}
    words = content_words(" ".join([q["question"], *q["options"]]))
    share = len(words & ocr) / max(1, len(words))
    if share == 0:
        return "none"
    if share <= 0.25:
        return "low"
    return "mid" if share <= 0.5 else "high"


def aligned_fields(cohort, q, idx, sig, windows, cosines, variants):
    if not idx.lines:
        return {key: sig["speech"] for key in variants}
    times = idx.times.astype(np.float64)
    spans = [(a, b) for a, b, _ in idx.lines]
    query = q["question"] + " " + " ".join(q["options"])
    qm = io.text_embeddings([query], "mpnet", f"queries_{cohort}")[0]
    relevance = idx.line_mpnet @ qm
    ts = signals._vsi().text_score(times, spans, relevance)
    lagged = {w: align.lagged_speech(ts, slices) for w, slices in windows.items()}
    fields = {}
    for w, beta in variants:
        fields[w, beta] = lagged[w]
    if cosines is not None:
        b0_score = sum(statedocs.z(sig[key]) for key in ("ocr_qo_each", "speech", "visual_qo_each"))
        # Match R7's preference for the later state on equal scores, before identity filtering.
        top = np.argsort(b0_score, kind="stable")[::-1][:12]
        for w, beta in variants:
            if beta is not None:
                fields[w, beta] = align.content_speech(times, spans, relevance, cosines, windows[w], lagged[w],
                                                        top, beta)
    return fields


def evaluate(cohort, settings, *, final=False):
    questions = [q for q in io.questions(cohort) if final or q.get("type", "T1") in MAIN_TYPES]
    if not questions:
        raise ValueError(f"no eligible questions on {cohort}")
    results = {name: {} for name in settings}
    meta = {}
    keep_values = {s.keep for s in settings.values() if s.keep is not None}
    variants = {(s.window, s.beta) for s in settings.values() if s.window is not None}
    vocab = wordfix.training_vocab() if keep_values else {}
    for lecture, group in groupby(sorted(questions, key=lambda q: q["lecture"]), key=lambda q: q["lecture"]):
        idx = signals.lecture_index(cohort, lecture)
        states = load_states(f"cache/v4/states/{lecture}.json")
        docs = {None: idx.docs}
        for keep in keep_values:
            docs[keep] = wordfix.repaired_docs(idx.docs, vocab, keep)
        windows = {w: align.speech_windows(idx.docs, idx.times, *w) for w in {w for w, _ in variants}}
        cosines = None
        if idx.lines and any(beta is not None for _, beta in variants):
            cosines = align.line_content(idx, docs[True])
        for q in group:
            i = q["qa_id"]
            meta[i] = {"lecture": lecture, "type": q.get("type", "T1")}
            if final:
                meta[i]["overlap"] = overlap_group(idx.docs, q, states)
            spans = io.spans(q)
            accepted = labels.accepted_states(q, states)
            sig = signals.question_signals(cohort, q, idx)
            sig.update(question=q["question"], options=q["options"])
            inputs = {None: sig}
            texts = statedocs.queries(q["question"], q["options"])["qo_each"]
            for keep in keep_values:
                inputs[keep] = dict(sig, ocr_qo_each=statedocs.ocr_bm25(docs[keep], texts))
            fields = aligned_fields(cohort, q, idx, sig, windows, cosines, variants) if variants else {}
            for name, setting in settings.items():
                signals_in = inputs[setting.keep]
                if setting.window is not None:
                    signals_in = dict(signals_in, speech=fields[setting.window, setting.beta])
                if setting.gate is None:
                    times = baselines.r7_fusion(docs[setting.keep], signals_in)
                else:
                    times = fusion.overlap_aware(docs[setting.keep], signals_in, *setting.gate)
                if setting.frame == "final":
                    times = builds.chain_final_times(states, times)
                results[name][i] = {"hit@4": int(metrics.interval_hit(times, spans)),
                                    "state_hit@4": int(metrics.state_hit(times, states, accepted))}
    return results, meta


def summary(rows, ids):
    return {metric: metrics.rate({i: rows[i][metric] for i in ids}) if ids else None
            for metric in ("hit@4", "state_hit@4")}


def compare(rows, baseline, meta, ids):
    return metrics.paired_difference({i: rows[i]["hit@4"] for i in ids},
                                     {i: baseline[i]["hit@4"] for i in ids},
                                     {i: meta[i]["lecture"] for i in ids})


def cv_candidates(variant):
    if variant == "M2":
        return {rule: Setting(True, frame=rule) for rule in ("own", "final")}
    if variant == "M1a":
        return {f"lb={lb}, la={la}": Setting(True, window=(lb, la)) for lb, la in product(LAGS, repeat=2)}
    if variant == "M1b":
        path = EVAL / "train2_M1a.json"
        if not path.exists():
            raise FileNotFoundError(f"run cv --variant M1a first: missing {path}")
        previous = json.loads(path.read_text(encoding="utf-8"))
        lb, la = previous["settings"][previous["best_setting"]]["window"]
        return {f"lb={lb}, la={la}, beta={b}": Setting(True, window=(lb, la), beta=b) for b in BETAS}
    keeps = (False, True) if "N1" in variant else (None,)
    gates = fusion.GRID_N2 if "N2" in variant else (None,)
    candidates = {}
    for keep, gate in product(keeps, gates):
        label = []
        if keep is not None:
            label.append(f"keep_original={keep}")
        if gate is not None:
            label.extend([f"tau={gate[0]}", f"alpha={gate[1]}"])
        candidates[", ".join(label)] = Setting(keep, gate)
    return candidates


def cv(cohort, variant):
    candidates = cv_candidates(variant)
    baselines_in = {"B0": Setting()}
    baseline = "B0"
    if variant in ("M1a", "M1b", "M2"):
        baseline = "N1"
        baselines_in[baseline] = Setting(True)
    results, meta = evaluate(cohort, {**baselines_in, **candidates})
    folds = {i: fold(q["lecture"]) for i, q in meta.items()}

    def best(ids):
        if not ids:
            raise ValueError("no training questions for setting selection")
        return max(candidates, key=lambda name: sum(results[name][i]["hit@4"] for i in ids))

    selected, held_out = {}, {}
    for k in range(5):
        selected[k] = name = best([i for i in meta if folds[i] != k])
        held_out.update({i: results[name][i] for i in meta if folds[i] == k})
    winner = best(meta)
    stats = compare(held_out, results[baseline], meta, meta)
    rates = {name: summary(rows, meta) for name, rows in results.items()}
    rates["cross-validation"] = summary(held_out, meta)
    write_json(EVAL / f"{cohort}_{variant}.json", {
        "settings": {name: asdict(s) if baseline == "N1" else [s.keep, s.gate] for name, s in candidates.items()},
        "per_question": results,
        "questions": meta, "folds": folds,
        "selected_by_fold": selected, "held_out": held_out, "rates_percent": rates,
        f"paired_vs_{baseline}": stats, "best_setting": winner,
    })
    print("| Setting | hit@4 (%) | state_hit@4 (%) |\n|---|---:|---:|")
    for name, r in rates.items():
        print(f"| {name} | {r['hit@4']:.1f} | {r['state_hit@4']:.1f} |")
    print(f"\nCV minus {baseline}: {difference(stats)}. Best on train2: {winner}.")


def difference(stats):
    return f"{stats['diff']:+.1f} pp (95% CI {stats['lo']:+.1f} to {stats['hi']:+.1f}, p={stats['p']:.4g})"


def final_settings(path):
    frozen = json.loads(path.read_text(encoding="utf-8"))
    for key in ("n1", "n2", "m1", "m2"):
        if key in ("m1", "m2") and key not in frozen:
            continue
        entry = frozen.get(key)
        if not isinstance(entry, dict) or "value" not in entry or type(entry.get("kept")) is not bool:
            raise ValueError(f"{path} requires {key}.value and a boolean {key}.kept")
    settings = {"B0": Setting()}
    if frozen["n1"]["kept"]:
        keep = frozen["n1"]["value"]
        if isinstance(keep, dict):
            keep = keep.get("keep_original")
        if type(keep) is not bool:
            raise ValueError("n1.value requires a boolean keep_original")
        settings["N1"] = Setting(keep)
    if frozen["n2"]["kept"]:
        gate = frozen["n2"]["value"]
        if isinstance(gate, dict):
            gate = [gate.get("tau"), gate.get("alpha")]
        if not isinstance(gate, list) or tuple(gate) not in fusion.GRID_N2:
            raise ValueError("n2.value requires a grid setting (tau, alpha)")
        settings["N2"] = Setting(gate=tuple(gate))
        if "N1" in settings:
            settings["N1N2"] = Setting(settings["N1"].keep, tuple(gate))
    m1 = frozen.get("m1", {})
    m2 = frozen.get("m2", {})
    if m1.get("kept") or m2.get("kept"):
        if settings.get("N1") != Setting(True):
            raise ValueError("kept M1/M2 requires N1 with keep_original=true")
        window, beta = None, None
        if m1.get("kept"):
            value = m1["value"]
            if not isinstance(value, dict) or value.get("lb") not in LAGS or value.get("la") not in LAGS:
                raise ValueError("m1.value requires lb and la from the M1a grid")
            window, beta = (value["lb"], value["la"]), value["beta"]
            if beta is not None and beta not in BETAS:
                raise ValueError("m1.value.beta requires null or a value from the M1b grid")
        frame = m2["value"] if m2.get("kept") else "own"
        if frame not in ("own", "final"):
            raise ValueError("m2.value requires own or final")
        settings["v5"] = Setting(True, settings["N2"].gate if "N2" in settings else None, window, beta, frame)
    return settings


def final(cohort):
    settings = final_settings(Path("docs/v5/settings.json"))
    results, meta = evaluate(cohort, settings, final=True)
    main = [i for i, q in meta.items() if q["type"] in MAIN_TYPES]
    groups = {"T1-T3": main}
    for kind in (*MAIN_TYPES, "T4"):
        groups[kind] = [i for i, q in meta.items() if q["type"] == kind]
    for group in ("none", "low", "mid", "high"):
        groups[group] = [i for i in main if meta[i]["overlap"] == group]
    report = [f"# {cohort} variant scores", "",
              "Overlap groups use source-state OCR on T1-T3. Differences are in hit@4 percentage points.", "",
              "| Variant | Group | Questions | hit@4 (%) | state_hit@4 (%) | Difference vs B0 |",
              "|---|---|---:|---:|---:|---|"]
    scores = {}
    for name, rows in results.items():
        scores[name] = {}
        for group, ids in groups.items():
            r = summary(rows, ids)
            diff = compare(rows, results["B0"], meta, ids) if ids and name != "B0" else None
            scores[name][group] = {**r, "n": len(ids), "paired_vs_B0": diff}
            report.append(f"| {name} | {group} | {len(ids)} | {r['hit@4'] if ids else '-'} | "
                          f"{r['state_hit@4'] if ids else '-'} | {difference(diff) if diff else '-'} |")
    records = {name: asdict(s) if name == "v5" else [s.keep, s.gate] for name, s in settings.items()}
    write_json(EVAL / f"{cohort}_final.json", {"settings": records, "questions": meta,
                                               "per_question": results, "scores": scores})
    path = Path(f"reports/v5/{cohort}_variants.md")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(report) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="command", required=True)
    for command, cohort in [("b0", "dev2"), ("cv", "train2"), ("final", "dev2")]:
        sub = subs.add_parser(command)
        sub.add_argument("--cohort", choices=[cohort], default=cohort)
        if command == "cv":
            sub.add_argument("--variant", required=True, choices=["N1", "N2", "N1N2", "M1a", "M1b", "M2"])
    args = parser.parse_args()
    if args.command == "b0":
        return b0(args.cohort)
    if args.command == "cv":
        cv(args.cohort, args.variant)
    else:
        final(args.cohort)


if __name__ == "__main__":
    sys.exit(main())
