"""Build the offline W21 dev2 form or ingest independent reviewer exports."""
import argparse
import hashlib
import json
import math
import shutil
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from tempfile import NamedTemporaryFile

ROOT = Path(__file__).resolve().parents[1]
ASSETS = Path(__file__).with_name("w21_assets")
FIELDS = ("multi_state", "one_slide", "key_ok", "text_only")


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def read(path):
    return json.loads(path.read_bytes())


def write(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
        try:
            f.write(content)
        except BaseException:
            f.close()
            tmp.unlink()
            raise
    try:
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def write_json(path, value):
    write(path, (json.dumps(value, indent=2, allow_nan=False) + "\n").encode())


def form(folder):
    packets = [{k: v for k, v in p.items() if k != "qa_id"}
               for p in read(folder / "packets.json")]
    write(folder / "packets.js", ("window.PACKETS = " + json.dumps(packets) + ";\n").encode())
    for name in ("review.html", "README.txt"):
        shutil.copyfile(ASSETS / name, folder / name)


def timestamp(value):
    if not isinstance(value, str):
        raise ValueError("missing timestamp")
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if parsed.utcoffset() is None:
        raise ValueError("timestamp needs a UTC offset")
    return parsed


def load_export(path, packets, primary):
    raw = path.read_bytes()
    data = json.loads(raw)
    name = data["pseudonym"]
    if name not in ("H1", "H2", "H3") or data["form_version"] != 2:
        raise ValueError(f"{path}: invalid pseudonym or form version")
    timestamp(data["exported_at"])
    answers = data["answers"]
    if not isinstance(answers, dict) or answers.keys() - packets.keys():
        raise ValueError(f"{path}: invalid or unknown question IDs")
    if primary and answers.keys() != packets.keys():
        raise ValueError(f"{path}: primary reviewer must complete all questions")
    for pid, a in answers.items():
        valid = {s["k"] for s in packets[pid]["states"]}
        ks = a["legible_states"]
        if (not isinstance(ks, list) or any(type(k) is not int or k not in valid for k in ks)
                or a["none_legible"] is not (not ks)):
            raise ValueError(f"{name} {pid}: invalid legible states")
        for field in FIELDS:
            choices = ("yes", "no", "unsure") if field == "key_ok" else ("yes", "no")
            if a[field] not in choices:
                raise ValueError(f"{name} {pid}: invalid or incomplete {field}")
        if timestamp(a["text_only_saved_at"]) < timestamp(a["saved_at"]):
            raise ValueError(f"{name} {pid}: transcript response predates picture assessment")
    return name, answers, raw


def rate(values):
    n = len(values)
    hits = sum(values)
    if not n:
        return dict(count=0, n=0, percent=None, wilson95_percent=None)
    p = hits / n
    z = 1.959963984540054
    scale = 1 + z*z/n
    center = (p + z*z/(2*n)) / scale
    delta = z * math.sqrt((p*(1-p) + z*z/(4*n))/n) / scale
    return dict(count=hits, n=n, percent=100*p,
                wilson95_percent=[100*max(0, center-delta), 100*min(1, center+delta)])


def kappa(pairs):
    n = len(pairs)
    if not n:
        return None
    left, right = (Counter(column) for column in zip(*pairs))
    chance = sum(count * right[key] for key, count in left.items())
    observed = n * sum(a == b for a, b in pairs)
    return (observed - chance) / (n*n - chance) if chance != n*n else None


def summarize(rows, names):
    resolved = [r["human"] for r in rows if r["human"] is not None]
    stats = {"questions": len(rows), "resolved": len(resolved)}
    stats["reviewer_agreement"] = rate([all(r["agreement"].values()) for r in rows])
    stats["mean_jaccard"] = sum(r["jaccard"] for r in rows)/len(rows) if rows else None
    for field in ("legible_states", *FIELDS):
        metric = rate([r["agreement"][field] for r in rows])
        if field in FIELDS:
            metric["cohens_kappa"] = kappa([tuple(r["votes"][name][field] for name in names)
                                             for r in rows])
        stats[field + "_agreement"] = metric
    for key, field, target in [
        ("human_automatic_disagreement", "automatic_agreement", False),
        ("needs_multiple_states", "multi_state", "yes"),
        ("answerable_from_text", "text_only", "yes"),
        ("bad_key", "key_ok", "no"),
    ]:
        stats[key] = rate([h[field] == target for h in resolved])
    complete = bool(rows) and len(rows) == len(resolved)
    stats["fix_labels_over_15_percent"] = (stats["human_automatic_disagreement"]["percent"] > 15
                                           if complete else None)
    stats["m5_at_least_10_percent"] = (stats["needs_multiple_states"]["percent"] >= 10
                                        if complete else None)
    return stats


def adjudicate(packets, labels, exports):
    names = [e[0] for e in exports[:2]]
    rows, disputed = [], []
    for pid, packet in packets.items():
        votes = {name: {f: answers[pid][f] for f in ("legible_states", *FIELDS)}
                 for name, answers, _ in exports if pid in answers}
        a, b = (votes[name] for name in names)
        left, right = set(a["legible_states"]), set(b["legible_states"])
        common = left & right
        agreement = {"legible_states": bool(common) or left == right, **{f: a[f] == b[f] for f in FIELDS}}
        jaccard = len(common)/len(left | right) if left or right else 1.0
        decided = a
        ks = common
        if not all(agreement.values()):
            disputed.append(pid)
            decided = None
            if len(exports) == 3:
                tie = votes.get(exports[2][0])
                if tie is None:
                    raise ValueError(f"tie-breaker missing disputed question {pid}")
                # per field: what the two reviewers agree on stands; the tie-breaker decides only the rest
                decided = {f: a[f] if agreement[f] else tie[f] for f in FIELDS}
                ks = common if agreement["legible_states"] else set(tie["legible_states"])
        human = None
        if decided is not None:
            ids = sorted(s["state_id"] for s in packet["states"] if s["k"] in ks)
            human = {f: decided[f] for f in FIELDS}
            human.update(legible_states=sorted(ks), state_ids=ids,
                         automatic_agreement=bool(set(ids) & set(labels[packet["qa_id"]]["accepted_states"])))
        rows.append(dict(pid=pid, type=packet["type"], votes=votes, agreement=agreement,
                         jaccard=jaccard, human=human))
    summary = {"overall": summarize(rows, names), "by_type": {
        t: summarize([r for r in rows if r["type"] == t], names)
        for t in sorted({r["type"] for r in rows})}}
    return {"primary_reviewers": names, "questions": rows, "summary": summary}, disputed


def ingest(folder, report_path, files, tiebreak=None, replace=False):
    packets = {p["pid"]: p for p in read(folder / "packets.json")}
    exports = [load_export(path, packets, True) for path in files]
    if tiebreak:
        exports.append(load_export(tiebreak, packets, False))
    if len(files) != 2 or len({e[0] for e in exports}) != len(exports):
        raise ValueError("reviewers must have distinct pseudonyms")
    report, disputed = adjudicate(packets, read(folder / "auto_labels.json"), exports)
    dest = folder / "answers"
    dest.mkdir(exist_ok=True)
    ledger = dest / "receipts.json"
    lock = dest / ".ingest.lock"
    with lock.open("x"):
        pass
    try:
        receipts = read(ledger) if ledger.exists() else {}
        def known(name, raw):                       # the same file again, e.g. when the tie-breaker arrives later
            return name in receipts and receipts[name][-1]["sha256"] == hashlib.sha256(raw).hexdigest()

        for name, _, raw in exports:
            if name in receipts and not known(name, raw) and not replace:
                raise ValueError(f"{name} already received (use --replace)")
        for name, _, raw in exports:
            if known(name, raw):
                continue
            digest = hashlib.sha256(raw).hexdigest()
            filename = f"{name}_{digest}.json"
            write(dest / filename, raw)
            receipts.setdefault(name, []).append(dict(file=filename, sha256=digest, received_at=utc_now()))
        write_json(folder / "disagreements.json", disputed)
        write_json(report_path, report)
        write_json(ledger, receipts)
    finally:
        lock.unlink()
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("form")
    sub = commands.add_parser("ingest")
    sub.add_argument("--files", nargs=2, required=True, type=Path)
    sub.add_argument("--tiebreak", type=Path)
    sub.add_argument("--replace", action="store_true")
    args = parser.parse_args()
    folder = ROOT / "runs/v4/review/dev2_v2"            # version 2 (stratified, 2026-12-05)
    try:
        if args.command == "form":
            form(folder)
        else:
            result = ingest(folder, ROOT / "reports/v4/human_evidence_dev2.json",
                            args.files, args.tiebreak, args.replace)
            print(json.dumps(result["summary"], indent=2))
    except (OSError, KeyError, TypeError, ValueError) as exc:
        parser.exit(1, f"W21: {exc}\n")


if __name__ == "__main__":
    main()
