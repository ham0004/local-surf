"""W21 review packets, version 2 (data-quality meeting of 2026-12-05, docs/v5/research_log.md steps 15 and 17).

Stratified by question type: 30 T1, 30 T2, 25 T3, 15 T4 from dev2. Within a type, questions go in sha256(qa_id) order, taking
not-guessable (guess_hits <= 1) and guessable ones in turn, so about half are not guessable where the type allows it. The
cleaning flags of step 15 (picture-in-picture, said aloud) are kept in auto_labels.json, never shown to reviewers.
Writes runs/v4/review/dev2_v2/ with the same files as version 1. CPU only.
"""

from __future__ import annotations

import collections
import hashlib
import json
import os
import sys
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from v4_foundation import _review_sheets  # noqa: E402
from videoqa.v4 import io, labels, states  # noqa: E402

QUOTA = {"T1": 30, "T2": 30, "T3": 25, "T4": 15}
OUT = ROOT / "runs/v4/review/dev2_v2"


def draw(questions: list[dict], quota: dict = QUOTA) -> list[dict]:
    """Deterministic stratified draw; see the module docstring."""
    out = []
    for t, n in quota.items():
        qs = sorted((q for q in questions if q.get("type", "T1") == t), key=lambda q: hashlib.sha256(q["qa_id"].encode()).hexdigest())
        easy = [q for q in qs if (q.get("guess_hits") or 0) >= 2]
        hard = [q for q in qs if (q.get("guess_hits") or 0) <= 1]
        pick = []
        while len(pick) < n and (easy or hard):
            for pool in (hard, easy):
                if pool and len(pick) < n:
                    pick.append(pool.pop(0))
        out += pick
    return sorted(out, key=lambda q: hashlib.sha256(q["qa_id"].encode()).hexdigest())


def main():
    if (OUT / "packets.json").exists():
        raise SystemExit(f"{OUT / 'packets.json'} exists")
    flags = json.loads((ROOT / "runs/v5/clean_flags_dev2.json").read_text(encoding="utf-8"))
    chosen = draw(io.questions("dev2"))
    (OUT / "sheets").mkdir(parents=True, exist_ok=True)
    cache, packets, auto = {}, [], {}
    for i, q in enumerate(chosen, 1):
        lec = q["lecture"]
        if lec not in cache:
            ordered = sorted(states.load_states(str(ROOT / f"cache/v4/states/{lec}.json")), key=lambda s: s.start)
            cache[lec] = ordered, _review_sheets(OUT, lec, ordered), io.transcript("dev2", lec)
        ordered, paths, lines = cache[lec]
        a, b = q["source_segment"]
        packets.append(dict(pid=f"P{i:03d}", qa_id=q["qa_id"], lecture=lec, type=q["type"], question=q["question"], options=q["options"],
                            key_index=q["answer_index"], sheets=paths,
                            states=[dict(k=k, state_id=s.id, start=s.start, end=s.end, rep_time=s.rep_time) for k, s in enumerate(ordered, 1)],
                            transcript_excerpt=[x for x in lines if x[0] < b and a < x[1]]))
        auto[q["qa_id"]] = dict(accepted_states=sorted(labels.accepted_states(q, ordered)), source_states=sorted(labels.source_states(q, ordered)),
                                guess_hits=q.get("guess_hits"), flags=flags.get(q["qa_id"]))
    (OUT / "auto_labels.json").write_text(json.dumps(auto, indent=2), encoding="utf-8")
    (OUT / "packets.json").write_text(json.dumps(packets, indent=2, ensure_ascii=False), encoding="utf-8")
    c = collections.Counter(q["type"] for q in chosen)
    print(len(chosen), "questions", dict(c), "lectures", len(cache), "not guessable", sum((q.get("guess_hits") or 0) <= 1 for q in chosen))


if __name__ == "__main__":
    main()
