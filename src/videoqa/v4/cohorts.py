"""Task F1: split the 601 unused official-train M3AV lectures into fresh / dev2 / train2 by a fixed hash.

SKELETON. CPU only. Reads only lecture ids (data/m3av_raw/set_split.json and the old question files); it must not
open any video, slide or transcript.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json

SALT = "m3av2:"                                  # hash key = sha256(SALT + lecture id)
RATIO = {"fresh": 200, "dev2": 100, "train2": 301}   # target counts over all sources (601 lectures)
SOURCES = ("CHI", "NIH", "Ubi", "IPP", "MLS")    # the id prefix; the split is stratified by it
EXPECTED_UNUSED = 601


@dataclasses.dataclass(frozen=True)
class Cohorts:
    fresh: tuple[str, ...]     # held out; opened once (FOUNDATION section 6)
    dev2: tuple[str, ...]      # new development lectures
    train2: tuple[str, ...]    # extra training lectures
    sha256: str                # hash of the canonical JSON of the three lists


def _key(lecture: str) -> str:
    return hashlib.sha256((SALT + lecture).encode("utf-8")).hexdigest()


def _canonical(fresh, dev2, train2) -> str:
    return json.dumps({"fresh": sorted(fresh), "dev2": sorted(dev2), "train2": sorted(train2)}, sort_keys=True)


def make(fresh, dev2, train2) -> Cohorts:
    f, d, t = tuple(sorted(fresh)), tuple(sorted(dev2)), tuple(sorted(train2))
    return Cohorts(f, d, t, hashlib.sha256(_canonical(f, d, t).encode("utf-8")).hexdigest())


def unused_train_lectures(set_split: dict[str, str], old_cohorts: dict[str, set[str]], expected: int | None = EXPECTED_UNUSED) -> list[str]:
    """Official-train lecture ids that the old study never tried.

    set_split: {lecture id: "train" | "dev" | "test"} (data/m3av_raw/set_split.json).
    old_cohorts: lecture ids of the old study per split. For train use the ATTRITION file (300 lectures that were
    tried), not the 297 with kept questions: a lecture that was tried is not unused.
    Returns the sorted ids. Expected length on 17 Nov 2026: 601. Fail loudly if it is not (expected=None skips).
    """
    used = set().union(*old_cohorts.values()) if old_cohorts else set()
    out = sorted(k for k, v in set_split.items() if v == "train" and k not in used)
    if expected is not None and len(out) != expected:
        raise ValueError(f"expected {expected} unused train lectures, found {len(out)}")
    return out


def split(unused: list[str]) -> Cohorts:
    """Stratified hash split.

    For each source prefix: sort its lectures by sha256(SALT + id) hex; give the first share to fresh, the next to
    dev2, the rest to train2, where the shares are RATIO scaled to the source's size (round fresh and dev2 half up;
    train2 takes the remainder). Deterministic: same input, same output, on any machine.
    """
    total = sum(RATIO.values())
    by_src: dict[str, list[str]] = {}
    for lec in set(unused):
        by_src.setdefault(lec.split("-")[0], []).append(lec)
    fresh, dev2, train2 = [], [], []
    for src in sorted(by_src):
        lst = sorted(by_src[src], key=_key)
        n = len(lst)
        nf = int(n * RATIO["fresh"] / total + 0.5)
        nd = int(n * RATIO["dev2"] / total + 0.5)
        if n >= 3:                       # every source in every cohort when it has at least three lectures
            nf, nd = max(nf, 1), max(nd, 1)
        nf, nd = min(nf, n), min(nd, max(n - nf, 0))
        fresh += lst[:nf]
        dev2 += lst[nf:nf + nd]
        train2 += lst[nf + nd:]
    return make(fresh, dev2, train2)


def check_disjoint(c: Cohorts, old_cohorts: dict[str, set[str]]) -> None:
    """Raise ValueError if any lecture is in two new cohorts or in any old cohort (train tried, dev, test)."""
    f, d, t = set(c.fresh), set(c.dev2), set(c.train2)
    if f & d or f & t or d & t:
        raise ValueError("a lecture is in two new cohorts")
    old = set().union(*old_cohorts.values()) if old_cohorts else set()
    if (f | d | t) & old:
        raise ValueError(f"new cohorts overlap the old study: {sorted((f | d | t) & old)[:5]}")


def move_shared_speakers(c: Cohorts, speaker_of: dict[str, str] | None, training: set[str]) -> Cohorts:
    """Optional speaker rule (FOUNDATION F1, known limit).

    If speaker_of is given: every fresh or dev2 lecture whose speaker also appears in `training` (old train +
    train2) moves to train2. Apply BEFORE any question is generated and record the moved ids. If speaker_of is
    None, return c unchanged; the reports must then state that speaker separation is unverified.
    """
    if speaker_of is None:
        return c
    train_speakers = {speaker_of[x] for x in set(training) | set(c.train2) if x in speaker_of}
    moved = {x for x in c.fresh + c.dev2 if speaker_of.get(x) in train_speakers}
    return make([x for x in c.fresh if x not in moved], [x for x in c.dev2 if x not in moved], list(c.train2) + sorted(moved))


def to_json(c: Cohorts) -> dict:
    return {"fresh": list(c.fresh), "dev2": list(c.dev2), "train2": list(c.train2), "sha256": c.sha256}
