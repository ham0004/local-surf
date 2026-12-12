"""Task F3: cut a lecture video into visual states (one slide build as shown), without looking at any question.

SKELETON. The method runs on the CPU from the dense features (<features_dir>/<lecture>.npz with `times` (N,) in
seconds on a 2 s grid and `emb` (N, 512) unit-norm MobileCLIP-S2 image embeddings; made by scripts/v3_features.py).
Never read M3AV's ocr/ annotations here for dev or fresh lectures (FOUNDATION rule 5).
"""

from __future__ import annotations

import bisect
import dataclasses
import json
from pathlib import Path

import numpy as np

MIN_STATE_S = 4.0      # shorter runs are transitions and join the next state
REP_MARGIN_S = 2.0     # representative frame: last grid time at least this long before the state ends
MIN_SLIDE_WORDS = 8    # fewer distinct OCR words: kind "other" (speaker, demo, clip)


@dataclasses.dataclass
class State:
    id: int                       # order in the lecture, from 0
    start: float                  # seconds
    end: float
    rep_time: float               # representative frame (most complete view)
    mid_time: float               # middle frame (second OCR view)
    identity: int = -1            # slide identity; states with the same number show the same slide (after OCR)
    build_prev: int | None = None # id of the state this one extends (build chain), else None
    kind: str = "slide"           # "slide" or "other"
    n_words: int = 0              # distinct OCR words on the representative frame


def change_scores(emb: np.ndarray) -> np.ndarray:
    """(N-1,) array: 1 - cosine similarity between neighbouring grid embeddings (emb rows are unit-norm)."""
    emb = np.asarray(emb, dtype=np.float32)
    if len(emb) < 2:
        return np.zeros(0, dtype=np.float32)
    return 1.0 - np.sum(emb[1:] * emb[:-1], axis=1)


def _grid_step(times: np.ndarray) -> float:
    return float(np.median(np.diff(times))) if len(times) > 1 else 2.0


def segment(times: np.ndarray, emb: np.ndarray, tau_b: float) -> list[State]:
    """Boundaries where change_scores > tau_b; then merge runs shorter than MIN_STATE_S into the following state
    (into the previous one at the end of the video). Fill start, end, rep_time, mid_time. A state's end is the
    next state's start; the first starts at times[0], the last ends at times[-1] + grid step.
    rep_time: the largest grid time <= end - REP_MARGIN_S that is >= start (else the state's first grid time).
    """
    times = np.asarray(times, dtype=np.float64)
    n = len(times)
    if n == 0:
        return []
    step = _grid_step(times)
    cut = np.where(change_scores(emb) > tau_b)[0] + 1             # index where a new run starts
    starts = [0] + [int(i) for i in cut]
    runs = [[s, e] for s, e in zip(starts, starts[1:] + [n])]   # grid index ranges [s, e)
    # merge short runs (duration = frames * step) into the next run; a short last run joins the previous one
    merged: list[list[int]] = []
    carry = None
    for s, e in runs:
        if carry is not None:
            s = carry
            carry = None
        if (e - s) * step < MIN_STATE_S:
            carry = s
            continue
        merged.append([s, e])
    if carry is not None:
        if merged:
            merged[-1][1] = n
        else:
            merged.append([carry, n])
    out = []
    # A slide changes somewhere between grid frames s-1 and s; stamping the change at frame s puts every boundary
    # on average half a grid step (and up to a full step) late. The boundary is therefore the midpoint of the two
    # frames (W06, 2026-11-21: with the late stamp, the median offset to M3AV's annotated boundaries was +1.5 s).
    def cut_time(i: int) -> float:
        return float((times[i - 1] + times[i]) / 2)

    for k, (s, e) in enumerate(merged):
        start = float(times[0]) if s == 0 else cut_time(s)
        end = cut_time(e) if e < n else float(times[-1] + step)
        grid = times[s:e]
        ok = grid[grid <= end - REP_MARGIN_S]
        rep = float(ok[-1]) if len(ok) else float(grid[0])
        mid = float(grid[int(np.argmin(np.abs(grid - (start + end) / 2)))])
        out.append(State(k, start, end, rep, mid))
    return out


def refine_boundaries(states: list[State], video_path: str, step_s: float = 0.5) -> list[State]:
    """Optional. For each boundary, decode frames between the two grid points every step_s (PyAV, as
    videoqa.frames does) and move the boundary to the largest perceptual-hash jump. CPU; skip if decoding fails.
    Not used unless W06 shows boundary errors of more than one grid step matter (they are within the 1 s hit
    tolerance plus one 2 s grid step)."""
    raise NotImplementedError("v4 optional: refine_boundaries")


class _UnionFind:
    def __init__(self, n: int) -> None:
        self.p = list(range(n))

    def find(self, i: int) -> int:
        while self.p[i] != i:
            self.p[i] = self.p[self.p[i]]
            i = self.p[i]
        return i

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[max(ra, rb)] = min(ra, rb)


def _jaccard(a: set, b: set) -> float:
    return len(a & b) / len(a | b) if (a or b) else 0.0


def link_identities(states: list[State], mean_emb: np.ndarray, words: list[set[str]],
                    tau_id: float = 0.93, jaccard_id: float = 0.8) -> list[State]:
    """After OCR. Same slide identity when the states' mean embeddings have cosine >= tau_id AND their OCR word
    sets have Jaccard >= jaccard_id (both conditions; either alone links different slides with a common layout).
    Union-find over all pairs; number identities by first appearance. Thresholds are tuned on train lectures.
    States without OCR words link on the embedding alone only with cosine >= 0.98 (near-identical pictures)."""
    n = len(states)
    m = np.asarray(mean_emb, dtype=np.float32)
    m = m / (np.linalg.norm(m, axis=1, keepdims=True) + 1e-8)
    sim = m @ m.T
    uf = _UnionFind(n)
    for i in range(n):
        for j in range(i + 1, n):
            if words[i] and words[j]:
                if sim[i, j] >= tau_id and _jaccard(words[i], words[j]) >= jaccard_id:
                    uf.union(i, j)
            elif not words[i] and not words[j] and sim[i, j] >= 0.98:
                uf.union(i, j)
    ids: dict[int, int] = {}
    for i, s in enumerate(states):
        r = uf.find(i)
        ids.setdefault(r, len(ids))
        s.identity = ids[r]
    return states


def mark_builds(states: list[State], words: list[set[str]], containment: float = 0.9) -> list[State]:
    """Build chain: for neighbours a -> b, if |words[a] & words[b]| / |words[a]| >= containment and b has more
    words, set b.build_prev = a.id. Also set kind = "other" when n_words < MIN_SLIDE_WORDS.
    A build continues the slide, so b also takes a's identity."""
    for s, w in zip(states, words, strict=True):
        s.n_words = len(w)
        s.kind = "slide" if len(w) >= MIN_SLIDE_WORDS else "other"
        s.build_prev = None
    for k in range(1, len(states)):
        a, b = words[k - 1], words[k]
        if a and len(b) > len(a) and len(a & b) / len(a) >= containment:
            states[k].build_prev = states[k - 1].id
    return states


def boundary_f1(pred: list[float], gold: list[float], tol_s: float = 2.0) -> dict:
    """Precision, recall and F1 of predicted boundaries against M3AV's annotated segment starts on TRAIN lectures
    (one-to-one matching within tol_s, closest pairs first). Used only to choose tau_b (FOUNDATION F3).
    Returns {"p", "r", "f1", "tp", "n_pred", "n_gold"}."""
    pairs = sorted((abs(p - g), i, j) for i, p in enumerate(pred) for j, g in enumerate(gold) if abs(p - g) <= tol_s)
    used_p, used_g, tp = set(), set(), 0
    for _, i, j in pairs:
        if i not in used_p and j not in used_g:
            used_p.add(i)
            used_g.add(j)
            tp += 1
    p = tp / len(pred) if pred else 0.0
    r = tp / len(gold) if gold else 0.0
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    return {"p": p, "r": r, "f1": f1, "tp": tp, "n_pred": len(pred), "n_gold": len(gold)}


def save_states(states: list[State], path: str, lecture: str = "", tau_b: float | None = None) -> None:
    """Write cache/v4/states/<lecture>.json: {"lecture", "tau_b", "states": [State as dict]}."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps({"lecture": lecture, "tau_b": tau_b, "states": [dataclasses.asdict(s) for s in states]}),
                 encoding="utf-8")


def load_states(path: str) -> list[State]:
    return [State(**d) for d in json.loads(Path(path).read_text(encoding="utf-8"))["states"]]


def state_of_time(states: list[State], t: float) -> int:
    """Index of the state whose [start, end) contains t (clamped to the first or last state)."""
    starts = [s.start for s in states]
    i = bisect.bisect_right(starts, t) - 1
    return min(max(i, 0), len(states) - 1)
