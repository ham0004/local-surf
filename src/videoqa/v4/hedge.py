"""Upgrade U9: hedged selection. SKELETON. CPU.

The idea. hit@4 asks whether AT LEAST ONE of four frames is right. The best set for that is not always the four
highest fused scores: if the fused score is wrong, all four are wrong together. The routes (frame text, speech,
picture) fail on different questions (audit D4 measures how often), so giving each route a slot is insurance.
The old study never tried this; its set term rewarded option decisiveness and showed no effect.

Three pickers of increasing strength; each is one development setting, kept only if it wins on dev:
  round_robin   training-free, rank-based
  rrf           training-free, rank fusion instead of z-sum
  greedy_any    needs calibrated probabilities (system S8)
"""

from __future__ import annotations

import numpy as np


def rrf(rankings: list[list[int]], k0: int = 60) -> dict[int, float]:
    """Reciprocal-rank fusion: score(i) = sum over rankings of 1 / (k0 + rank of i), rank from 1. Items missing
    from a ranking add nothing. (videoqa.retrieval.rrf_fuse does the same for strings.)"""
    out: dict[int, float] = {}
    for r in rankings:
        for pos, i in enumerate(r, start=1):
            out[i] = out.get(i, 0.0) + 1.0 / (k0 + pos)
    return out


def _ident(identity: np.ndarray, i: int):
    v = int(identity[i])
    return v if v >= 0 else ("u", i)


def round_robin(route_orders: list[list[int]], identity: np.ndarray, k: int = 4) -> list[int]:
    """Slot j takes the best not-yet-used candidate of route j mod len(route_orders) whose slide identity is not
    yet chosen. route_orders: candidate indices best first, one list per route, in slot order (for example
    [fused, ocr, speech, visual] or [fused, fused, ocr, speech]). A route with nothing left is skipped. Returns
    up to k indices in slot order."""
    chosen, seen = [], set()
    pos = [0] * len(route_orders)
    j, idle = 0, 0
    while len(chosen) < k and idle < len(route_orders):
        r = j % len(route_orders)
        order = route_orders[r]
        took = False
        while pos[r] < len(order):
            i = order[pos[r]]
            pos[r] += 1
            if i in chosen or _ident(identity, i) in seen:
                continue
            chosen.append(i)
            seen.add(_ident(identity, i))
            took = True
            break
        idle = 0 if took else idle + 1
        j += 1
    return chosen


def calibrate(scores: np.ndarray, hits: np.ndarray) -> tuple[float, float]:
    """Platt scaling on TRAINING pools only: fit a, b so that sigmoid(a * score + b) is the chance that a
    candidate is inside the labelled interval. Returns (a, b). Plain gradient descent on the log loss."""
    x, y = np.asarray(scores, float), np.asarray(hits, float)
    a, b = 1.0, 0.0
    for _ in range(2000):
        p = 1 / (1 + np.exp(-(a * x + b)))
        ga, gb = np.mean((p - y) * x), np.mean(p - y)
        a, b = a - 0.5 * ga, b - 0.5 * gb
    return float(a), float(b)


def greedy_any(p: np.ndarray, identity: np.ndarray, route: np.ndarray, rho: float = 0.5, k: int = 4) -> list[int]:
    """Greedy choice that maximises the estimated chance that at least one chosen candidate is right.

    p: calibrated probability per candidate. route: index of the route that ranks the candidate best (so
    candidates of one route are treated as partly redundant). Start with the highest p. Then repeatedly add the
    candidate i (new slide identity) with the largest  miss_now * p_i * (1 - rho * [route_i already chosen]),
    where miss_now = product over chosen j of (1 - p_j). rho = 0 is plain top-k by p; rho is one of the
    development settings (0, 0.5)."""
    p = np.asarray(p, float)
    chosen, seen, routes = [], set(), set()
    miss = 1.0
    while len(chosen) < k:
        best, val = None, -1.0
        for i in range(len(p)):
            if i in chosen or _ident(identity, i) in seen:
                continue
            g = miss * p[i] * (1 - rho * (int(route[i]) in routes))
            if g > val + 1e-12:
                best, val = i, g
        if best is None:
            break
        chosen.append(best)
        seen.add(_ident(identity, best))
        routes.add(int(route[best]))
        miss *= 1 - p[best]
    return chosen
