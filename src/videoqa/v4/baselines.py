"""Task F7: the simple baselines that the old study never ran (R6-R9). Training-free. Each returns frame times.

SKELETON. R6-R8 run on the CPU. R9 needs the GPU and is optional.
R7 is meant to be strong: it is the bar for both follow-up branches (docs/v4/FOUNDATION.md, F7 and gate G0).
Every rule gets at most MAX_DEV_SETTINGS development settings; record every setting tried and its dev score.
"""

from __future__ import annotations

import numpy as np

from .statedocs import top_distinct, z

MAX_DEV_SETTINGS = 12


def fill_to_k(chosen: list[int], fallback_order: list[int], docs: list, k: int = 4) -> list[int]:
    """If fewer than k states were chosen, add states from fallback_order (R4's visual order over states) whose
    slide identity is not yet present, until k or the order is exhausted."""
    out = list(chosen)

    def ident(i):
        return docs[i].identity if docs[i].identity >= 0 else ("u", i)

    seen = {ident(i) for i in out}
    for i in fallback_order:
        if len(out) >= k:
            break
        if i not in out and ident(i) not in seen:
            out.append(i)
            seen.add(ident(i))
    return out


def _times(docs: list, idx: list[int]) -> list[float]:
    return [float(docs[i].rep_time) for i in idx]


def _visual_order(sig: dict) -> list[int]:
    return [int(i) for i in np.argsort(-sig["visual_qo_each"], kind="stable")]


def r6_ocr_bm25(docs: list, sig: dict, query: str = "qo_each", b: float = 0.75, fuzzy: bool = False, k: int = 4) -> list[float]:
    """R6. Rank states by OCR BM25 with the chosen query variant (z-summed with the option trigram containment when
    fuzzy); take top_distinct among states with a positive score; fill_to_k with the visual order; return the
    representative frame times."""
    bm = sig[f"ocr_{query}" if b == 0.75 else f"ocr_{query}_b04"]
    score = z(bm) + z(sig["ocr_fuzzy"]) if fuzzy else bm
    pos = [i for i in range(len(docs)) if bm[i] > 0 or (fuzzy and sig["ocr_fuzzy"][i] > 0)]
    sub = [docs[i] for i in pos]
    chosen = [pos[j] for j in top_distinct(sub, np.asarray(score)[pos], k)] if pos else []
    return _times(docs, fill_to_k(chosen, _visual_order(sig), docs, k))


def _rank_score(x: np.ndarray) -> np.ndarray:
    order = np.argsort(-x, kind="stable")
    r = np.empty(len(x))
    r[order] = np.arange(1, len(x) + 1)
    return 1.0 / (60.0 + r)


def r7_fusion(docs: list, sig: dict, w: tuple[float, float, float] = (1.0, 1.0, 1.0), fusion: str = "zsum",
              ocr_key: str = "ocr_qo_each", k: int = 4) -> list[float]:
    """R7. score = w[0] * z(ocr) + w[1] * z(speech) + w[2] * z(visual) (fusion "zsum"), or reciprocal-rank fusion of
    the three ("rrf"); top_distinct; representative times. Visual = option-aware (best over question + option k)."""
    o, s, v = sig[ocr_key], sig["speech"], sig["visual_qo_each"]
    if fusion == "rrf":
        score = w[0] * _rank_score(o) + w[1] * _rank_score(s) + w[2] * _rank_score(v)
    else:
        score = w[0] * z(o) + w[1] * z(s) + w[2] * z(v)
    return _times(docs, fill_to_k(top_distinct(docs, score, k), _visual_order(sig), docs, k))


def r8_dense_text(docs: list, dense: np.ndarray, sig: dict, k: int = 4) -> list[float]:
    """R8. top_distinct on the dense text similarity (signals.dense_text); fill with the visual order."""
    return _times(docs, fill_to_k(top_distinct(docs, dense, k), _visual_order(sig), docs, k))


def r9_page_retriever(docs: list, question: str, options: list[str], frames: list, model: str) -> list[float]:
    """R9 (optional, GPU). A small late-interaction page retriever (ColPali family) scores each state's
    representative frame against the query. Not implemented unless W10 shows R6-R8 leave a large gap."""
    raise NotImplementedError("v4 optional R9")
