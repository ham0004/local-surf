"""Upgrade U8: matching that survives OCR mistakes, and cross-signal agreement. SKELETON. CPU.

Why: the videos are 360p, so OCR misreads letters ("Tasca" for "Tesco"). Exact word match (BM25) then misses a
slide that plainly shows the words. Character trigrams still overlap.
"""

from __future__ import annotations

import re

import numpy as np

_NON = re.compile(r"[^0-9a-z]+")


def trigrams(text: str) -> set[str]:
    """Character 3-grams of the lower-cased text with every run of non-alphanumeric characters replaced by one
    space, padded with one space at both ends. "Ab-c" -> {" ab", "ab ", "b c", " c "}."""
    t = _NON.sub(" ", text.lower()).strip()
    if not t:
        return set()
    t = f" {t} "
    return {t[i:i + 3] for i in range(len(t) - 2)}


def containment(query: str, document: str) -> float:
    """|trigrams(query) & trigrams(document)| / |trigrams(query)|; 0.0 for an empty query. Says how much of the
    query's spelling is found on the slide, whatever the slide's length."""
    q = trigrams(query)
    return len(q & trigrams(document)) / len(q) if q else 0.0


def ocr_fuzzy(docs: list, query_texts: list[str]) -> np.ndarray:
    """(len(docs),) maximum over query_texts of containment(query, the state's OCR text). States of kind "other"
    get 0. Used as feature "ocr_tri_opt_max" with query_texts = the four options (the option texts alone, without
    the question: an option that is printed on the slide is strong evidence)."""
    out = np.zeros(len(docs))
    qs = [trigrams(q) for q in query_texts]
    for i, d in enumerate(docs):
        if d.kind == "other":
            continue
        doc = trigrams(getattr(d, "ocr_text", "") or " ".join(d.ocr_words))
        out[i] = max((len(q & doc) / len(q) for q in qs if q), default=0.0)
    return out


def agreement(z_a: np.ndarray, z_b: np.ndarray) -> np.ndarray:
    """Element-wise minimum of two standardised scores. High only where BOTH signals point to the state (for
    example its text matches and the speech said over it matches). Feature "agree_os"."""
    return np.minimum(np.asarray(z_a, dtype=np.float64), np.asarray(z_b, dtype=np.float64))


def genericness(words: list[set[str]]) -> np.ndarray:
    """(S,) mean Jaccard overlap of each state's word set with every other state's. Outline, title and agenda
    slides share words with many slides and attract false matches; feature "ocr_generic" lets a picker discount
    them. 0 for a lecture with one state."""
    n = len(words)
    out = np.zeros(n)
    if n < 2:
        return out
    for i in range(n):
        tot = 0.0
        for j in range(n):
            if i != j and (words[i] or words[j]):
                tot += len(words[i] & words[j]) / len(words[i] | words[j])
        out[i] = tot / (n - 1)
    return out
