"""State documents: everything known about a state before any question is asked, and per-question state scores.

SKELETON. CPU except `visual_scores` (needs MobileCLIP text embeddings of the queries; the image side is cached).
Used by the baselines R6-R8 (baselines.py), by the v4 pickers and by the whole v5 pipeline.
"""

from __future__ import annotations

import dataclasses

import numpy as np


@dataclasses.dataclass
class StateDoc:
    lecture: str
    state_id: int
    start: float
    end: float
    rep_time: float
    identity: int
    build_prev: int | None
    kind: str
    ocr_words: list[str]            # tokens on the frame, reading order (OCR cache)
    delta_words: list[str]          # words new relative to build_prev ([] if no build chain)
    speech_lines: list[int]         # indices of transcript lines that overlap [start, end)
    speech_text: str                # those lines joined
    grid_idx: tuple[int, int]       # first and last+1 index of the state's frames in the dense features
    ocr_text: str = ""              # raw OCR text (box texts in reading order), for fuzzy matching


def build_docs(lecture: str, states: list, ocr: dict, transcript: list, times: np.ndarray) -> list[StateDoc]:
    """Join states, OCR and transcript. A transcript line belongs to every state it overlaps in time (hard time
    overlap; v5 replaces this with a soft alignment). transcript: (start, end, text) lines or objects with
    .start/.end/.text. ocr: {state id: [OcrRecord, ...]} (videoqa.v4.ocr_cache.load)."""
    from .ocr_cache import state_text  # noqa: PLC0415

    lines = [(float(x[0]), float(x[1]), x[2]) if isinstance(x, (tuple, list)) else (float(x.start), float(x.end), x.text)
             for x in transcript]
    times = np.asarray(times)
    docs = []
    words_of: dict[int, list[str]] = {}
    for s in states:
        recs = ocr.get(s.id, [])
        best = max(recs, key=lambda r: len(r.words)) if recs else None
        words_of[s.id] = list(best.words) if best else []
    for s in states:
        idx = [i for i, (a, b, _) in enumerate(lines) if a < s.end and b > s.start]
        prev = set(words_of.get(s.build_prev, [])) if s.build_prev is not None else set()
        delta = [w for w in words_of[s.id] if w not in prev] if s.build_prev is not None else []
        g = np.where((times >= s.start) & (times < s.end))[0]
        gi = (int(g[0]), int(g[-1]) + 1) if len(g) else (int(np.argmin(np.abs(times - s.rep_time))),) * 2
        if gi[0] == gi[1]:
            gi = (gi[0], gi[0] + 1)
        recs = ocr.get(s.id, [])
        docs.append(StateDoc(lecture, s.id, s.start, s.end, s.rep_time, s.identity, s.build_prev, s.kind,
                             words_of[s.id], delta, idx, " ".join(lines[i][2] for i in idx), gi, state_text(recs)))
    return docs


def queries(question: str, options: list[str]) -> dict[str, list[str]]:
    """The query variants every rule may use. Never includes which option is right.
    {"q": [question], "qo": [question + " " + all options], "qo_each": [question + " " + option k for each k]}."""
    return {"q": [question], "qo": [question + " " + " ".join(options)],
            "qo_each": [question + " " + o for o in options]}


def ocr_bm25(docs: list[StateDoc], query_texts: list[str], b: float = 0.75) -> np.ndarray:
    """(len(docs),) BM25 of each state's OCR words; with several query texts take the maximum over them.
    Tokenizer and scorer: videoqa.retrieval.tokenize and bm25_scores. States of kind "other" get 0."""
    from videoqa.retrieval import bm25_scores, tokenize  # noqa: PLC0415

    corpus = [d.ocr_words for d in docs]
    if not docs:
        return np.zeros(0)
    best = np.zeros(len(docs))
    for q in query_texts:
        best = np.maximum(best, np.asarray(bm25_scores(tokenize(q), corpus, b=b), dtype=np.float64))
    best[[d.kind == "other" for d in docs]] = 0.0
    return best


def speech_scores(docs: list[StateDoc], line_scores: np.ndarray, pool: str = "max") -> np.ndarray:
    """Per-state speech score from per-line relevance (any line scorer: R5's boosted MPNet similarity, MiniLM
    cross-encoder, Head A). pool: "max" or "mean" over the state's lines; 0 for a state with no line."""
    ls = np.asarray(line_scores, dtype=np.float64)
    out = np.zeros(len(docs))
    for i, d in enumerate(docs):
        if d.speech_lines:
            v = ls[d.speech_lines]
            out[i] = v.max() if pool == "max" else v.mean()
    return out


def visual_scores(docs: list[StateDoc], frame_emb: np.ndarray, query_emb: np.ndarray) -> np.ndarray:
    """Per-state visual score: maximum over the state's grid frames and over the query variants of the cosine
    between the frame embedding and the query's MobileCLIP text embedding (R4's option-aware rule per state)."""
    q = np.atleast_2d(np.asarray(query_emb, dtype=np.float32))
    sims = np.asarray(frame_emb, dtype=np.float32) @ q.T              # (N frames, n queries)
    per_frame = sims.max(1)
    return np.array([per_frame[d.grid_idx[0]:d.grid_idx[1]].max() for d in docs], dtype=np.float64)


def z(x: np.ndarray) -> np.ndarray:
    """Standardise within the lecture: (x - mean) / (std + 1e-6). All-zero input stays all zero."""
    x = np.asarray(x, dtype=np.float64)
    if not len(x) or not np.any(x):
        return np.zeros_like(x)
    return (x - x.mean()) / (x.std() + 1e-6)


def top_distinct(docs: list[StateDoc], score: np.ndarray, k: int = 4) -> list[int]:
    """Indices of the k best states with different slide identities, best first. Within an identity keep the
    highest-scoring state; on a tie the later one (more complete build). May return fewer than k.
    identity -1 (unknown) counts as its own identity."""
    order = sorted(range(len(docs)), key=lambda i: (-float(score[i]), -i))
    out, seen = [], set()
    for i in order:
        ident = docs[i].identity if docs[i].identity >= 0 else ("u", i)
        if ident in seen:
            continue
        seen.add(ident)
        out.append(i)
        if len(out) == k:
            break
    return out
