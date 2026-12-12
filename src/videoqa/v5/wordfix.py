"""Repair joined OCR tokens using transcript word frequencies."""

import json
import math
from collections import Counter
from dataclasses import replace
from pathlib import Path
from tempfile import NamedTemporaryFile

from videoqa.retrieval import tokenize
from videoqa.v4 import io


def build_vocab(texts: list[str]) -> dict[str, int]:
    return dict(Counter(word for text in texts for word in tokenize(text)))


def training_vocab() -> dict[str, int]:
    path = Path("cache/v5/vocab_train.json")
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    train2 = json.loads(Path("data/m3av2/cohorts.json").read_text(encoding="utf-8"))["train2"]
    lectures = {q["lecture"]: "train" for q in io.questions("train")}
    lectures.update(dict.fromkeys(train2, "train2"))
    counts = Counter()
    for lecture, cohort in sorted(lectures.items()):
        counts.update(build_vocab([text for _, _, text in io.transcript(cohort, lecture)]))
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile("w", dir=path.parent, encoding="utf-8", delete=False) as tmp:
        json.dump(counts, tmp)
    Path(tmp.name).replace(path)
    return dict(counts)


def _costs(vocab):
    ranked = sorted(vocab, key=lambda w: (-vocab[w], w))
    scale = math.log(len(ranked)) if len(ranked) > 1 else 1.0
    costs = {w: math.log((i + 1) * scale) for i, w in enumerate(ranked) if len(w) >= 2}
    return costs, math.log((len(ranked) // 2 + 1) * scale)


def _segment(tok, costs, digit_cost):
    best = [0.0] + [math.inf] * len(tok)
    prev = [-1] * len(best)
    for end in range(1, len(best)):
        for start in range(end):
            piece = tok[start:end]
            if piece.isdigit():
                cost = digit_cost
            else:
                cost = costs.get(piece, math.inf)
            candidate = best[start] + cost
            if candidate < best[end]:
                best[end], prev[end] = candidate, start
    if prev[-1] < 0:
        return [tok]
    parts = []
    end = len(tok)
    while end:
        start = prev[end]
        parts.append(tok[start:end])
        end = start
    return parts[::-1]


def split_token(tok, vocab, min_len=6) -> list[str]:
    if tok in vocab or len(tok) < min_len:
        return [tok]
    return _segment(tok, *_costs(vocab))


def _repair(words, splits, keep_original):
    out = []
    for word in words:
        parts = splits.get(word)
        if parts is None or parts == [word]:
            out.append(word)
        else:
            if keep_original:
                out.append(word)
            out.extend(parts)
    return out


def _splits(words, vocab):
    costs = _costs(vocab)
    return {w: _segment(w, *costs) for w in set(words) if len(w) >= 6 and w not in vocab}


def repair_words(words, vocab, keep_original=True) -> list[str]:
    words = list(words)
    return _repair(words, _splits(words, vocab), keep_original)


def repaired_docs(docs, vocab, keep_original):
    splits = _splits((w for doc in docs for w in doc.ocr_words), vocab)
    return [replace(doc, ocr_words=_repair(doc.ocr_words, splits, keep_original)) for doc in docs]
