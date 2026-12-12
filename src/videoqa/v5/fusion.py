"""Weight R7's OCR signal by the best question-to-state word coverage."""

from videoqa.v4.baselines import r7_fusion
from videoqa.v4.features_plus import content_words

GRID_N2 = [(tau, alpha) for tau in (0.1, 0.2, 0.3) for alpha in (0.0, 0.25, 0.5)]


def coverage_max(docs, question, options) -> float:
    words = content_words(" ".join([question, *options]))
    if not words:
        return 0.0
    return max((len(words.intersection(d.ocr_words)) / len(words) for d in docs), default=0.0)


def overlap_aware(docs, sig, tau, alpha, ocr_key="ocr_qo_each") -> list[float]:
    """Supply question and options alongside the v4 signal arrays."""
    coverage = coverage_max(docs, sig["question"], sig["options"])
    return r7_fusion(docs, sig, w=(1 if coverage >= tau else alpha, 1, 1), ocr_key=ocr_key)
