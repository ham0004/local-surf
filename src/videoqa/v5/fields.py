"""Per (question, state) scores, called fields, and the feature table of the learned ranker. SKELETON.

Docs: docs/v5/DIRECTION.md 4.4. Nothing here may use the gold option or the question's evidence_text.
"""

from __future__ import annotations

import numpy as np

FIELDS = [
    "ocr_q", "ocr_qo", "ocr_opt_max", "ocr_opt_gap",        # word match with the state's OCR words (BM25)
    "ocr_dense",                                             # sentence-encoder similarity, question+options vs OCR text
    "delta_qo",                                              # word match with the state's delta words (M2)
    "speech_sum", "speech_max", "speech_top_share",          # soft-aligned speech (M1): sum, max, share of the
                                                             # question's 5 most relevant lines that point here
    "speech_dense",                                          # sentence-encoder similarity with the aligned speech text
    "vis_q", "vis_opt_max", "vis_opt_gap",                   # MobileCLIP picture-text similarity over the state's frames
    "len_log", "pos", "is_slide", "n_words_log", "is_final_build", "n_occurrences",
    "rank_ocr", "rank_speech", "rank_vis",                   # rank of the three main scores within the lecture, / S
]
MAIN = {"ocr": "ocr_opt_max", "speech": "speech_sum", "vis": "vis_opt_max"}     # the three scores B0-B2 fuse


def field_table(index: dict, question: str, options: list[str], line_rel: np.ndarray, query_emb: dict) -> np.ndarray:
    """(S, len(FIELDS)) float32 for one question. index: the lecture's loaded index (pipeline.load_index) with
    state documents, alignment matrix, state and frame embeddings. line_rel: relevance of each transcript line to
    the question and options. query_emb: cached text embeddings of the query variants (statedocs.queries) for
    MobileCLIP and for the sentence encoder. States of kind "other" keep their picture scores and get 0 in the
    text fields."""
    raise NotImplementedError("v5 skeleton M3")


def fuse(table: np.ndarray, w: tuple[float, float, float], delta_w: float = 0.0) -> np.ndarray:
    """Training-free score of B0-B2: w[0] z(ocr) + w[1] z(speech) + w[2] z(vis) + delta_w z(delta_qo), z within
    the lecture (videoqa.v4.statedocs.z), using the MAIN columns."""
    raise NotImplementedError("v5 skeleton B0-B2")
