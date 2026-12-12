"""The v5 pipeline end to end: index a lecture once, then answer any number of questions about it. SKELETON.

Docs: docs/v5/DIRECTION.md 4.1 and 4.7. Systems B0-B5 differ only in the Config.
"""

from __future__ import annotations

import dataclasses


@dataclasses.dataclass(frozen=True)
class Config:
    name: str                                   # "b0" ... "b5"
    alignment: str = "hard"                     # "hard" (B0) | "soft" (B1+) | "soft_learned" (B4)
    w: tuple[float, float, float] = (1.0, 1.0, 1.0)   # OCR, speech, picture weights of the training-free fusion
    delta_w: float = 0.0                        # weight of the delta field (B2+)
    chain_frame: str = "own"                    # "own" | "final" (B2+)
    ranker: str | None = None                   # checkpoint folder of the learned ranker (B3+)
    line_scorer: str = "mpnet"                  # relevance of transcript lines to the question: "mpnet" | "minilm"
    pairs: bool = False                         # M5


@dataclasses.dataclass
class Cost:
    index_seconds: float = 0.0      # per lecture, once
    ocr_calls: int = 0              # per lecture, once
    frames_decoded: int = 0         # per question (target: the frames shown, at most 4)
    encoder_calls: int = 0          # per question
    select_seconds: float = 0.0     # per question


def build_index(lecture: str, video_path: str, transcript: list, features_npz: str, settings: dict) -> dict:
    """Once per lecture, question-independent, CPU:
    states (v4 states.segment with the frozen tau_b) -> OCR (v4 ocr_cache.lecture_ocr) -> identities and build
    chains -> state documents (v4 statedocs.build_docs) -> delta words (builds.delta_words) -> sentence
    embeddings of lines and state texts (cached) -> alignment matrices: hard_overlap and soft_align.
    Write cache/v5/index/<lecture>.json (+ .npz for arrays) and return it. Must not read M3AV's ocr/ annotations."""
    raise NotImplementedError("v5 skeleton P1")


def load_index(lecture: str) -> dict:
    raise NotImplementedError("v5 skeleton P1")


def select_frames(index: dict, question: str, options: list[str], cfg: Config, r5_times: list[float] | None = None) -> tuple[list[float], Cost]:
    """Per question: line relevance -> fields.field_table -> score (fields.fuse, or the ranker when cfg.ranker)
    -> select.choose_with_fallback (-> select.pair_bonus when cfg.pairs). Returns at most four frame times and
    the cost. With Config("b0") the output must be identical to baseline R7's (videoqa.v4.baselines.r7_fusion)
    under the same weights: task P2 checks file equality."""
    raise NotImplementedError("v5 skeleton P2")


def representable(index: dict, spans: list[tuple[float, float]]) -> bool:
    """Gate H1: True if some state's shown frame time lies inside a labelled interval of the question (1 s
    tolerance). The share over dev questions must be at least 97%."""
    raise NotImplementedError("v5 skeleton H1")
