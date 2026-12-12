"""Where everything is on disk, and how to load it. SKELETON for the loaders; the PATHS and FORMATS are facts.

Every format below was read from the real files on 21 November 2026 (read-only, CPU). If a loader finds something
different, stop and write it in the research log; do not guess.

FROZEN, READ-ONLY (the finished study; never write here)
---------------------------------------------------------
Questions
    data/m3av/questions_train.jsonl            1,147 lines. Keys: qa_id ("m3av:<lecture>:<segment start>"), lecture,
                                               question, options (4 strings), answer_index, generated_answer_index,
                                               evidence_text, source_segment [start, end], source_image,
                                               valid_segments [[start, end], ...], critical_tokens.
                                               NO visible_spans (train was not passed through the visibility filter).
    data/m3av/questions_dev_visible.jsonl      514 lines; the keys above plus visible_spans [[start, end], ...] and
    data/m3av/questions_test_visible.jsonl     853 lines   visible_s. hit@4 uses visible_spans; S-src uses only the
                                               spans inside source_segment.
Project-layout copies (what the old pipeline code reads through videoqa.datasets)
    data/m3av_{dev,test}/qa.jsonl              one QAItem per question (evidence_intervals_s = visible spans)
    data/m3av_{dev,test}/transcripts/<lecture>.json   list of {"start", "end", "text"} (M3AV's timed sentences)
    data/m3av_{dev,test}/videos/<lecture>.mp4  360p picture stream
    data/m3av_{dev,test}/features/<lecture>.npz  times float32 (N,) on a 2 s grid starting near 0.5 s;
                                               emb float16 (N, 512) MobileCLIP-S2 image embeddings (cast to float32
                                               and re-normalise before use); duration; step.
                                               96 dev files, 112 test files. TRAIN LECTURES HAVE NO FEATURE FILES.
Train lectures
    transcript: scripts/m3av_head_a_data.py:lines(lecture) -> [[start, end, text], ...]
    video:      scripts/m3av_video_check.py:video_of(lecture) -> data/m3av_videos/<youtube id>.f605.mp4
    annotations (TRAIN ONLY, rule 5): scripts/m3av_questions.py:segments(lecture) -> list of dicts with "name"
                ("<lecture>-<end in ms, 7 digits>.jpg"), "ocr_text", "speech_text"; slide images under
                data/m3av_raw/dataset_v1.0_noaudio/<lecture>/ocr/seg_imgs/.
Candidate pools of the old systems (one folder per question)
    runs/v3_baseline/m3av_{dev,test}/<pool>/pools/<qa_id with ":" and "/" replaced by "_">/
        pool.json   keys: qa_id, video_id, question, options, gold_option_index, duration_s, timings, transcript,
                    candidates. A candidate: id, time_s, paths (["A"], ["B"] or ["A", "B"]; A = speech path,
                    B = picture path), digest, phash, clip_sim, head_a_text, head_a_visual, ocr_text ("" always:
                    OCR was off), near_text.
        emb.npz     "question" (512,) and, per candidate id, "<id>|emb", "<id>|ocr_emb", "<id>|near_emb" (512,).
        <id>.png    the decoded candidate frame (640 px cap). About 9 candidates per question.
    Load with videoqa.v2.candidates.load_pool(pools_dir, qa_id).
    Pool names: "hybrid_ahead_m3av" = S2m, "hybrid" = S1, "dense4ox" = R4 and "vsi4x" = R5 (these two hold only the
    frames they show, at most 4).
Chosen frames of the old systems are NOT saved as times. They are recomputed:
    scripts/v3_baseline_cycle.py:select(pool, "mmropt", 4, qo_emb) for S1 and S2m, where qo_emb is the MobileCLIP
    text embedding of  question + " Options: " + ", ".join(options)  (videoqa.v2.encoders.FrozenEncoders.embed_texts;
    it runs on the CPU with FrozenEncoders(device="cpu", cache_dir="cache/open_clip", use_ocr=False)).
    For R4 and R5 the chosen frames are simply the pool's candidates.
R5's full ranking
    runs/m3av/vsi/{dev,test}_lam0.5_qo_max.json   {qa_id: [times, best first, up to 96, at least 4 s apart]}
Old picker features (the 18 of scripts/v3_head_b.py) are saved only for the pool "hybrid" on dev
    (runs/v3_head_b/features_m3av_dev_hybrid.npy). For "hybrid_ahead_m3av" recompute them with the SAME code
    (scripts/v3_head_b.py:stage_features logic) and a CPU encoder; do not re-derive the formulas.
Saved results to reproduce before trusting any new number
    reports/m3av/hits_{dev,test}.json   ["per_question"][<system name>][qa_id] -> 0/1, ["s_src"]["per_question"] same.
    System names as in scripts/m3av_hits.py:SYSTEMS, for example "S2m Head A (M3AV train)".

NEW, WRITTEN BY v4
------------------
    data/m3av2/        cohorts.json, questions_<cohort>.jsonl, features/<lecture>.npz, videos
    cache/v4/states/<lecture>.json, cache/v4/ocr/<lecture>.json, cache/v4/text_emb/ (query and line embeddings)
    runs/v4/           baselines/, selections/, pools/, picker/
    reports/v4/        every table and report
"""

from __future__ import annotations

import functools
import json
import sys
from pathlib import Path

import numpy as np

OLD_QUESTIONS = {"train": "data/m3av/questions_train.jsonl", "dev": "data/m3av/questions_dev_visible.jsonl",
                 "test": "data/m3av/questions_test_visible.jsonl"}
OLD_POOLS = "runs/v3_baseline/m3av_{split}/{pool}/pools"
OLD_R5 = "runs/m3av/vsi/{split}_lam0.5_qo_max.json"
OLD_HITS = "reports/m3av/hits_{split}.json"
POOL_OF = {"S1": "hybrid", "S2m": "hybrid_ahead_m3av", "R4": "dense4ox", "R5": "vsi4x"}
HITS_NAME = {"S1": "S1 best framework (also S1t's frames)", "S2m": "S2m Head A (M3AV train)",
             "R4": "R4 dense option-aware top-4 (96 ranked)", "R5": "R5 VSI-inspired (96 ranked)"}
QO_TEMPLATE = "{question} Options: {options}"        # options joined with ", "
NEW = Path("data/m3av2")
OLD_SPLITS = ("train", "dev", "test")
SCRIPTS = Path(__file__).resolve().parents[3] / "scripts"


def _scripts() -> None:
    if str(SCRIPTS) not in sys.path:
        sys.path.insert(0, str(SCRIPTS))


def _jsonl(path: str | Path) -> list[dict]:
    return [json.loads(x) for x in Path(path).read_text(encoding="utf-8").splitlines() if x.strip()]


@functools.lru_cache(maxsize=None)
def _questions(cohort: str) -> tuple:
    path = OLD_QUESTIONS[cohort] if cohort in OLD_SPLITS else NEW / f"questions_{cohort}_labelled.jsonl"
    return tuple(_jsonl(path))


def questions(cohort: str) -> list[dict]:
    """Old cohorts from OLD_QUESTIONS; new cohorts from data/m3av2/questions_<cohort>_labelled.jsonl.
    Every returned dict has at least: qa_id, lecture, question, options, answer_index."""
    return [dict(q) for q in _questions(cohort)]


def spans(q: dict, strict: bool = False) -> list[tuple[float, float]]:
    """Labelled intervals of a question. strict=False: visible_spans (hit@4). strict=True: the visible spans CLIPPED
    to source_segment, empty pieces dropped (S-src; exactly scripts/m3av_hits.py:source_spans). For TRAIN questions
    (no visible_spans): valid_segments, or with strict=True the source_segment alone."""
    if "visible_spans" not in q:
        return [tuple(q["source_segment"])] if strict else [tuple(x) for x in q["valid_segments"]]
    vis = [tuple(x) for x in q["visible_spans"]]
    if not strict:
        return vis
    a0, b0 = q["source_segment"]
    return [(max(a, a0), min(b, b0)) for a, b in vis if min(b, b0) > max(a, a0)]


def _old_split_of(cohort: str) -> str:
    if cohort not in OLD_SPLITS:
        raise ValueError(cohort)
    return cohort


def transcript(cohort: str, lecture: str) -> list[tuple[float, float, str]]:
    """(start, end, text) lines, sorted. Sources as listed in the module docstring."""
    if cohort in ("dev", "test"):
        rows = json.loads(Path(f"data/m3av_{cohort}/transcripts/{lecture}.json").read_text(encoding="utf-8"))
        return sorted((float(r["start"]), float(r["end"]), r["text"]) for r in rows)
    _scripts()
    from m3av_head_a_data import lines  # noqa: PLC0415

    return [(float(a), float(b), t) for a, b, t in lines(lecture)]


def _feature_path(cohort: str, lecture: str) -> Path:
    if cohort in ("dev", "test"):
        return Path(f"data/m3av_{cohort}/features/{lecture}.npz")
    return NEW / "features" / f"{lecture}.npz"


def features(cohort: str, lecture: str):
    """(times float32 (N,), emb float32 (N, 512) unit-norm). Raise FileNotFoundError with the lecture id if the
    file is missing (train lectures: run the `features` stage first)."""
    path = _feature_path(cohort, lecture)
    if not path.exists():
        raise FileNotFoundError(f"no dense features for {lecture} ({path})")
    z = np.load(path)
    emb = z["emb"].astype(np.float32)
    emb /= np.linalg.norm(emb, axis=1, keepdims=True) + 1e-8
    return z["times"].astype(np.float32), emb


def video_path(cohort: str, lecture: str) -> str:
    if cohort in ("dev", "test"):
        return f"data/m3av_{cohort}/videos/{lecture}.mp4"
    _scripts()
    from m3av_video_check import video_of  # noqa: PLC0415

    return str(video_of(lecture))


NEW_POOLS = "runs/v4/pools_old/m3av2_{cohort}/{pool}/pools"   # frozen systems rebuilt on new cohorts (W18)


def _pool_dir(split: str, system: str) -> Path:
    if split in OLD_SPLITS:
        return Path(OLD_POOLS.format(split=split, pool=POOL_OF[system]))
    return Path(NEW_POOLS.format(cohort=split, pool=POOL_OF[system]))


def old_pool(split: str, system: str, qa_id: str):
    """videoqa.v2.candidates.load_pool for POOL_OF[system]. Read-only."""
    from videoqa.v2.candidates import load_pool  # noqa: PLC0415

    return load_pool(_pool_dir(split, system), qa_id)


def old_pool_meta(split: str, system: str, qa_id: str) -> dict:
    """pool.json only (no images): fast access to candidate times and paths."""
    d = _pool_dir(split, system) / qa_id.replace(":", "_").replace("/", "_")
    return json.loads((d / "pool.json").read_text(encoding="utf-8"))


def old_chosen_times(split: str, system: str, qa_id: str, qo_emb=None) -> list[float]:
    """Frame times the old system showed. S1, S2m: v3_baseline_cycle.select(pool, "mmropt", 4, qo_emb).
    R4, R5: the pool's candidate times. In the order selected."""
    if system in ("R4", "R5"):
        return [c["time_s"] for c in old_pool_meta(split, system, qa_id)["candidates"]]
    if qo_emb is None:
        raise ValueError("S1/S2m need the MobileCLIP embedding of qo_text(question, options)")
    _scripts()
    from v3_baseline_cycle import select  # noqa: PLC0415

    pool = old_pool(split, system, qa_id)
    return [c.time_s for c in select(pool, "mmropt", 4, np.asarray(qo_emb, dtype=np.float32))]


@functools.lru_cache(maxsize=None)
def _hits(split: str) -> dict:
    return json.loads(Path(OLD_HITS.format(split=_old_split_of(split))).read_text(encoding="utf-8"))


def old_hits(split: str, system: str, strict: bool = False) -> dict[str, int]:
    """Saved per-question hits of the frozen study, from OLD_HITS (strict=True: the S-src table)."""
    h = _hits(split)
    table = h["s_src"]["per_question"] if strict else h["per_question"]
    return {q: int(v) for q, v in table[HITS_NAME[system]].items()}


def old_r5_ranking(split: str) -> dict[str, list[float]]:
    """R5's full ranked times (up to 96 per question, best first). New cohorts: runs/v4/r5/<cohort>.json
    (scripts/v4_foundation.py r5, the same frozen rule)."""
    if split not in OLD_SPLITS:
        return json.loads(Path(f"runs/v4/r5/{split}.json").read_text(encoding="utf-8"))
    return json.loads(Path(OLD_R5.format(split=split)).read_text(encoding="utf-8"))


def qo_text(question: str, options: list[str]) -> str:
    """QO_TEMPLATE filled in. Must match scripts/v3_baseline_cycle.py exactly, or S2m's picks will not reproduce."""
    return QO_TEMPLATE.format(question=question, options=", ".join(options))


def text_embeddings(texts: list[str], encoder: str, cache_key: str):
    """Cached text embeddings under cache/v4/text_emb/<encoder>/<cache_key>.npz. encoder: "mobileclip" (the
    project's MobileCLIP-S2 text tower), "mpnet" (all-mpnet-base-v2, as R5), "bge-small". Computes missing ones
    and stores them. Returns float32 (len(texts), D), unit-norm rows, in the order of `texts`."""
    from . import textenc  # noqa: PLC0415

    return textenc.embed_cached(texts, encoder, cache_key)


def write_selection(system: str, cohort: str, chosen: dict[str, list[float]], setting: str | None = None) -> str:
    """runs/v4/selections/<system>/<cohort>[_<setting>].json. Refuses lists longer than 4 and refuses to overwrite a
    file whose content differs unless the caller passes a new setting name. Returns the path."""
    if any(len(v) > 4 for v in chosen.values()):
        raise ValueError("a selection holds more than 4 frames")
    path = Path("runs/v4/selections") / system / (f"{cohort}_{setting}.json" if setting else f"{cohort}.json")
    data = {q: [round(float(t), 3) for t in v] for q, v in sorted(chosen.items())}
    if path.exists() and json.loads(path.read_text(encoding="utf-8")) != data:
        raise FileExistsError(f"{path} exists with different content; use a new setting name")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")
    return str(path)
