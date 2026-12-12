"""Task F4: text on the representative frames of each state, read once per lecture and cached.

RapidOCR (its own plain wrapper, not videoqa.v2.encoders.FrozenEncoders.ocr, which also loads MobileCLIP). The
train, train2, dev and dev2 caches were read on the CPU. From 2026-11-22 the same models can run on the GPU
(env V4_OCR_GPU=1, see _gpu_runtime): on 5 train2 lectures (70 states) the word sets agree with the CPU reading at
word Jaccard 0.979 (88.6% of states identical), at about a fifth of the time per frame.
"""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import numpy as np

OCR_SCALES = (1.0, 1.5, 2.0)   # upscaling tried before OCR; M3AV video is 360p, so small text may need it
MIN_CONF = 0.5
_ENGINE = None


@dataclasses.dataclass
class OcrRecord:
    state_id: int
    time_s: float
    words: list[str]                       # lower-case tokens (videoqa.retrieval.tokenize), in reading order
    boxes: list[tuple[float, float, float, float, str, float]]   # x0, y0, x1, y1 (relative 0..1), text, confidence


def _engine():
    """RapidOCR on the CPU. The text-angle classifier is off (slides are upright; it costs time and can only
    rotate text). Threads per process: env V4_OCR_THREADS (default 2), so several worker processes share the CPU.
    Note: the detector itself rescales the frame so that its shorter side is 736 px (RapidOCR default), so the
    upscale factor mainly changes the crops the recogniser reads."""
    global _ENGINE
    if _ENGINE is None:
        import os  # noqa: PLC0415

        gpu = os.environ.get("V4_OCR_GPU", "") == "1" and _gpu_runtime()   # before rapidocr imports onnxruntime
        from rapidocr_onnxruntime import RapidOCR  # noqa: PLC0415

        n = int(os.environ.get("V4_OCR_THREADS", "2"))
        _ENGINE = RapidOCR(use_cls=False, det_intra_op_num_threads=n, rec_intra_op_num_threads=n,
                           cls_intra_op_num_threads=n, det_use_cuda=gpu, rec_use_cuda=gpu)
    return _ENGINE


GPU_RUNTIME = "cache/v4/ort_gpu"   # onnxruntime-gpu 1.32.0 + CUDA 13 runtime wheels (uv pip install --target, --no-deps)


def _gpu_runtime() -> bool:
    """Same RapidOCR models on the GPU (env V4_OCR_GPU=1). The project environment keeps the CPU onnxruntime
    (rapidocr's pinned dependency); the GPU build lives in its own folder and is put first on sys.path before
    onnxruntime is first imported. The CUDA 12 build (1.23.2) fails on this card (sm_120, PTX JIT), so the CUDA 13
    build is used with its own runtime libraries; torch's CUDA 12 libraries are not shared."""
    import sys  # noqa: PLC0415
    from pathlib import Path  # noqa: PLC0415

    root = Path(GPU_RUNTIME).resolve()
    if not root.exists() or "onnxruntime" in sys.modules and str(root) not in str(sys.modules["onnxruntime"].__file__):
        return False
    sys.path.insert(0, str(root))
    import onnxruntime as ort  # noqa: PLC0415

    ort.preload_dlls()
    return "CUDAExecutionProvider" in ort.get_available_providers()


def _tokens(text: str) -> list[str]:
    from videoqa.retrieval import tokenize  # noqa: PLC0415

    return tokenize(text)


def read_frame(image, scale: float) -> OcrRecord:
    """OCR one PIL image upscaled by `scale` (bicubic). Drop boxes with confidence < MIN_CONF. state_id and time_s
    are filled by the caller (here -1 and 0.0)."""
    from PIL import Image  # noqa: PLC0415

    im = image.convert("RGB")
    w, h = im.size
    if scale != 1.0:
        im = im.resize((int(round(w * scale)), int(round(h * scale))), Image.BICUBIC)
    W, H = im.size
    result, _ = _engine()(np.asarray(im))
    boxes, words = [], []
    for box, text, conf in result or []:
        conf = float(conf)
        if conf < MIN_CONF or not str(text).strip():
            continue
        xs, ys = [p[0] for p in box], [p[1] for p in box]
        boxes.append((min(xs) / W, min(ys) / H, max(xs) / W, max(ys) / H, str(text), round(conf, 3)))
    boxes.sort(key=lambda b: (round(b[1], 2), b[0]))            # reading order: top to bottom, left to right
    for b in boxes:
        words += _tokens(b[4])
    return OcrRecord(-1, 0.0, words, boxes)


def lecture_ocr(video_path: str, states: list, scale: float, frames: str = "rep") -> dict[int, list[OcrRecord]]:
    """For each state: decode its representative frame (frames="rep"; also the middle frame with "rep+mid") at the
    video's own size (PyAV, exact timestamps as in videoqa.frames) and OCR it. Returns {state id: [records]}.
    A decode or OCR failure (for example a memory error) is retried once and otherwise gives an empty record,
    never an exception. Decision of 2026-11-21 (W07): the representative frame only, because OCR of every state
    twice did not fit the machine's memory and time; the representative frame is the most complete view of a
    slide that builds up."""
    from videoqa.frames import decode_at  # noqa: PLC0415

    want = []
    for s in states:
        want.append((s.id, s.rep_time))
        if frames == "rep+mid" and abs(s.mid_time - s.rep_time) > 1e-6:
            want.append((s.id, s.mid_time))
    out: dict[int, list[OcrRecord]] = {s.id: [] for s in states}
    try:
        decoded = decode_at(video_path, [t for _, t in want], max_side=None).frames
    except Exception:  # noqa: BLE001 - a broken video gives empty OCR
        decoded = [None] * len(want)
    for (sid, t), fr in zip(want, decoded, strict=True):
        rec = OcrRecord(sid, t, [], [])
        if fr is not None and getattr(fr, "image", None) is not None:
            for _ in range(2):
                try:
                    r = read_frame(fr.image, scale)
                    rec = OcrRecord(sid, t, list(r.words), list(r.boxes))
                    break
                except Exception:  # noqa: BLE001 - e.g. onnxruntime "bad allocation" under memory pressure
                    import gc  # noqa: PLC0415

                    gc.collect()
        out[sid].append(rec)
    return out


def state_words(records: list[OcrRecord]) -> set[str]:
    """Distinct words of a state: the union over its records."""
    return set().union(*[set(r.words) for r in records]) if records else set()


def state_text(records: list[OcrRecord]) -> str:
    """The longest record's box texts in reading order, joined by spaces (raw text, for fuzzy matching)."""
    if not records:
        return ""
    best = max(records, key=lambda r: len(r.words))
    return " ".join(b[4] for b in best.boxes)


def word_recall(ours: set[str], reference: set[str]) -> float:
    """Share of the reference's distinct words (M3AV slide OCR, TRAIN lectures only) that we also read. Used to
    choose the scale (FOUNDATION F4). 1.0 if the reference is empty."""
    return len(ours & reference) / len(reference) if reference else 1.0


def save(path: str, lecture: str, scale: float, by_state: dict[int, list[OcrRecord]]) -> None:
    """Write cache/v4/ocr/<lecture>.json."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    data = {"lecture": lecture, "scale": scale,
            "states": {str(k): [dataclasses.asdict(r) for r in v] for k, v in by_state.items()}}
    p.write_text(json.dumps(data), encoding="utf-8")


def load(path: str) -> dict[int, list[OcrRecord]]:
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    return {int(k): [OcrRecord(r["state_id"], r["time_s"], r["words"], [tuple(b) for b in r["boxes"]]) for r in v]
            for k, v in d["states"].items()}
