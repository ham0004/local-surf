"""Text encoders with an on-disk cache (cache/v4/text_emb/<encoder>/<cache_key>.npz). Implemented in W02/W09.

Encoders:
  "mobileclip"  the project's MobileCLIP-S2 text tower (videoqa.v2.encoders.FrozenEncoders.embed_texts; truncates
                at 77 tokens). Same space as the frame embeddings.
  "mpnet"       sentence-transformers/all-mpnet-base-v2 at the revision R5 used (scripts/m3av_vsi.py), mean
                pooling, unit norm, max 384 tokens.
  "bge-small"   BAAI/bge-small-en-v1.5, CLS pooling, unit norm, max 512 tokens (dense text baseline R8).
The device is CUDA when a GPU is visible, else the CPU. Embeddings are identical up to float rounding either way.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np

CACHE = Path("cache/v4/text_emb")
MPNET, MPNET_REV = "sentence-transformers/all-mpnet-base-v2", "e8c3b32edf5434bc2275fc9bab85f82640a19130"
BGE = "BAAI/bge-small-en-v1.5"
_MODELS: dict = {}


def _device() -> str:
    import torch  # noqa: PLC0415

    return "cuda" if torch.cuda.is_available() else "cpu"


class _HF:
    def __init__(self, name: str, revision: str | None, pooling: str, max_len: int) -> None:
        import torch  # noqa: PLC0415
        from transformers import AutoModel, AutoTokenizer  # noqa: PLC0415

        self.torch, self.pooling, self.max_len, self.device = torch, pooling, max_len, _device()
        self.tok = AutoTokenizer.from_pretrained(name, revision=revision, cache_dir="cache/hf/hub")
        self.model = AutoModel.from_pretrained(name, revision=revision, cache_dir="cache/hf/hub").to(self.device).eval()

    def embed(self, texts: list[str]) -> np.ndarray:
        out = []
        with self.torch.no_grad():
            for i in range(0, len(texts), 128):
                b = self.tok(texts[i:i + 128], padding=True, truncation=True, max_length=self.max_len,
                             return_tensors="pt").to(self.device)
                h = self.model(**b).last_hidden_state
                if self.pooling == "cls":
                    e = h[:, 0]
                else:
                    m = b["attention_mask"][..., None].float()
                    e = (h * m).sum(1) / m.sum(1).clamp(min=1e-9)
                out.append(self.torch.nn.functional.normalize(e, dim=-1).float().cpu().numpy())
        return np.concatenate(out) if out else np.zeros((0, self.model.config.hidden_size), np.float32)


class _Clip:
    def __init__(self) -> None:
        from videoqa.v2.encoders import FrozenEncoders  # noqa: PLC0415

        self.enc = FrozenEncoders(device=_device(), cache_dir="cache/open_clip", use_ocr=False)

    def embed(self, texts: list[str]) -> np.ndarray:
        parts = [self.enc.embed_texts(texts[i:i + 256]) for i in range(0, len(texts), 256)]
        return np.concatenate(parts).astype(np.float32) if parts else np.zeros((0, 512), np.float32)


def model(encoder: str):
    if encoder not in _MODELS:
        if encoder == "mobileclip":
            _MODELS[encoder] = _Clip()
        elif encoder == "mpnet":
            _MODELS[encoder] = _HF(MPNET, MPNET_REV, "mean", 384)
        elif encoder == "bge-small":
            _MODELS[encoder] = _HF(BGE, None, "cls", 512)
        else:
            raise ValueError(encoder)
    return _MODELS[encoder]


def _key(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()


def embed_cached(texts: list[str], encoder: str, cache_key: str) -> np.ndarray:
    """Rows in the order of `texts`. The cache file maps sha1(text) -> vector; missing texts are computed and added."""
    path = CACHE / encoder / f"{cache_key}.npz"
    have: dict[str, np.ndarray] = {}
    if path.exists():
        z = np.load(path)
        have = dict(zip(z["keys"].tolist(), z["emb"]))
    keys = [_key(t) for t in texts]
    missing = sorted({k: t for k, t in zip(keys, texts) if k not in have}.items())
    if missing:
        emb = model(encoder).embed([t if t.strip() else "(empty)" for _, t in missing])
        have.update({k: e for (k, _), e in zip(missing, emb)})
        path.parent.mkdir(parents=True, exist_ok=True)
        ks = sorted(have)
        np.savez(path, keys=np.array(ks), emb=np.stack([have[k] for k in ks]).astype(np.float32))
    if not texts:
        return np.zeros((0, 1), np.float32)
    return np.stack([have[k] for k in keys]).astype(np.float32)
