"""QCA and FOCUS on dev2 at a 4-frame budget (docs/v5/research_log.md steps 34-35). Run with third_party/.venv_sel.

Authors' code is imported unchanged from third_party/QCA (commit 2c7a46d) and third_party/FOCUS (commit d469757).
Forced changes, all logged:
- k = 4 (QCA total_keep, FOCUS num_keyframes); query = the manifest's question with options (same text for every system);
- torch 2.11 + CUDA 12.8 (the authors pin torch 2.2.1 + CUDA 12.1, which does not run on this GPU);
- LAVIS file blip_image_text_matching.py = AKS's version (adds FOCUS's "itm-e" head) plus a head "itm-qca" that
  returns (itm logits, visual token embeddings), which is the change QCA's README asks for;
- QCA: BLIP visual tokens of each 1 fps frame are computed once per lecture and reused for every question of that
  lecture (the ITM text branch is run per question on them); this is the same arithmetic as the authors' per-question
  forward pass. QCA's main loop is reproduced as qca_select() line for line around the authors' functions.
- frames decoded with PyAV (AVReader below), because decord cannot read these VP9 videos;
- FOCUS: the authors' similarity function, decoding each batch in one pass; one RNG seeded 42 over the
  manifest order (authors: seed + data-parallel rank 0).
Writes runs/v6/external/{QCA,FOCUS}.json (qa_id -> times in seconds) and a .log of per-question frame counts.
Usage: python scripts/v6_external_select.py qca|focus [--limit N]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from decord import VideoReader, cpu
from PIL import Image
from scipy.special import softmax

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "third_party/QCA"))
sys.path.insert(0, str(ROOT / "third_party/FOCUS"))
OUT = ROOT / "runs/v6/external"
DEVICE = "cuda"


class _Frames:
    def __init__(self, arr):
        self.arr = arr

    def asnumpy(self):
        return self.arr


class AVReader:
    """The part of decord.VideoReader the authors' code uses (len, get_avg_fps, get_batch, [i]), decoded with PyAV,
    because decord cannot read these VP9 videos. Frame i is the first decoded frame at or after i / fps; forward
    decoding with a seek when the next request is more than 4 s ahead (as videoqa.frames.decode_at)."""

    def __init__(self, path, ctx=None, num_threads=0):
        import av
        self.path = path
        with av.open(path) as c:
            s = c.streams.video[0]
            self.fps = float(s.average_rate)
            dur = float(s.duration * s.time_base) if s.duration else float(c.duration) / 1e6
            self.n = int(s.frames) if s.frames else int(dur * self.fps)

    def __len__(self):
        return self.n

    def get_avg_fps(self):
        return self.fps

    def get_batch(self, indices):
        import av
        order = sorted(set(int(i) for i in indices))
        got = {}
        with av.open(self.path) as c:
            s = c.streams.video[0]
            s.thread_type = "AUTO"
            it, last = None, None
            for i in order:
                t = i / self.fps
                if it is None or last is None or t - last > 4.0:
                    c.seek(int(max(0.0, t - 0.5) / s.time_base), stream=s, backward=True, any_frame=False)
                    it = c.decode(s)
                fr = None
                for f in it:
                    last = float(f.pts * s.time_base)
                    fr = f
                    if last >= t - 0.5 / self.fps:
                        break
                got[i] = fr.to_ndarray(format="rgb24")
        return _Frames(np.stack([got[int(i)] for i in indices]))

    def __getitem__(self, i):
        return _Frames(self.get_batch([i]).asnumpy()[0])


VideoReader = AVReader  # noqa: F811  (replaces decord's reader for every call below)


def load_blip():
    from lavis.models import load_model_and_preprocess
    return load_model_and_preprocess("blip_image_text_matching", "large", device=DEVICE, is_eval=True)


# ---------------------------------------------------------------- QCA
@torch.no_grad()
def visual_tokens(model, vis, vr, indices, batch=16):
    out = []
    for i in range(0, len(indices), batch):
        frames = vr.get_batch(indices[i:i + batch]).asnumpy()
        img = torch.stack([vis["eval"](Image.fromarray(f)) for f in frames]).to(DEVICE)
        out.append(model.visual_encoder.forward_features(img))
    return torch.cat(out)                                     # (n, L, D) on the GPU


@torch.no_grad()
def itm_scores(model, txt, image_embeds, query, batch=64):
    """Retries with a smaller batch after a CUDA out-of-memory error (batch size does not change the scores)."""
    while True:
        try:
            return _itm_scores(model, txt, image_embeds, query, batch)
        except (torch.OutOfMemoryError, torch.AcceleratorError):
            if batch <= 4:
                raise
            torch.cuda.empty_cache()
            batch //= 2
            print(f"  out of memory, batch -> {batch}", flush=True)


@torch.no_grad()
def _itm_scores(model, txt, image_embeds, query, batch=64):
    """Same steps as the patched forward(match_head='itm-qca'), on precomputed visual tokens."""
    caption = txt["eval"](query)
    scores = []
    for i in range(0, image_embeds.shape[0], batch):
        emb = image_embeds[i:i + batch]
        text = model.tokenizer([caption] * emb.shape[0], padding="longest", truncation=True,
                               max_length=model.max_txt_len, return_tensors="pt").to(DEVICE)
        ids = text.input_ids.clone()
        ids[:, 0] = model.tokenizer.enc_token_id
        atts = torch.ones(emb.size()[:-1], dtype=torch.long, device=DEVICE)
        o = model.text_encoder(ids, attention_mask=text.attention_mask, encoder_hidden_states=emb,
                               encoder_attention_mask=atts, return_dict=True)
        itm = model.itm_head(o.last_hidden_state[:, 0, :])
        scores.append(torch.softmax(itm.float(), dim=-1)[:, 1].cpu().numpy())
    return np.concatenate(scores).astype(np.float32)


def qca_select(feats, frame_scores, total_frames, total_keep=4, num_segments=16, gemma=0.5, beta=0.5, softmax_tau=1):
    """QCA keyframes_select.py __main__ loop body (defaults as published), returning sorted frame indices."""
    import keyframes_select as K
    feats = feats.astype(np.float32, copy=False)
    feats = feats / (np.linalg.norm(feats, axis=1, keepdims=True) + 1e-8)
    n_feats = len(feats)
    _, _, segment_var_softmax = K.compute_segment_variance_with_softmax(feats, num_segments=num_segments)
    sim_split_data = K.split_second_elements(frame_scores, num_segments)
    clip_sim = [float(np.mean(seg)) if len(seg) > 0 else 0.0 for seg in sim_split_data]
    soft_sim = softmax(np.array(clip_sim, dtype=np.float32) / softmax_tau)
    clip_score = beta * segment_var_softmax + (1 - beta) * soft_sim
    m_per_segment, _, _ = K.allocate_and_select_frames_from_softmax(feats, clip_score, total_keep=total_keep)
    caps = np.asarray([len(seg) for seg in sim_split_data], dtype=np.int64)
    m_per_segment = K.redistribute_segment_quota(m_per_segment=m_per_segment, segment_capacities=caps,
                                                 segment_scores=clip_score, target_total=total_keep)
    feats_t = torch.from_numpy(feats).to(DEVICE, dtype=torch.float16 if K.USE_FP16_FPS else torch.float32)
    sim_lengths = [len(seg) for seg in sim_split_data]
    sim_offsets = np.cumsum([0] + sim_lengths[:-1])
    result = []
    for j in range(num_segments):
        sim_segment = np.asarray(sim_split_data[j], dtype=np.float32)
        L_j, m_j = len(sim_segment), int(m_per_segment[j])
        if m_j <= 0 or L_j == 0:
            continue
        seg_offset = int(sim_offsets[j])
        anchor_local = int(sim_segment.argmax())
        max_sim = float(sim_segment.max())
        threshold = max_sim if max_sim <= 0 else (gemma * max_sim)
        while True:
            cand = np.where(sim_segment >= threshold)[0].astype(np.int32, copy=False)
            if anchor_local not in cand:
                cand = np.concatenate([np.array([anchor_local], dtype=np.int32), cand])
            cand = np.unique(cand)
            if len(cand) >= m_j or threshold <= 1e-6 or len(cand) == L_j:
                break
            threshold *= 0.5
        eff = min(m_j, len(cand))
        if eff <= 0 or seg_offset < 0 or seg_offset + L_j > n_feats:
            continue
        local = K.farthest_point_sampling_gpu(segment_feats_t=feats_t[seg_offset:seg_offset + L_j],
                                              candidate_idx_np=cand, anchor_local=anchor_local, m=eff)
        for li in local:
            si = seg_offset + li
            if 0 <= si < len(frame_scores):
                fi = int(frame_scores[si][0])
                if 0 <= fi < total_frames:
                    result.append(fi)
    return sorted(set(result))


def run_qca(man, limit):
    import builtins
    import blip_feature_ITM_score as B
    model, vis, txt = load_blip()
    by_lec = {}
    for q in man["questions"][:limit]:
        by_lec.setdefault(q["lecture"], []).append(q)
    part = OUT / "QCA_partial.json"                                   # resume after a crash
    st = json.loads(part.read_text(encoding="utf-8")) if part.exists() and limit >= len(man["questions"]) else {"out": {}, "log": []}
    out, log = st["out"], st["log"]
    quiet = builtins.print
    for n, (lec, qs) in enumerate(by_lec.items(), 1):
        if all(q["qa_id"] in out for q in qs):
            continue
        t0 = time.time()
        vr = VideoReader(man["lectures"][lec]["video"], ctx=cpu(0), num_threads=4)
        fps, total = float(vr.get_avg_fps()), len(vr)
        idx = B.sample_frame_indices(vr, target_frames=128)          # authors' default --min_frames 128
        # one batch of visual tokens at a time, scored against every question of the lecture (long lectures do not fit
        # on the GPU whole; same fp32 numbers as computing all tokens first)
        feats, per_q = [], {q["qa_id"]: [] for q in qs}
        for b in range(0, len(idx), 16):
            emb = visual_tokens(model, vis, vr, idx[b:b + 16])
            feats.append(emb.mean(dim=1).float().cpu().numpy())        # authors: token embeddings averaged per frame
            for q in qs:
                per_q[q["qa_id"]].append(itm_scores(model, txt, emb, q["query"]))
            del emb
        feats = np.concatenate(feats)
        for q in qs:
            s = np.concatenate(per_q[q["qa_id"]])
            frame_scores = [[int(i), float(v)] for i, v in zip(idx, s)]
            builtins.print = lambda *a, **k: None                     # the authors' functions print debug lines
            try:
                chosen = qca_select(feats, frame_scores, total)
            finally:
                builtins.print = quiet
            out[q["qa_id"]] = [round(i / fps, 3) for i in chosen][:4]
            log.append(dict(qa_id=q["qa_id"], n=len(chosen)))
        torch.cuda.empty_cache()
        if limit >= len(man["questions"]):
            part.write_text(json.dumps({"out": out, "log": log}), encoding="utf-8")
        print(f"[{n}/{len(by_lec)}] {lec}: {len(idx)} frames, {len(qs)} q, {time.time() - t0:.0f} s", flush=True)
    return out, log


# ---------------------------------------------------------------- FOCUS
def run_focus(man, limit):
    from focus import FOCUS
    model, vis, txt = load_blip()
    rng = np.random.default_rng(42)
    out, log = {}, []
    k = 4
    for n, q in enumerate(man["questions"][:limit], 1):
        vr = VideoReader(man["lectures"][q["lecture"]]["video"], ctx=cpu(0))
        fps, total = float(vr.get_avg_fps()), len(vr)
        duration = float(total) / max(1.0, fps)
        avg = duration / max(1, k)                                    # authors' adaptive gap, defaults 0.2 / 0.25 / 1.0
        gap = 0.0 if avg <= 0.2 else min(0.25 * avg, 1.0)

        def similarity_fn(video, query, frame_indices, batch_size=32):
            t = txt["eval"](query)
            sims = []
            for i in range(0, len(frame_indices), batch_size):
                b = frame_indices[i:i + batch_size]
                raw = vr.get_batch(b).asnumpy()                       # same frames as vr[j], one decoding pass
                imgs = torch.cat([vis["eval"](Image.fromarray(x)).unsqueeze(0) for x in raw]).to(DEVICE)
                with torch.no_grad():
                    o, _ = model({"image": imgs, "text_input": t}, match_head="itm-e")
                    p = torch.nn.functional.softmax(o, dim=1)
                sims.extend(p[j, 1].item() for j in range(len(b)))
            return sims

        f = FOCUS(similarity_fn=similarity_fn)                         # all published defaults
        chosen, details = f.select_keyframes(video=vr, query=q["query"], k=k, min_gap_sec=gap, rng=rng)
        out[q["qa_id"]] = [round(int(i) / fps, 3) for i in chosen][:4]
        log.append(dict(qa_id=q["qa_id"], n=len(chosen), budget=details["video_metadata"]["budget_used"]))
        if n % 25 == 0:
            print(f"[{n}/{min(limit, len(man['questions']))}]", flush=True)
    return out, log


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("method", choices=["qca", "focus"])
    ap.add_argument("--limit", type=int, default=10**9)
    a = ap.parse_args()
    man = json.loads((OUT / "manifest.json").read_text(encoding="utf-8"))
    t0 = time.time()
    out, log = (run_qca if a.method == "qca" else run_focus)(man, a.limit)
    name = {"qca": "QCA", "focus": "FOCUS"}[a.method] + ("" if a.limit >= len(man["questions"]) else f"_smoke{a.limit}")
    (OUT / f"{name}.json").write_text(json.dumps(out), encoding="utf-8")
    (OUT / f"{name}_log.json").write_text(json.dumps(dict(seconds=round(time.time() - t0), rows=log)), encoding="utf-8")
    short = sum(r["n"] < 4 for r in log)
    print(f"{name}: {len(out)} questions, {short} with fewer than 4 frames, {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
