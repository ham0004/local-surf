"""ColQwen2 v1.0 page retrieval over slide states on dev2 (docs/v5/research_log.md steps 34-35). Run with
third_party/.venv_col.

Each slide state of a lecture (cache/v4/states, the same states R7 ranks) is one "page": its representative frame,
decoded at native size with PyAV. The query is the manifest's question with options. Pages are scored with the
model's published late-interaction (MaxSim) score; the 4 best states with distinct slide identities are kept (R7's
top_distinct rule), filled from the same ranking if fewer than 4 identities exist. Shares R7's slide boundaries, which
is stated with the result. Writes runs/v6/external/ColQwen2.json (qa_id -> times).
Usage: python scripts/v6_external_colqwen.py [--limit N]
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import av
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "runs/v6/external"
MODEL = "vidore/colqwen2-v1.0"


def decode(path, times):
    order = sorted(set(times))
    got = {}
    with av.open(path) as c:
        s = c.streams.video[0]
        for t in order:
            c.seek(int(max(0.0, t - 0.5) / s.time_base), stream=s, backward=True, any_frame=False)
            for f in c.decode(s):
                if float(f.pts * s.time_base) >= t - 0.02:
                    got[t] = f.to_image()
                    break
    return [got[t] for t in times]


def top_distinct(order, states, k=4):
    out, seen = [], set()
    for i in order:
        ident = states[i]["identity"] if states[i]["identity"] >= 0 else ("u", i)
        if ident not in seen:
            out.append(i)
            seen.add(ident)
        if len(out) == k:
            return out
    for i in order:
        if len(out) == k:
            break
        if i not in out:
            out.append(i)
    return out


def main():
    from colpali_engine.models import ColQwen2, ColQwen2Processor
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=10**9)
    ap.add_argument("--cohort", default="dev2")
    ap.add_argument("--pages", choices=["states", "uniform"], default="states")   # uniform: step 37 check
    a = ap.parse_args()
    man = json.loads((OUT / ("manifest.json" if a.cohort == "dev2" else f"manifest_{a.cohort}.json")).read_text(encoding="utf-8"))
    model = ColQwen2.from_pretrained(MODEL, torch_dtype=torch.bfloat16, device_map="cuda", use_kernels=False).eval()
    proc = ColQwen2Processor.from_pretrained(MODEL)
    by_lec = {}
    for q in man["questions"][:a.limit]:
        by_lec.setdefault(q["lecture"], []).append(q)
    out, t0 = {}, time.time()
    for n, (lec, qs) in enumerate(by_lec.items(), 1):
        L = man["lectures"][lec]
        st = L["states"]
        if a.pages == "uniform":                                    # N pages at (j + 0.5) * D / N, no slide identities
            with av.open(L["video"]) as c:
                dur = float(c.duration) / av.time_base
            n_p = len(st)
            st = [dict(rep_time=round((j + 0.5) * dur / n_p, 3), identity=-1) for j in range(n_p)]
        imgs = decode(L["video"], [s["rep_time"] for s in st])
        with torch.no_grad():
            pe = []
            for i in range(0, len(imgs), 4):
                b = proc.process_images(imgs[i:i + 4]).to(model.device)
                pe.extend(torch.unbind(model(**b).to("cpu")))
            qe = []
            for i in range(0, len(qs), 8):
                b = proc.process_queries([q["query"] for q in qs[i:i + 8]]).to(model.device)
                qe.extend(torch.unbind(model(**b).to("cpu")))
        scores = proc.score_multi_vector(qe, pe)                   # (n_queries, n_pages)
        for q, row in zip(qs, scores):
            order = [int(i) for i in torch.argsort(row.float(), descending=True, stable=True)]
            out[q["qa_id"]] = [float(st[i]["rep_time"]) for i in top_distinct(order, st)]
        print(f"[{n}/{len(by_lec)}] {lec}: {len(st)} states, {len(qs)} q", flush=True)
    name = "ColQwen2" if a.cohort == "dev2" and a.pages == "states" else f"ColQwen2_{a.cohort}_{a.pages}"
    if a.limit < len(man["questions"]):
        name += f"_smoke{a.limit}"
    (OUT / f"{name}.json").write_text(json.dumps(out), encoding="utf-8")
    print(f"{name}: {len(out)} questions, {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
