"""W09 check: R5's ranking rebuilt from the v4 text-embedding cache equals the saved one.

R5 = 0.5 z(text score) + 0.5 z(option-aware visual score) over the dense grid, ranked with at least 4 s between
times (scripts/m3av_vsi.py). Compares the first ranked time and the first four with
runs/m3av/vsi/<split>_lam0.5_qo_max.json. Uses the GPU for the encoders when one is visible.

    uv run python scripts/v4_check_r5.py --split dev
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--split", default="dev", choices=("dev", "test"))
    a = p.parse_args()
    from m3av_vsi import ranked, text_score, z  # noqa: PLC0415

    from videoqa.v4 import io  # noqa: PLC0415

    saved = io.old_r5_ranking(a.split)
    qs = io.questions(a.split)
    first = four = 0
    for n, q in enumerate(qs):
        times, emb = io.features(a.split, q["lecture"])
        lines = io.transcript(a.split, q["lecture"])
        lm = io.text_embeddings([t for _, _, t in lines], "mpnet", f"lines_{q['lecture']}")
        qm = io.text_embeddings([q["question"] + " " + " ".join(q["options"])], "mpnet", f"queries_{a.split}")[0]
        st = z(text_score(times.astype(np.float64), [(x, y) for x, y, _ in lines], lm @ qm))
        qoe = io.text_embeddings([q["question"] + " " + o for o in q["options"]], "mobileclip", f"queries_{a.split}")
        vis = (emb @ qoe.T).max(1)
        r = ranked(times.astype(np.float64), 0.5 * st + 0.5 * z(vis))
        s = saved[q["qa_id"]]
        first += abs(r[0] - s[0]) < 1e-3
        four += all(abs(x - y) < 1e-3 for x, y in zip(r[:4], s[:4]))
        if (n + 1) % 100 == 0:
            print(n + 1, first, four, flush=True)
    print(f"{a.split}: first time equal {first}/{len(qs)} ({100 * first / len(qs):.1f}%), first four equal {four}/{len(qs)}")


if __name__ == "__main__":
    main()
