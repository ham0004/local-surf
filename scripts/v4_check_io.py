"""W02 check: the loaders see the frozen study's data as documented in src/videoqa/v4/io.py. CPU, read-only.

    uv run python scripts/v4_check_io.py
"""

from __future__ import annotations

from videoqa.v4.guard import force_cpu

force_cpu()

from videoqa.v4 import io  # noqa: E402


def main() -> None:
    counts = {c: len(io.questions(c)) for c in ("train", "dev", "test")}
    print("questions", counts)
    assert counts == {"train": 1147, "dev": 514, "test": 853}, counts
    for split in ("dev", "test"):
        qs = io.questions(split)
        lectures = sorted({q["lecture"] for q in qs})
        for lec in lectures:
            assert io.transcript(split, lec), lec
            io.features(split, lec)
        ids = {q["qa_id"] for q in qs}
        for system in ("S1", "S2m", "R4", "R5"):
            assert set(io.old_hits(split, system)) == ids, (split, system)
            assert set(io.old_hits(split, system, strict=True)) == ids, (split, system, "strict")
        for q in qs:
            io.old_pool_meta(split, "S2m", q["qa_id"])
            assert io.spans(q), q["qa_id"]
        r5 = io.old_r5_ranking(split)
        assert set(r5) == ids, split
        print(split, len(qs), "questions,", len(lectures), "lectures: transcripts, features, pools, hits, R5 ok")
    tr = io.questions("train")
    lec = tr[0]["lecture"]
    print("train transcript lines for", lec, len(io.transcript("train", lec)), "video", io.video_path("train", lec))
    print("all checks passed")


if __name__ == "__main__":
    main()
