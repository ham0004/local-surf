"""The v5 tasks P1-P10 of docs/v5/DIRECTION.md as one command with stages. SKELETON: stages raise NotImplementedError.

    uv run python scripts/v5_states.py index      --cohort dev                 # P1  CPU: index per lecture, gates H0/H1
    uv run python scripts/v5_states.py run        --cohort dev  --system b0    # P2  CPU: must equal R7's files
    uv run python scripts/v5_states.py tune-align                              # P3  CPU: four numbers, TRAIN only
    uv run python scripts/v5_states.py run        --cohort dev2 --system b1    # P3
    uv run python scripts/v5_states.py run        --cohort dev  --system b2 --tune   # P4: delta weight, chain_frame
    uv run python scripts/v5_states.py train-ranker                            # P5  CPU: 5-fold CV + 3 final seeds
    uv run python scripts/v5_states.py run        --cohort dev2 --system b3    # P5
    uv run python scripts/v5_states.py train-speechslide                       # P6  CPU (or GPU with --gpu-ok yes)
    uv run python scripts/v5_states.py run        --cohort dev2 --system b4    # P6
    uv run python scripts/v5_states.py report     --cohort dev2                # P7: systems, groups, cost, gates
    uv run python scripts/v5_states.py qa         --cohort dev2 --gpu-ok yes   # P8  GPU: answers, two models
    uv run python scripts/v5_states.py freeze                                  # P10 writes docs/v5/freeze.json

Selections: runs/v5/selections/<system>/<cohort>.json = {qa_id: [frame times]} (at most four).
Kept-or-dropped decisions for every step are appended to docs/v5/decisions.json by `report`.
"""

from __future__ import annotations

import argparse

SELECTIONS = "runs/v5/selections"
SETTINGS = "docs/v5/settings.json"
MAX_SETTINGS = 12
KEEP_RULE = 1.0          # points of state_hit@4 on dev2 a training-free step must gain, interval above zero
KEEP_RULE_TRAINED = 1.5  # the same for a trained part (B3, B4, B5)
H0_MIN_F1 = 0.75
H1_MIN_REPRESENTABLE = 0.97
H3_MIN_GAIN = 1.5        # finalist over B0 (= R7) on dev2


def stage_index(a) -> None:
    """P1. videoqa.v5.pipeline.build_index for every lecture of the cohort (resumable). Then report gate H0 (from
    reports/v4/states_validation.md) and gate H1 (pipeline.representable over the cohort's questions) in
    reports/v5/index_<cohort>.md, with the number of states per lecture and the share of slide-like lectures."""
    raise NotImplementedError("v5 skeleton P1")


def stage_run(a) -> None:
    """P2-P6. Build the Config for --system (b0..b5) from SETTINGS, call pipeline.select_frames for every
    question, write the selection file and the per-question cost. With --tune (dev cohorts only, at most
    MAX_SETTINGS settings): choose the system's own free settings by state_hit@4 and store them.
    For b0: after writing, compare with runs/v4/baselines/r7/<cohort>_<setting>.json and fail if they differ."""
    raise NotImplementedError("v5 skeleton P2")


def stage_tune_align(a) -> None:
    """P3. videoqa.v5.align.tune_on_train over the old train cohort (and train2 when it exists); write
    reports/v5/align_tuning.md and store the four numbers in SETTINGS. Refuses any other cohort."""
    raise NotImplementedError("v5 skeleton P3")


def stage_train_ranker(a) -> None:
    """P5. Labels (builds.evidence_bearing, builds.hard_negatives), tables (fields.field_table) for train +
    train2; ranker.cross_validate; then SEEDS final models into runs/v5/ranker/ckpt; reports/v5/ranker_cv.md."""
    raise NotImplementedError("v5 skeleton P5")


def stage_train_speechslide(a) -> None:
    """P6. speechslide.training_pairs over all indexed train and train2 lectures; fit the adapter; write the
    held-out top-1 accuracy before and after to reports/v5/speechslide.md; rebuild the soft alignment of every
    indexed lecture with the adapter only if accuracy improved."""
    raise NotImplementedError("v5 skeleton P6")


def stage_report(a) -> None:
    """P7. reports/v5/systems_<cohort>.md: B0..B5 with S2m, R5, R6, R7 (and v4's finalist when frozen): hit@4,
    S-src, state_hit@4, frames shown, cost; paired differences along the chain B0 -> B1 -> ...; the groups of
    DIRECTION section 7; the keep-or-drop decision of each step and gates H2, H3."""
    raise NotImplementedError("v5 skeleton P7")


def stage_qa(a) -> None:
    """P8. GPU. As scripts/v4_upgrade.py:stage_qa, for the finalist, B0, S2m, R5 and both controls, two answer
    models one after the other. Requires --gpu-ok yes."""
    raise NotImplementedError("v5 skeleton P8")


def stage_freeze(a) -> None:
    """P10. Refuse unless gate H3 is recorded as passed, or docs/v5/CLOSED.md exists. Write docs/v5/freeze.json
    (commit, SETTINGS, checkpoint hashes, cohorts hash, finalist). Refuse to overwrite."""
    raise NotImplementedError("v5 skeleton P10")


STAGES = {"index": stage_index, "run": stage_run, "tune-align": stage_tune_align, "train-ranker": stage_train_ranker,
          "train-speechslide": stage_train_speechslide, "report": stage_report, "qa": stage_qa, "freeze": stage_freeze}
GPU_STAGES = {"qa"}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("stage", choices=sorted(STAGES))
    p.add_argument("--cohort", choices=("train", "dev", "test", "train2", "dev2", "fresh"))
    p.add_argument("--system", choices=("b0", "b1", "b2", "b3", "b4", "b5"))
    p.add_argument("--tune", action="store_true")
    p.add_argument("--gpu-ok", default=None)
    a = p.parse_args()

    from videoqa.v4.guard import force_cpu, require_gpu_ticket  # noqa: PLC0415

    if a.stage in GPU_STAGES or (a.stage == "train-speechslide" and a.gpu_ok):
        require_gpu_ticket(a.gpu_ok)
    else:
        force_cpu()
    if a.cohort in ("test", "fresh") and a.tune:
        raise SystemExit("tuning on a test cohort is forbidden (docs/v4/FOUNDATION.md, rules 3 and 4)")
    if a.cohort == "fresh":
        import sys  # noqa: PLC0415
        from pathlib import Path  # noqa: PLC0415

        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from v4_foundation import guard_fresh  # noqa: PLC0415

        guard_fresh(a.cohort)
    STAGES[a.stage](a)


if __name__ == "__main__":
    main()
