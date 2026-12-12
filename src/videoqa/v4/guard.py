"""Keeps CPU stages off the GPU. The GPU may be busy with another job; a CPU stage must never load CUDA.

This small module is implemented (not a skeleton) because it is a safety rule (docs/v4/FOUNDATION.md, rule 1).
"""

from __future__ import annotations

import os

HIDDEN = "-1"     # the value of CUDA_VISIBLE_DEVICES that hides every GPU on Windows and Linux


def force_cpu() -> None:
    """Hide every GPU from this process. Call it first in every CPU stage, before importing torch or onnxruntime.

    "-1", not "": on Windows an empty value DELETES the variable from the real process environment (Python still
    shows "" in os.environ, but CUDA sees no variable and uses every GPU). Found in work order W01, 2026-11-21.
    """
    os.environ["CUDA_VISIBLE_DEVICES"] = HIDDEN
    os.environ.setdefault("ORT_DISABLE_GPU", "1")


def gpu_is_hidden() -> bool:
    """True if force_cpu() was applied in this process."""
    return os.environ.get("CUDA_VISIBLE_DEVICES") == HIDDEN


def require_gpu_ticket(ticket: str | None) -> None:
    """GPU stages need an explicit go-ahead: pass --gpu-ok on the command line only when no other job holds the GPU.

    Raises SystemExit when the ticket is missing, so a GPU stage can never start by accident.
    """
    if ticket != "yes":
        raise SystemExit("GPU stage: start it only when the GPU is free, with --gpu-ok yes (one GPU job at a time)")
