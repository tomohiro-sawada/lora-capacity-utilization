"""Best-effort failure artifacts for training runs.

Writes structured JSON plus full traceback under the run directory so early
crashes (OOM during model load, etc.) leave evidence even when WandB or SLURM
logs are hard to find.
"""

from __future__ import annotations

import json
import os
import socket
import traceback
from typing import Any

from training.run_paths import RunPaths

_TRACEBACK_TAIL_CHARS = 2000


def _cuda_mem_snapshot() -> dict[str, Any] | None:
    """Return a small CUDA memory dict if torch CUDA is available."""
    try:
        import torch

        if not torch.cuda.is_available():
            return None
        return {
            "allocated_bytes": int(torch.cuda.memory_allocated()),
            "reserved_bytes": int(torch.cuda.memory_reserved()),
            "device": torch.cuda.get_device_name(torch.cuda.current_device()),
        }
    except Exception:
        return None


def write_failure_capsule(
    run_paths: RunPaths,
    *,
    exc: BaseException,
    phase: str | None = None,
    extra: dict[str, Any] | None = None,
) -> None:
    """Write ``meta/failure.json`` and ``logs/traceback.txt`` (never raises)."""
    try:
        run_paths.meta_dir.mkdir(parents=True, exist_ok=True)
        run_paths.logs_dir.mkdir(parents=True, exist_ok=True)

        tb_full = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))
        tb_tail = tb_full[-_TRACEBACK_TAIL_CHARS:]

        try:
            host = socket.gethostname()
        except Exception:
            host = os.environ.get("HOSTNAME")

        payload: dict[str, Any] = {
            "error_type": type(exc).__name__,
            "error_message": str(exc),
            "phase": phase,
            "traceback_tail": tb_tail,
            "hostname": host,
            "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
            "slurm_array_job_id": os.environ.get("SLURM_ARRAY_JOB_ID"),
            "slurm_array_task_id": os.environ.get("SLURM_ARRAY_TASK_ID"),
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "run_uid": run_paths.run_uid,
            "pretty_name": run_paths.pretty_name,
            "cuda_mem": _cuda_mem_snapshot(),
        }
        if extra:
            payload["extra"] = extra

        failure_path = run_paths.meta_dir / "failure.json"
        with failure_path.open("w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)

        tb_path = run_paths.logs_dir / "traceback.txt"
        tb_path.write_text(tb_full, encoding="utf-8")
    except Exception:
        return
