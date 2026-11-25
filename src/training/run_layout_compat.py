"""Backward-compatible readers for run artifacts.

Supports both legacy layout (artifacts/training/<run_id>/) and
new layout (artifacts/training/runs/<run_uid>/).
"""

from __future__ import annotations

import json
from pathlib import Path


def load_run_config(run_dir: Path) -> dict:
    """Load run config from either new or legacy layout.

    New layout: run_dir/config/resolved.json
    Legacy: run_dir/config.json
    """
    new_path = run_dir / "config" / "resolved.json"
    legacy_path = run_dir / "config.json"

    if new_path.exists():
        with new_path.open() as f:
            return json.load(f)
    if legacy_path.exists():
        with legacy_path.open() as f:
            return json.load(f)
    raise FileNotFoundError(
        f"Run config not found in {run_dir}. Tried: {new_path}, {legacy_path}"
    )


def list_checkpoint_dirs(run_dir: Path) -> list[tuple[str, Path]]:
    """List step checkpoint directories for either layout.

    New layout: checkpoints/step/000050/ -> (step_50, path).
    Legacy: checkpoints/step_50/ -> (step_50, path).

    Returns:
        List of (checkpoint_name, checkpoint_path) tuples, sorted by step number.
    """
    checkpoints_dir = run_dir / "checkpoints"
    if not checkpoints_dir.is_dir():
        return []

    result: list[tuple[str, Path]] = []
    new_step_dir = checkpoints_dir / "step"

    if new_step_dir.is_dir():
        for child in sorted(new_step_dir.iterdir()):
            if child.is_dir():
                step_num = int(child.name.lstrip("0") or "0")
                result.append((f"step_{step_num}", child))
    else:
        for child in sorted(checkpoints_dir.iterdir()):
            if child.is_dir() and child.name.startswith("step_"):
                result.append((child.name, child))

    return result


def get_metrics_path(run_dir: Path) -> Path:
    """Get metrics file path for either layout.

    New layout: run_dir/metrics/train.jsonl
    Legacy: run_dir/metrics.jsonl
    """
    new_path = run_dir / "metrics" / "train.jsonl"
    legacy_path = run_dir / "metrics.jsonl"

    if new_path.exists():
        return new_path
    return legacy_path


def get_inputs_path(run_dir: Path, resume_count: int = 0) -> Path:
    """Return the original or numbered resume attempt's input provenance path."""
    meta = run_dir / "meta"
    if resume_count == 0:
        return meta / "inputs.json"
    return meta / "resume" / f"{resume_count:06d}" / "inputs.json"


def get_tokenizer_dir(run_dir: Path) -> Path:
    """Get tokenizer directory (same in both layouts)."""
    return run_dir / "tokenizer"


def is_new_layout(run_dir: Path) -> bool:
    """Check if run_dir uses the new layout."""
    return (run_dir / "config" / "resolved.json").exists() or (
        run_dir / "meta" / "run.json"
    ).exists()
