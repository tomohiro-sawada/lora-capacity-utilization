"""Run UID generation and path layout for training artifacts.

Provides immutable run_uid-based directory structure and helpers for
checkpoint naming and index mapping. Shared by run_train and
RunArtifactWriter.
"""

from __future__ import annotations

import hashlib
import json
import random
import string
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from training.run_config import RunConfig


def generate_run_uid() -> str:
    """Generate a unique run identifier (UTC timestamp + random suffix)."""
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    suffix = "".join(random.choices(string.ascii_lowercase + string.digits, k=8))
    return f"{ts}_{suffix}"


def zero_pad_step(step: int, width: int = 6) -> str:
    """Format step number with zero-padding for lexical sort."""
    return str(step).zfill(width)


def config_hash(config_dict: dict[str, Any]) -> str:
    """Stable hash of config dict for skip-existing / dedup."""
    canonical = json.dumps(RunConfig.config_hash_payload(config_dict), sort_keys=True)
    return hashlib.sha256(canonical.encode()).hexdigest()[:16]


@dataclass(frozen=True)
class RunPaths:
    """Canonical paths for a training run under output_root/runs/<run_uid>/."""

    output_root: Path
    run_uid: str
    pretty_name: str

    @property
    def run_dir(self) -> Path:
        return self.output_root / "runs" / self.run_uid

    @property
    def meta_dir(self) -> Path:
        return self.run_dir / "meta"

    @property
    def config_dir(self) -> Path:
        return self.run_dir / "config"

    @property
    def metrics_dir(self) -> Path:
        return self.run_dir / "metrics"

    @property
    def checkpoints_dir(self) -> Path:
        return self.run_dir / "checkpoints"

    @property
    def tokenizer_dir(self) -> Path:
        return self.run_dir / "tokenizer"

    @property
    def analysis_dir(self) -> Path:
        return self.run_dir / "analysis"

    @property
    def external_dir(self) -> Path:
        return self.run_dir / "external"

    @property
    def wandb_dir(self) -> Path:
        return self.external_dir / "wandb"

    @property
    def logs_dir(self) -> Path:
        return self.run_dir / "logs"

    def step_checkpoint_dir(self, step: int) -> Path:
        """Path for step checkpoint (e.g., checkpoints/step/000050)."""
        return self.checkpoints_dir / "step" / zero_pad_step(step)

    def mkdirs(self) -> None:
        """Create all canonical subdirs."""
        for d in (
            self.meta_dir,
            self.config_dir,
            self.metrics_dir,
            self.checkpoints_dir,
            self.tokenizer_dir,
            self.external_dir,
            self.logs_dir,
        ):
            d.mkdir(parents=True, exist_ok=True)
        (self.checkpoints_dir / "step").mkdir(exist_ok=True)
        (self.checkpoints_dir / "resume").mkdir(parents=True, exist_ok=True)


# --- Index mapping format ---


def index_by_pretty_name_path(output_root: Path, pretty_name: str) -> Path:
    """Path for index/by_pretty_name/<pretty_name>.json."""
    # Sanitize pretty_name for filesystem (replace __ with _ for path safety)
    safe = pretty_name.replace("/", "_")
    return output_root / "index" / "by_pretty_name" / f"{safe}.json"


def write_pretty_name_index(
    output_root: Path,
    pretty_name: str,
    run_uid: str,
    run_dir: Path,
    *,
    status: str = "running",
    latest_checkpoint_dir: str | None = None,
    latest_resume_step: int | None = None,
) -> None:
    """Write index/by_pretty_name/<pretty_name>.json mapping."""
    path = index_by_pretty_name_path(output_root, pretty_name)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = {
        "run_uid": run_uid,
        "run_dir": str(run_dir),
        "pretty_name": pretty_name,
        "status": status,
        "latest_checkpoint_dir": latest_checkpoint_dir,
        "latest_resume_step": latest_resume_step,
    }
    with path.open("w") as f:
        json.dump(data, f, indent=2)


def index_by_config_hash_path(output_root: Path, cfg_hash: str) -> Path:
    """Path for index/by_config_hash/<hash>.json."""
    return output_root / "index" / "by_config_hash" / f"{cfg_hash}.json"


def write_config_hash_index(
    output_root: Path,
    cfg_hash: str,
    run_uid: str,
    pretty_name: str,
    status: str,
) -> None:
    """Write index/by_config_hash/<hash>.json for skip-existing."""
    path = index_by_config_hash_path(output_root, cfg_hash)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = {
        "config_hash": cfg_hash,
        "run_uid": run_uid,
        "pretty_name": pretty_name,
        "status": status,
    }
    with path.open("w") as f:
        json.dump(data, f, indent=2)


def resolve_run_dir_from_index(output_root: Path, pretty_name: str) -> Path | None:
    """Resolve run_dir from index/by_pretty_name if it exists."""
    path = index_by_pretty_name_path(output_root, pretty_name)
    if not path.exists():
        return None
    with path.open() as f:
        data = json.load(f)
    return Path(data["run_dir"])


# --- Metadata file writers ---


def write_run_meta(
    run_paths: RunPaths,
    *,
    status: str = "running",
    slurm_job_id: str | None = None,
    slurm_array_job_id: str | None = None,
    slurm_array_task_id: str | None = None,
    created_at: str | None = None,
    latest_checkpoint_dir: str | None = None,
    latest_resume_step: int | None = None,
    resume_count: int = 0,
    slurm_restart_count: int = 0,
    artifact_marker: dict[str, str] | None = None,
) -> None:
    """Write meta/run.json with identity and status."""
    from datetime import datetime, timezone

    from training.run_artifact_marker import ARTIFACT_MARKER_META_KEY

    data = {
        "run_uid": run_paths.run_uid,
        "pretty_name": run_paths.pretty_name,
        "created_at": created_at or datetime.now(timezone.utc).isoformat(),
        "status": status,
        "slurm_job_id": slurm_job_id,
        "slurm_array_job_id": slurm_array_job_id,
        "slurm_array_task_id": slurm_array_task_id,
        "latest_checkpoint_dir": latest_checkpoint_dir,
        "latest_resume_step": latest_resume_step,
        "resume_count": int(resume_count),
        "slurm_restart_count": int(slurm_restart_count),
    }
    if artifact_marker is not None:
        data[ARTIFACT_MARKER_META_KEY] = artifact_marker
    path = run_paths.meta_dir / "run.json"
    with path.open("w") as f:
        json.dump(data, f, indent=2)


def write_git_meta(
    run_paths: RunPaths,
    *,
    git_commit: str | None,
    git_branch: str | None,
    git_is_dirty: bool,
    directory: Path | None = None,
) -> None:
    """Write git.json with version control info.

    The default location is ``meta/``, which describes the original attempt.
    A resume passes its own attempt directory so the original record survives.
    """
    data = {
        "commit": git_commit,
        "branch": git_branch,
        "is_dirty": git_is_dirty,
    }
    path = (directory or run_paths.meta_dir) / "git.json"
    with path.open("w") as f:
        json.dump(data, f, indent=2)


def write_env_meta(
    run_paths: RunPaths,
    *,
    hostname: str,
    python_version: str,
    torch_version: str | None = None,
    cuda_version: str | None = None,
    directory: Path | None = None,
) -> None:
    """Write env.json with runtime environment info (see ``write_git_meta``)."""
    data = {
        "hostname": hostname,
        "python_version": python_version,
        "torch_version": torch_version,
        "cuda_version": cuda_version,
    }
    path = (directory or run_paths.meta_dir) / "env.json"
    with path.open("w") as f:
        json.dump(data, f, indent=2)


def update_run_status(run_paths: RunPaths, status: str) -> None:
    """Update the status field in meta/run.json."""
    path = run_paths.meta_dir / "run.json"
    if not path.exists():
        return
    with path.open() as f:
        data = json.load(f)
    data["status"] = status
    with path.open("w") as f:
        json.dump(data, f, indent=2)
