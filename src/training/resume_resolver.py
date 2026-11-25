"""Resolve and validate training resume checkpoints under a run directory."""

from __future__ import annotations

import json
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from training.checkpoint_loader import validate_local_checkpoint_model_files
from training.run_layout_compat import load_run_config
from training.restart_state import TrainerRestartState, load_restart_state
from training.run_config import RunConfig

# Valid status values for meta/run.json and index JSON files.
RUN_STATUS_RUNNING = "running"
RUN_STATUS_RESUMING = "resuming"
RUN_STATUS_SUCCESS = "success"
RUN_STATUS_FAILED = "failed"
RUN_STATUS_PREEMPTED = "preempted"

VALID_RUN_STATUSES = frozenset(
    {
        RUN_STATUS_RUNNING,
        RUN_STATUS_RESUMING,
        RUN_STATUS_SUCCESS,
        RUN_STATUS_FAILED,
        RUN_STATUS_PREEMPTED,
    }
)


@dataclass(frozen=True)
class ResolvedResumeCheckpoint:
    """Paths and parsed state for resuming training."""

    checkpoint_dir: Path
    step: int
    restart_state: TrainerRestartState
    resume_manifest: dict[str, Any] | None


def _read_json(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, dict):
        raise ValueError(f"Expected JSON object in {path}")
    return data


class NoLocalResumeCheckpoint(FileNotFoundError):
    """No local checkpoint was found to validate for the selected run."""


def _checkpoint_location(checkpoint_dir: Path) -> tuple[Path, int | None]:
    parent = checkpoint_dir.parent
    if parent.name == "checkpoints":
        step_name = checkpoint_dir.name.removeprefix("step_")
        if step_name != checkpoint_dir.name and step_name.isdecimal():
            return parent.parent, int(step_name)
    elif parent.parent.name == "checkpoints":
        if parent.name == "step" and checkpoint_dir.name.isdecimal():
            return parent.parent.parent, int(checkpoint_dir.name)
        if parent.name == "resume" and checkpoint_dir.name in {"latest", "prev"}:
            return parent.parent.parent, None
    raise ValueError(f"Invalid local step checkpoint path: {checkpoint_dir}")


def checkpoint_run_dir(checkpoint_dir: Path) -> Path:
    """Identify the run named by a canonical or legacy checkpoint path."""
    run_dir, _ = _checkpoint_location(checkpoint_dir.absolute())
    return run_dir


def validate_owned_checkpoint(
    run_dir: Path, checkpoint_dir: Path
) -> tuple[Path, int | None]:
    """Resolve aliases and require the checkpoint to belong to the selected run."""
    requested_run, requested_step = _checkpoint_location(checkpoint_dir.absolute())
    resolved_dir = checkpoint_dir.resolve()
    actual_run, actual_step = _checkpoint_location(resolved_dir)
    if requested_run.resolve() != run_dir.resolve() or actual_run != run_dir.resolve():
        raise ValueError(
            f"Checkpoint {checkpoint_dir} does not belong to run {run_dir}"
        )
    if requested_step is not None and requested_step != actual_step:
        raise ValueError(
            f"Checkpoint path {checkpoint_dir} points to a different step: {resolved_dir}"
        )
    return resolved_dir, actual_step


def local_step_checkpoint_dirs(run_dir: Path) -> list[tuple[int, Path]]:
    """List both local step layouts in numeric order, preferring canonical on ties."""
    checkpoints = run_dir / "checkpoints"
    steps: list[tuple[int, Path]] = []
    for path in list(checkpoints.glob("step_*")) + list(
        (checkpoints / "step").glob("*")
    ):
        name = (
            path.name.removeprefix("step_") if path.parent == checkpoints else path.name
        )
        if name.isdecimal() and path.is_dir():
            steps.append((int(name), path))
    return sorted(steps, key=lambda entry: (entry[0], entry[1].parent != checkpoints))


def load_checkpoint_restart_state(
    checkpoint_dir: Path, *, expected_step: int | None, required: bool
) -> TrainerRestartState | None:
    """Check step agreement and load the restart state if present or required."""
    meta = checkpoint_dir / "meta.json"
    restart = checkpoint_dir / "restart_state.pt"
    steps = {} if expected_step is None else {"checkpoint path": expected_step}
    if required or meta.exists():
        step = _read_json(meta).get("step")
        if step is not None:
            steps["meta.json"] = step
    state = None
    if required or restart.exists():
        state = load_restart_state(restart)
        steps["restart_state.pt"] = state.step
    if any(type(step) is not int or step < 0 for step in steps.values()):
        raise ValueError(f"Invalid checkpoint step at {checkpoint_dir}: {steps}")
    if len(set(steps.values())) > 1:
        raise ValueError(f"Checkpoint step mismatch at {checkpoint_dir}: {steps}")
    return state


def _select_local_resume_checkpoint(run_dir: Path) -> Path:
    """Pick the checkpoint an automatic resume continues from.

    The newest step directory that holds a restart state wins. The
    ``resume/latest`` alias is promoted on its own cadence and can lag behind,
    and a later directory without a restart state is an interrupted save, so
    neither decides the choice. The alias and bare step directories remain as
    fallbacks so that an incomplete checkpoint is reported, not skipped.
    """
    ckpts = local_step_checkpoint_dirs(run_dir)
    complete = [path for _, path in ckpts if (path / "restart_state.pt").is_file()]
    if complete:
        return complete[-1]
    resume_latest = run_dir / "checkpoints" / "resume" / "latest"
    if resume_latest.is_dir():
        return resume_latest
    if ckpts:
        return ckpts[-1][1]
    raise NoLocalResumeCheckpoint(
        f"No local step checkpoints under {run_dir}/checkpoints"
    )


def resolve_latest_checkpoint_dir(run_dir: Path) -> Path:
    """Resolve the newest resumable checkpoint directory owned by this run."""
    checkpoint_dir, _ = validate_owned_checkpoint(
        run_dir, _select_local_resume_checkpoint(run_dir)
    )
    return checkpoint_dir


def load_resume_bundle_for_run_dir(
    run_dir: Path,
    *,
    checkpoint_dir: Path | None = None,
    expects_adapter: bool | None = None,
) -> ResolvedResumeCheckpoint:
    """Load a complete local resume checkpoint owned by the selected run."""
    candidate = (
        checkpoint_dir
        if checkpoint_dir is not None
        else _select_local_resume_checkpoint(run_dir)
    )
    ckpt_dir, path_step = validate_owned_checkpoint(run_dir, candidate)
    validate_local_checkpoint_model_files(ckpt_dir, expects_adapter=expects_adapter)
    restart_state = load_checkpoint_restart_state(
        ckpt_dir, expected_step=path_step, required=True
    )
    assert restart_state is not None
    manifest_path = ckpt_dir / "resume_manifest.json"
    manifest: dict[str, Any] | None = None
    if manifest_path.is_file():
        try:
            manifest = _read_json(manifest_path)
        except Exception:
            manifest = None
    return ResolvedResumeCheckpoint(
        checkpoint_dir=ckpt_dir,
        step=restart_state.step,
        restart_state=restart_state,
        resume_manifest=manifest,
    )


def reject_later_checkpoints(run_dir: Path, resume_step: int) -> None:
    """Reject continuation that would overwrite a later resumable checkpoint.

    Metrics are logged every optimizer step and checkpoints only periodically,
    so a run interrupted between checkpoints has metric rows after its newest
    checkpoint. That is the ordinary state to resume from and is not rejected.
    A later step directory without ``restart_state.pt`` is an interrupted save:
    the restart state is written after the weights, and such a directory cannot
    be resumed from, so it does not block continuing from the previous one.
    """
    for step, path in reversed(local_step_checkpoint_dirs(run_dir)):
        if step > resume_step and (path / "restart_state.pt").is_file():
            raise ValueError(
                f"Cannot resume from step {resume_step}: later checkpoint at step {step} ({path})"
            )


def configs_compatible_for_resume(
    on_disk_config: dict[str, Any], incoming: dict[str, Any]
) -> tuple[bool, list[str]]:
    """Compare resolved recipes, allowing only checkpoint/diagnostic placement changes.

    Normalizing through RunConfig handles missing optional defaults and retired
    inert fields without silently ignoring unknown settings. Scientific settings,
    measurement schedules, and stopping budgets must stay fixed within one UID.
    """
    resolved: list[dict[str, Any]] = []
    for label, payload in (("on-disk", on_disk_config), ("incoming", incoming)):
        if not isinstance(payload, dict):
            return False, [f"{label} config must be a JSON object"]
        try:
            resolved.append(RunConfig.from_dict(payload).to_dict())
        except (TypeError, ValueError) as exc:
            return False, [f"invalid {label} config: {exc}"]

    # These affect artifact placement/cost, not the optimization or measured data.
    operational_fields = {
        "checkpoint_every_optimizer_steps",
        "resume_checkpoint_every_optimizer_steps",
        "ff_rank_metric_svd_device",
    }
    disk, requested = resolved
    reasons = [
        f"mismatch {key}: disk={disk[key]!r} incoming={requested[key]!r}"
        for key in sorted(disk)
        if key not in operational_fields and disk[key] != requested[key]
    ]
    return not reasons, reasons


def write_resume_manifest(
    _run_dir: Path,
    *,
    checkpoint_dir: Path,
    step: int,
    reason: str,
    extra: dict[str, Any] | None = None,
) -> Path:
    """Write ``resume_manifest.json`` inside the immutable step checkpoint directory.

    Keeping the manifest next to ``restart_state.pt`` avoids ``mkdir`` races on the
    ``checkpoints/resume/latest`` symlink target during promotion.
    """
    ckpt = Path(checkpoint_dir).resolve()
    payload: dict[str, Any] = {
        "step": int(step),
        "checkpoint_dir": str(ckpt),
        "reason": reason,
    }
    if extra:
        payload.update(extra)
    path = ckpt / "resume_manifest.json"
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path


def promote_resume_latest(
    run_dir: Path,
    *,
    checkpoint_dir: Path,
    step: int,
    reason: str,
) -> None:
    """Point ``checkpoints/resume/latest`` at ``checkpoint_dir`` and write manifest.

    Uses a symlink to the immutable step checkpoint directory when possible.
    """
    run_dir = Path(run_dir)
    resume_root = run_dir / "checkpoints" / "resume"
    resume_root.mkdir(parents=True, exist_ok=True)
    ckpt = Path(checkpoint_dir).resolve()

    prev = resume_root / "prev"
    latest = resume_root / "latest"
    if latest.exists() or latest.is_symlink():
        if prev.exists() or prev.is_symlink():
            if prev.is_symlink() or prev.is_dir():
                prev.unlink()
        try:
            latest.rename(prev)
        except OSError:
            if latest.is_symlink():
                latest.unlink()
            elif latest.is_dir():
                shutil.rmtree(latest)

    try:
        latest.symlink_to(ckpt, target_is_directory=True)
    except OSError:
        # Fallback: copy manifest only
        latest.mkdir(parents=True, exist_ok=True)
    write_resume_manifest(run_dir, checkpoint_dir=ckpt, step=step, reason=reason)


def update_meta_resume_fields(
    run_paths: Any,
    *,
    latest_checkpoint_dir: str | None,
    latest_step: int | None,
    resume_count_increment: int = 0,
    last_preemption_signal: int | None = None,
) -> None:
    """Merge resume-related fields into ``meta/run.json``."""
    path = run_paths.meta_dir / "run.json"
    if not path.exists():
        return
    with path.open(encoding="utf-8") as f:
        data = json.load(f)
    if latest_checkpoint_dir is not None:
        data["latest_checkpoint_dir"] = latest_checkpoint_dir
    if latest_step is not None:
        data["latest_resume_step"] = int(latest_step)
    if last_preemption_signal is not None:
        data["last_preemption_signal"] = int(last_preemption_signal)
    if resume_count_increment:
        data["resume_count"] = int(data.get("resume_count", 0)) + int(
            resume_count_increment
        )
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def load_run_config_dict(run_dir: Path) -> dict[str, Any]:
    """Load resolved config from a run directory."""
    return dict(load_run_config(Path(run_dir)))
