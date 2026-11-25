"""Metric logging abstractions (file + optional WandB).

Design goal:
- Keep core training loop pure-ish and testable by logging through an injected
  interface.
- Preserve the existing on-disk metrics format (metrics.jsonl) as the canonical
  record for downstream analysis.
"""

from __future__ import annotations

import math
import os
import re
import socket
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from training.run_config import RunConfig
from training.run_id import policy_slug_from_policy_id, rank_penalty_ramp_suffix


class MetricsLogger(Protocol):
    """Protocol for metric logging backends."""

    def log_metrics(self, record: dict[str, Any]) -> None:
        """Log one metrics record (already JSON-serializable)."""

    def log_file(self, path: Path, *, name: str) -> None:
        """Optionally log a file artifact (best-effort)."""

    def finish(self) -> None:
        """Finalize/flush the backend (best-effort)."""


class NoOpMetricsLogger:
    """No-op implementation used when WandB is disabled."""

    def log_metrics(self, record: dict[str, Any]) -> None:
        del record

    def log_file(self, path: Path, *, name: str) -> None:
        del path, name

    def finish(self) -> None:
        return


def _safe_exp(x: float) -> float:
    """Compute exp(x) safely for logging."""
    try:
        return float(math.exp(x))
    except OverflowError:
        return float("inf")


def _try_run_git(project_root: Path, args: list[str]) -> str | None:
    """Run a git command and return stdout (stripped) or None."""
    try:
        out = subprocess.check_output(
            ["git", *args],
            cwd=str(project_root),
            stderr=subprocess.DEVNULL,
            text=True,
        )
        return out.strip() if out.strip() else None
    except Exception:
        return None


def collect_run_metadata(
    *,
    project_root: Path,
    run_id: str,
    config: RunConfig,
    cli_args: list[str],
) -> dict[str, Any]:
    """Collect lightweight metadata for WandB config."""
    git_commit = _try_run_git(project_root, ["rev-parse", "HEAD"])
    git_branch = _try_run_git(project_root, ["rev-parse", "--abbrev-ref", "HEAD"])
    is_dirty = _try_run_git(project_root, ["status", "--porcelain"])
    slurm_job_id = os.environ.get("SLURM_JOB_ID")
    slurm_array_job_id = os.environ.get("SLURM_ARRAY_JOB_ID")
    slurm_array_task_id = os.environ.get("SLURM_ARRAY_TASK_ID")

    return {
        # Identity / provenance
        "run_id": run_id,
        "args": list(cli_args),
        "git_commit": git_commit,
        "git_branch": git_branch,
        "git_is_dirty": bool(is_dirty),
        # Runtime environment
        "hostname": socket.gethostname(),
        "python_version": sys.version.split()[0],
        "slurm_job_id": slurm_job_id,
        "slurm_array_job_id": slurm_array_job_id,
        "slurm_array_task_id": slurm_array_task_id,
        "wandb_api_key_present": bool(os.environ.get("WANDB_API_KEY")),
        # Training config (canonical)
        **config.to_dict(),
    }


@dataclass(frozen=True)
class WandbRunSpec:
    """Resolved WandB settings for a run."""

    enabled: bool
    project: str
    entity: str | None
    group: str | None
    name: str | None
    tags: list[str]
    mode: str | None
    dir: Path
    run_uid: str | None = None
    metrics_path: Path | None = None  # Path to metrics/train.jsonl


def resolve_wandb_run_spec(
    *,
    enabled: bool,
    project_root: Path,
    run_output_dir: Path,
    run_id: str,
    config: RunConfig,
    wandb_project: str | None,
    wandb_entity: str | None,
    wandb_group: str | None,
    wandb_name: str | None,
    wandb_tags: list[str] | None,
    wandb_mode: str | None,
    run_uid: str | None = None,
) -> WandbRunSpec:
    """Resolve WandB init settings from CLI/env/conventions.

    Args:
        run_output_dir: The run directory (artifacts/training/runs/<run_uid>/).
        run_id: The pretty name (human-readable run identifier).
        run_uid: Optional unique run UID (used for W&B id for dedup).
    """
    # Determine wandb dir: use external/wandb for new layout, wandb for legacy
    wandb_dir = run_output_dir / "external" / "wandb"
    if (
        not (run_output_dir / "external").exists()
        and (run_output_dir / "wandb").exists()
    ):
        # Legacy fallback
        wandb_dir = run_output_dir / "wandb"

    # Determine metrics path: new layout uses metrics/train.jsonl
    metrics_path = run_output_dir / "metrics" / "train.jsonl"
    if not (run_output_dir / "metrics").exists():
        # Legacy fallback
        metrics_path = run_output_dir / "metrics.jsonl"

    if not enabled:
        return WandbRunSpec(
            enabled=False,
            project="(disabled)",
            entity=None,
            group=None,
            name=None,
            tags=[],
            mode=None,
            dir=wandb_dir,
            run_uid=run_uid,
            metrics_path=metrics_path,
        )

    # Project: explicit CLI > env > repository directory name
    env_project = os.environ.get("WANDB_PROJECT")
    project = wandb_project or env_project or project_root.name.replace("_", "-")

    # Entity: explicit CLI > env
    entity = wandb_entity or os.environ.get("WANDB_ENTITY")

    # Group: explicit CLI > stable cluster key (seedless)
    if wandb_group is not None:
        group = wandb_group
    else:
        # Group seeds together; separate FF vs LoRA and per-rank.
        base = (
            config.base_model_id.split("/")[-1]
            if "/" in config.base_model_id
            else config.base_model_id
        )
        dataset = config.fine_tuning_dataset_id.split("/")[-1].replace("-", "_")[:20]
        policy_slug = policy_slug_from_policy_id(config.trainable_parameter_policy)
        method = config.adaptation_method
        if method == "lora":
            method = f"lora_r{config.lora_rank}_a{int(round(config.lora_alpha or 0.0))}"
        group = (
            f"{base}__{dataset}__ctx{config.context_length_tokens}"
            f"__{policy_slug}__{method}"
        )
        ramp = rank_penalty_ramp_suffix(config)
        if ramp:
            group = f"{group}{ramp}"
        if config.rank_penalty_type != "none":
            type_slug = (
                "ent"
                if config.rank_penalty_type == "entropy"
                else config.rank_penalty_type
            )
            w_str = f"{config.rank_penalty_weight:.4g}".replace(".", "p")
            group = f"{group}__pen-{type_slug}_w{w_str}"

    # Name: explicit CLI > run_id (+ job id if available)
    if wandb_name is not None:
        name = wandb_name
    else:
        job_id = os.environ.get("SLURM_JOB_ID")
        name = f"{run_id}__job{job_id}" if job_id else run_id

    # Tags: explicit CLI > auto tags
    if wandb_tags is not None:
        tags = list(wandb_tags)
    else:
        tags = [
            f"method-{config.adaptation_method}",
            f"policy-{config.trainable_parameter_policy}",
            f"ctx-{config.context_length_tokens}",
            f"lr-{config.learning_rate}",
            f"seed-{config.random_seed}",
            f"dataset-{config.fine_tuning_dataset_id.split('/')[-1]}",
            f"base-{config.base_model_id.split('/')[-1]}",
        ]
        if config.adaptation_method == "lora":
            tags.extend(
                [
                    f"lora-r{config.lora_rank}",
                    f"lora-a{int(round(config.lora_alpha or 0.0))}",
                    f"lora-dropout{config.lora_dropout}",
                ]
            )
        if config.rank_penalty_type != "none":
            tags.append(f"rank-penalty-{config.rank_penalty_type}")
            tags.append(
                f"rank-penalty-w{config.rank_penalty_weight:.4g}".replace(".", "p")
            )
        if config.rank_penalty_warmup_steps > 0 and config.rank_penalty_type != "none":
            tags.append(f"rank-penalty-ramp-{config.rank_penalty_schedule_type}")
            tags.append(f"rank-penalty-warmup-{config.rank_penalty_warmup_steps}")
        if os.environ.get("SLURM_JOB_ID"):
            tags.append(f"slurm-job-{os.environ['SLURM_JOB_ID']}")
        if run_uid:
            tags.append(f"run-uid-{run_uid[:16]}")

    return WandbRunSpec(
        enabled=True,
        project=project,
        entity=entity,
        group=group,
        name=name,
        tags=tags,
        mode=wandb_mode or os.environ.get("WANDB_MODE"),
        dir=wandb_dir,
        run_uid=run_uid,
        metrics_path=metrics_path,
    )


class WandbMetricsLogger:
    """WandB-backed metrics logger with stable key mapping."""

    def __init__(
        self,
        *,
        spec: WandbRunSpec,
        project_root: Path,
        run_id: str,
        config: RunConfig,
        cli_args: list[str],
        run_uid: str | None = None,
    ) -> None:
        if not spec.enabled:
            raise ValueError("WandbMetricsLogger requires enabled WandbRunSpec")

        try:
            import wandb
        except ModuleNotFoundError as exc:
            if exc.name != "wandb":
                raise
            raise RuntimeError(
                "W&B logging requires the optional `wandb` extra. "
                "Install it with `uv sync --locked --extra wandb` or use `--no-wandb`."
            ) from exc

        spec.dir.mkdir(parents=True, exist_ok=True)
        metadata = collect_run_metadata(
            project_root=project_root,
            run_id=run_id,
            config=config,
            cli_args=cli_args,
        )
        # Include run_uid in metadata for traceability
        if run_uid or spec.run_uid:
            metadata["run_uid"] = run_uid or spec.run_uid

        self._wandb = wandb
        self._run = wandb.init(
            project=spec.project,
            entity=spec.entity,
            group=spec.group,
            name=spec.name,
            tags=spec.tags,
            dir=str(spec.dir),
            config=metadata,
            mode=spec.mode,
            # Use run_uid as W&B id for dedup (if resuming same run_uid)
            id=spec.run_uid if spec.run_uid else None,
            resume="allow" if spec.run_uid else None,
        )
        self._run_id = run_id
        self._run_uid = run_uid or spec.run_uid
        self._spec = spec
        self._log_errors_total = 0

        # Make scheduler choices visible without digging into config JSON.
        # These are intentionally distinct: LR schedule affects optimizer LR,
        # while rank-penalty schedule affects objective weighting.
        try:
            self._run.summary["lr_schedule/type"] = config.lr_schedule_type
            self._run.summary["lr_schedule/warmup_steps"] = int(config.warmup_steps)
            self._run.summary["lr_schedule/total_optimizer_steps"] = (
                int(config.lr_schedule_total_optimizer_steps)
                if config.lr_schedule_total_optimizer_steps is not None
                else None
            )
            self._run.summary["lr_schedule/min_ratio"] = float(config.lr_min_ratio)
            self._run.summary["rank_penalty_schedule/type"] = (
                config.rank_penalty_schedule_type
            )
            self._run.summary["rank_penalty_schedule/warmup_steps"] = int(
                config.rank_penalty_warmup_steps
            )
            self._run.summary["rank_penalty_schedule/start_step"] = int(
                config.rank_penalty_start_step
            )
            self._run.summary["rank_penalty_schedule/initial_weight"] = (
                float(config.rank_penalty_initial_weight)
                if config.rank_penalty_initial_weight is not None
                else None
            )
            self._run.summary["rank_penalty_geometry/type"] = (
                config.rank_penalty_geometry_type
            )
            self._run.summary["rank_penalty_geometry/e_on"] = float(
                config.rank_penalty_geometry_e_on
            )
            self._run.summary["rank_penalty_geometry/e_full"] = float(
                config.rank_penalty_geometry_e_full
            )
            self._run.summary["rank_penalty_geometry/alpha"] = float(
                config.rank_penalty_geometry_alpha
            )
            self._run.summary["rank_penalty_geometry/aggregate"] = (
                config.rank_penalty_geometry_aggregate
            )
            self._run.summary["rank_penalty_geometry/detach"] = bool(
                config.rank_penalty_geometry_detach
            )
        except Exception:
            pass

    def mark_run_failed(
        self,
        *,
        phase: str,
        exc: BaseException,
        traceback_text: str,
    ) -> None:
        """Set WandB summary fields so failed runs are visible (best-effort)."""
        try:
            tail = (
                traceback_text[-2000:] if len(traceback_text) > 2000 else traceback_text
            )
            self._run.summary["run/status"] = "failed"
            self._run.summary["run/failure_phase"] = phase
            self._run.summary["run/error_type"] = type(exc).__name__
            self._run.summary["run/error_message"] = str(exc)[:2000]
            self._run.summary["run/traceback_tail"] = tail
        except Exception:
            return

    def log_metrics(self, record: dict[str, Any]) -> None:
        # Map existing JSONL keys to W&B metric namespaces, while preserving the
        # on-disk metrics format.
        step = record.get("step")
        mapped: dict[str, Any] = {}

        if "train_loss_raw" in record:
            mapped["train/loss_raw"] = record["train_loss_raw"]
            mapped["train/ppl_raw"] = _safe_exp(float(record["train_loss_raw"]))
        if "train_loss_ema" in record:
            mapped["train/loss_ema"] = record["train_loss_ema"]
            mapped["train/ppl_ema"] = _safe_exp(float(record["train_loss_ema"]))
        if "tokens_seen" in record:
            mapped["train/tokens_seen"] = record["tokens_seen"]
        if "val_loss" in record:
            mapped["val/loss"] = record["val_loss"]
            loss = record["val_loss"]
            mapped["val/ppl"] = _safe_exp(float(loss)) if loss is not None else None
        if "val_status" in record:
            mapped["val/status"] = record["val_status"]
        if "val_tokens" in record:
            mapped["val/tokens"] = record["val_tokens"]
        if "control_loss" in record:
            mapped["control/loss"] = record["control_loss"]
        if "control_ppl" in record:
            mapped["control/ppl"] = record["control_ppl"]
        if "control_tokens" in record:
            mapped["control/tokens"] = record["control_tokens"]
        if "control_status" in record:
            mapped["control/status"] = record["control_status"]

        if "objective_total" in record:
            mapped["train/objective_total"] = record["objective_total"]
        if "rank_penalty" in record:
            mapped["train/rank_penalty_weighted"] = record["rank_penalty"]
        if "rank_penalty_unweighted" in record:
            mapped["train/rank_penalty_unweighted"] = record["rank_penalty_unweighted"]
        if "rank_penalty_weight_effective" in record:
            mapped["train/rank_penalty_weight_effective"] = record[
                "rank_penalty_weight_effective"
            ]

        for k, v in record.items():
            if k.startswith(("grad/", "update/", "tokens/", "baseline/", "params/")):
                mapped[k] = v
            if k.startswith(
                ("lr_schedule/", "rank_penalty_schedule/", "rank_penalty_geometry/")
            ):
                mapped[k] = v
            if k == "rank_penalty_weight_time":
                mapped[k] = v

        for k, v in record.items():
            m_loss = re.fullmatch(r"ood_loss_(.+)", k)
            if m_loss:
                cat = m_loss.group(1)
                mapped[f"ood/{cat}/loss"] = v
                mapped[f"ood/{cat}/ppl"] = (
                    _safe_exp(float(v)) if v is not None else None
                )
            m_ppl = re.fullmatch(r"ood_ppl_(.+)", k)
            if m_ppl:
                mapped[f"ood/{m_ppl.group(1)}/ppl"] = v
            m_tok = re.fullmatch(r"ood_tokens_(.+)", k)
            if m_tok:
                mapped[f"ood/{m_tok.group(1)}/tokens"] = v
            m_status = re.fullmatch(r"ood_status_(.+)", k)
            if m_status:
                mapped[f"ood/{m_status.group(1)}/status"] = v

        # Also keep a copy of the raw keys for backward compatibility with any
        # ad-hoc WandB panels you may have.
        for k, v in record.items():
            if k == "step":
                continue
            mapped[f"raw/{k}"] = v

        # Best-effort: don't throw during training because of WandB hiccups.
        try:
            if step is not None:
                self._wandb.log(mapped, step=int(step))
            else:
                self._wandb.log(mapped)
        except Exception as log_exc:
            self._log_errors_total += 1
            try:
                self._run.summary["wandb/log_errors_total"] = int(
                    self._log_errors_total
                )
                self._run.summary["wandb/last_log_error"] = repr(log_exc)[:2000]
            except Exception:
                pass
            try:
                err_log = self._spec.dir.parent.parent / "logs" / "wandb_log_errors.txt"
                err_log.parent.mkdir(parents=True, exist_ok=True)
                with err_log.open("a", encoding="utf-8") as f:
                    f.write(
                        f"[wandb_log_errors_total={self._log_errors_total}] "
                        f"{repr(log_exc)}\n"
                    )
            except Exception:
                pass
            return

    def log_file(self, path: Path, *, name: str) -> None:
        try:
            if path.exists():
                self._wandb.save(str(path))
                self._run.summary[f"file/{name}"] = str(path)
        except Exception:
            return

    def finish(self) -> None:
        try:
            # Log metrics file so it's synced to WandB run files
            # Use spec.metrics_path which handles both new and legacy layouts
            metrics_path = self._spec.metrics_path
            if metrics_path is None:
                # Fallback: try legacy path
                metrics_path = self._spec.dir.parent / "metrics.jsonl"
            if metrics_path.exists():
                self._wandb.save(str(metrics_path))
            self._wandb.finish()
        except Exception:
            return
