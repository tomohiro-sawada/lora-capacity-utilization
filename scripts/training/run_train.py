#!/usr/bin/env python3
"""Single training run entry point (config-file driven).

Usage: python -m scripts.training.run_train --config path/to/run_config.json [--lora-rank R|max_rank] [--run_id ID] [--output_dir DIR] [--preflight-only]

New layout (v2):
  artifacts/training/runs/<run_uid>/
    meta/run.json, git.json, env.json, inputs.json
    config/input.json, resolved.json
    metrics/train.jsonl
    checkpoints/step/000050/, iso_loss/loss_2p5/
    tokenizer/
    external/wandb/
  artifacts/training/index/by_pretty_name/<pretty_name>.json
"""
# ruff: noqa: E402  — script sets sys.path before importing from src

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import re
import shutil
import socket
import sys
import traceback
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

import torch
from torch.utils.data import DataLoader

from data.dataset_id_validation import iter_dataset_ids
from data.datasets.provenance import capture_hub_dataset_provenance
from data.local_dataset_id_paths import resolve_local_dataset_path_for_dataset_id
from data.collators import DynamicPaddingCollator
from data.dataset_loader import (
    create_block_dataset_for_run,
    is_infinite_epoch_budget_train_stream,
)
from model.lora_rank_resolver import resolve_single_lora_rank_cli_value
from model.model_factory import build_model_for_run, create_tokenizer
from training.metrics_logger import (
    NoOpMetricsLogger,
    WandbMetricsLogger,
    _try_run_git,
    resolve_wandb_run_spec,
)
from training.optimizer_factory import create_optimizer
from training.run_config import (
    RunConfig,
    local_model_snapshot_revision,
    model_revision_kwargs,
)
from training.run_artifact_writer import RunArtifactWriter
from training.run_id import run_id_from_config
from training.checkpoint_loader import apply_training_checkpoint_weights
from training.data_cursor import skip_blocks_from_state_dict
from training.preemption import (
    TrainingPreempted,
    install_preemption_handlers,
    last_preemption_signal,
)
from training.restart_state import load_restart_state
from training.resume_resolver import (
    NoLocalResumeCheckpoint,
    checkpoint_run_dir,
    configs_compatible_for_resume,
    load_resume_bundle_for_run_dir,
    local_step_checkpoint_dirs,
    reject_later_checkpoints,
    resolve_latest_checkpoint_dir,
    update_meta_resume_fields,
)
from training.run_layout_compat import get_inputs_path, load_run_config
from training.run_artifact_marker import (
    marker_dict_from_metadata,
    read_run_artifact_marker_from_env,
)
from training.run_paths import (
    RunPaths,
    config_hash,
    generate_run_uid,
    resolve_run_dir_from_index,
    write_env_meta,
    write_git_meta,
    write_pretty_name_index,
    write_run_meta,
    update_run_status,
)
from training.data_preflight import (
    format_preflight_failure_message,
    validate_training_data_preflight,
)
from training.ood_preflight import (
    format_ood_preflight_failure_message,
    validate_ood_eval_preflight,
)
from training.source_preflight import (
    format_source_preflight_failure_message,
    validate_document_source_preflight,
)
from training.epoch_token_budget_cache import get_or_compute_epoch_token_budget
from training.failure_capsule import write_failure_capsule
from training.seed_control import set_global_seed
from training.trainer import CausalLmTrainer, _collate_blocks


def _load_config_from_json(path: Path) -> RunConfig:
    """Load RunConfig from a JSON file; unknown fields are an error, not ignored."""
    with open(path) as f:
        data = json.load(f)
    try:
        return RunConfig.from_dict(data)
    except ValueError as exc:
        raise SystemExit(f"{path}: {exc}") from exc


_ONE_EPOCH_RESUME_MESSAGE = (
    "Cannot derive a new one-epoch budget during resume; use the "
    "saved resolved config without --train-one-epoch or start a new run."
)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _reference_identity(path: Path) -> dict:
    identity = {
        "path": str(path),
        "sha256": _sha256_file(path) if path.is_file() else None,
    }
    sidecar = path.with_suffix(path.suffix + ".metadata.json")
    if not sidecar.is_file():
        return identity
    try:
        manifest = json.loads(sidecar.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, ValueError):
        return identity
    if not isinstance(manifest, dict):
        return identity
    selection_keys = (
        "repo_id",
        "subset",
        "split",
        "num_documents_requested",
        "num_documents_written",
        "seed",
        "shuffle_buffer_size",
        "selection",
        "text_field_used",
        "requested_revision",
        "resolved_revision",
        "versions",
    )
    declared_hash = manifest.get("jsonl_sha256")
    identity["export_sidecar"] = {
        "path": str(sidecar),
        "sha256": _sha256_file(sidecar),
        "output_hash_matches": (
            declared_hash == identity["sha256"] if declared_hash else None
        ),
        "reported_selection": {
            key: manifest[key] for key in selection_keys if key in manifest
        },
    }
    return identity


def _input_identity(config: RunConfig, model: torch.nn.Module, tokenizer) -> dict:
    """Describe inputs observed by this process, including local reference bytes."""
    local_ids = {"fine_tuning_dataset_id": config.fine_tuning_dataset_id}
    if config.control_dataset_id is not None:
        local_ids["control_dataset_id"] = config.control_dataset_id
    for category, dataset_id in (config.ood_eval_datasets or {}).items():
        local_ids[f"ood_eval_datasets.{category}"] = dataset_id
    local_inputs: dict[str, dict] = {}
    for label, dataset_id in local_ids.items():
        leaves = list(iter_dataset_ids(dataset_id))
        for index, leaf in enumerate(leaves):
            path = resolve_local_dataset_path_for_dataset_id(leaf)
            if path is not None:
                key = label if len(leaves) == 1 else f"{label}[{index}]"
                local_inputs[key] = _reference_identity(path)
    versions: dict[str, str | None] = {}
    for package in (
        "torch",
        "transformers",
        "peft",
        "datasets",
        "tokenizers",
        "huggingface-hub",
    ):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    try:
        vocab_size: int | None = len(tokenizer)
    except TypeError:
        vocab_size = None
    local_path = Path(config.base_model_id).expanduser()
    snapshot_path = str(local_path.resolve()) if local_path.is_dir() else None
    snapshot_revision = (
        local_model_snapshot_revision(snapshot_path) if snapshot_path else None
    )
    model_revision = snapshot_revision or getattr(
        getattr(model, "config", None), "_commit_hash", None
    )
    tokenizer_source = getattr(tokenizer, "name_or_path", None)
    tokenizer_kwargs = getattr(tokenizer, "init_kwargs", None) or {}
    tokenizer_files = {
        name: value
        for name, value in tokenizer_kwargs.items()
        if name in ("tokenizer_file", "vocab_file", "merges_file")
        and isinstance(value, str)
        and Path(value).is_file()
    }
    # The fast-tokenizer backend can consume and discard these filenames.
    # For an immutable Hub pin, check the exact snapshot files the loader can use.
    if snapshot_path is None and re.fullmatch(
        r"[a-f0-9]{40}", config.base_model_revision or ""
    ):
        from huggingface_hub import try_to_load_from_cache

        for name in ("tokenizer_config.json", "tokenizer.json"):
            cached = try_to_load_from_cache(
                config.base_model_id, name, revision=config.base_model_revision
            )
            if isinstance(cached, str) and Path(cached).is_file():
                tokenizer_files[name] = cached
    tokenizer_commits = {
        revision
        for filename in tokenizer_files.values()
        if (revision := local_model_snapshot_revision(str(Path(filename).parent)))
    }
    if isinstance(tokenizer_source, str) and Path(tokenizer_source).is_dir():
        tokenizer_path = Path(tokenizer_source)
        if tokenizer_path.name == "tokenizer":
            tokenizer_path = tokenizer_path.parent
        tokenizer_snapshot_revision = local_model_snapshot_revision(str(tokenizer_path))
        if tokenizer_snapshot_revision:
            tokenizer_commits.add(tokenizer_snapshot_revision)
    tokenizer_revision = (
        next(iter(tokenizer_commits)) if len(tokenizer_commits) == 1 else None
    )
    return {
        "base_model_id": config.base_model_id,
        "base_model_is_local_directory": snapshot_path is not None,
        "base_model_local_path": snapshot_path,
        "base_model_requested_revision": config.base_model_revision,
        "base_model_commit_hash": model_revision,
        "base_model_revision_status": "resolved" if model_revision else "unresolved",
        "tokenizer_name_or_path": tokenizer_source,
        "tokenizer_requested_revision": config.base_model_revision,
        "tokenizer_commit_hash": tokenizer_revision,
        "tokenizer_files": tokenizer_files,
        "tokenizer_revision_status": "resolved" if tokenizer_revision else "unresolved",
        "tokenizer_vocab_size": vocab_size,
        "trainable_parameter_dtypes": sorted(
            {str(p.dtype) for p in model.parameters() if p.requires_grad}
        ),
        "frozen_parameter_dtypes": sorted(
            {str(p.dtype) for p in model.parameters() if not p.requires_grad}
        ),
        "local_inputs": local_inputs,
        "package_versions": versions,
    }


def _parse_comma_list(value: str) -> list[str]:
    """Parse comma-separated string into stripped non-empty list."""
    return [x.strip() for x in value.split(",") if x.strip()]


def _run_preflight_only(
    config: RunConfig,
    *,
    cache_dir: str | None,
    skip_data: bool,
) -> None:
    """Tokenizer + OOD path + document stream + supervised-token checks; no model I/O."""
    tokenizer = create_tokenizer(
        config.base_model_id,
        **model_revision_kwargs(config.base_model_id, config.base_model_revision),
    )
    if config.ood_eval_datasets:
        ood = validate_ood_eval_preflight(config)
        if not ood.get("passed", False):
            print(format_ood_preflight_failure_message(result=ood), file=sys.stderr)
            raise SystemExit(1)
    if skip_data:
        return
    src = validate_document_source_preflight(config, cache_dir=cache_dir)
    for w in src.get("warnings", []):
        print(f"warning: document-source preflight: {w}", file=sys.stderr)
    if not src.get("passed", False):
        print(
            format_source_preflight_failure_message(result=src),
            file=sys.stderr,
        )
        raise SystemExit(1)
    preflight = validate_training_data_preflight(
        config, tokenizer, **({"cache_dir": cache_dir} if cache_dir is not None else {})
    )
    for w in preflight.get("warnings", []):
        print(f"warning: data preflight: {w}", file=sys.stderr)
    if not preflight.get("passed", False):
        msg = format_preflight_failure_message(
            dataset_id=config.fine_tuning_dataset_id,
            supervision_mode=config.supervision_mode,
            result=preflight,
        )
        raise SystemExit(msg)


def _indexed_pretty_name(config: RunConfig, override: str | None) -> str:
    name = override or run_id_from_config(config)
    pins = RunConfig.input_revision_identity(config.to_dict())
    if not pins:
        return name
    suffix = f"__inputs-{config_hash(pins)}"
    return name if name.endswith(suffix) else name + suffix


def main() -> None:
    hub_inputs: list[dict] = []
    with capture_hub_dataset_provenance(hub_inputs):
        _main(hub_inputs)


def _main(hub_inputs: list[dict]) -> None:
    parser = argparse.ArgumentParser(
        description="Run a single training run from a config JSON file."
    )
    parser.add_argument(
        "--config",
        type=Path,
        required=True,
        help="Path to run_config.json",
    )
    parser.add_argument(
        "--run_id",
        type=str,
        default=None,
        help="Override pretty name (default: derived from config via run_id_from_config)",
    )
    parser.add_argument(
        "--run-uid",
        type=str,
        default=None,
        help="Set storage UID (default: auto-generate); an existing UID requires resume.",
    )
    parser.add_argument(
        "--output_dir",
        type=Path,
        default=None,
        help="Root directory for run artifacts (default: PROJECT_ROOT/artifacts/training)",
    )
    parser.add_argument(
        "--cache_dir",
        type=str,
        default=None,
        help="Optional HF dataset cache directory",
    )
    parser.add_argument(
        "--train-one-epoch",
        action="store_true",
        help="If set and max_tokens_to_train is 0, set token budget to one epoch (supervised targets).",
    )
    # WandB
    parser.add_argument(
        "--wandb",
        action="store_true",
        help="Enable WandB logging. Off by default, even if WANDB_API_KEY is set.",
    )
    parser.add_argument(
        "--no-wandb",
        action="store_true",
        help="Keep WandB logging off (the default); overrides --wandb.",
    )
    parser.add_argument(
        "--wandb-project",
        type=str,
        default=None,
        help="Override WandB project. If omitted, uses $WANDB_PROJECT, or falls back to the repository directory name.",
    )
    parser.add_argument(
        "--wandb-entity",
        type=str,
        default=None,
        help="Override WandB entity (personal username). If omitted, uses $WANDB_ENTITY.",
    )
    parser.add_argument(
        "--wandb-group",
        type=str,
        default=None,
        help="Override WandB group (default groups seeds together).",
    )
    parser.add_argument(
        "--wandb-name",
        type=str,
        default=None,
        help="Override WandB run name (default: run_id, with __job<SLURM_JOB_ID> suffix when available).",
    )
    parser.add_argument(
        "--wandb-tags",
        type=str,
        default=None,
        help="Comma-separated WandB tags (default: auto tags from RunConfig).",
    )
    parser.add_argument(
        "--wandb-mode",
        type=str,
        default=None,
        help="WandB mode: online|offline|disabled. If omitted, uses $WANDB_MODE.",
    )
    # Optimizer overrides
    parser.add_argument(
        "--optimizer",
        type=str,
        choices=["adamw", "sgd"],
        default=None,
        help="Override optimizer (default: from config).",
    )
    parser.add_argument(
        "--weight-decay",
        type=float,
        default=None,
        help="Override weight_decay (default: from config).",
    )
    parser.add_argument(
        "--sgd-momentum",
        type=float,
        default=None,
        help="Override sgd_momentum for SGD (default: from config).",
    )
    parser.add_argument(
        "--sgd-nesterov",
        action="store_true",
        help="Enable SGD Nesterov momentum (overrides config).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="Device for training: 'auto' (cuda if available else cpu), 'cpu', 'cuda', or 'cuda:N'.",
    )
    parser.add_argument(
        "--resume-mode",
        type=str,
        choices=["off", "auto", "required"],
        default="off",
        help=(
            "Checkpoint resume: 'off' (default), 'auto' (resume when a run dir "
            "checkpoint exists), 'required' (fail if none)."
        ),
    )
    parser.add_argument(
        "--resume-from-run-uid",
        type=str,
        default=None,
        help="Resume this run_uid under output_dir/runs/<uid> (optional).",
    )
    parser.add_argument(
        "--resume-from-checkpoint",
        type=Path,
        default=None,
        help="Resume from an explicit checkpoints/step/... directory.",
    )
    parser.add_argument(
        "--resume-latest",
        action="store_true",
        help="Same as --resume-mode auto (discover latest valid checkpoint).",
    )
    parser.add_argument(
        "--skip-data-preflight",
        action="store_true",
        help="Skip supervised-token preflight (not recommended; can hide empty datasets).",
    )
    parser.add_argument(
        "--preflight-only",
        action="store_true",
        help=(
            "Load config and tokenizer, run OOD path + document-source + supervised-token "
            "preflights, then exit (0=pass). Does not load the model or write run artifacts."
        ),
    )
    parser.add_argument(
        "--lora-rank",
        type=str,
        default=None,
        dest="lora_rank_cli",
        metavar="RANK",
        help=(
            "Override config lora_rank for LoRA runs: decimal int or symbolic max token "
            "(max, max_rank, max_ranks; case-insensitive). Resolved from the loaded base "
            "model and config.trainable_parameter_policy (same cap as build-time LoRA "
            "validation). The override leaves lora_alpha unchanged."
        ),
    )
    args = parser.parse_args()

    resume_mode = args.resume_mode or "off"
    if args.resume_latest:
        resume_mode = "auto"
    if resume_mode != "off":
        print(f"run_train: resume_mode={resume_mode!r}", flush=True)
    selecting_resume = (
        resume_mode != "off"
        or args.resume_from_checkpoint is not None
        or args.resume_from_run_uid is not None
    )

    config = _load_config_from_json(args.config)
    # Apply CLI overrides before validation
    if args.lora_rank_cli is not None:
        if config.adaptation_method != "lora":
            parser.error("--lora-rank is only valid when adaptation_method is 'lora'.")
        config.lora_rank = resolve_single_lora_rank_cli_value(
            base_model_id=config.base_model_id,
            value=args.lora_rank_cli,
            # Name-based resume discovery can depend on the overridden rank.
            # Resolve it from cache until the checkpoint has been validated.
            local_files_only=selecting_resume and not args.preflight_only,
            **model_revision_kwargs(config.base_model_id, config.base_model_revision),
            trainable_parameter_policy=config.trainable_parameter_policy,
        )
    if args.optimizer is not None:
        config.optimizer_name = args.optimizer
    if args.weight_decay is not None:
        config.weight_decay = args.weight_decay
    if args.sgd_momentum is not None:
        config.sgd_momentum = args.sgd_momentum
    if args.sgd_nesterov:
        config.sgd_nesterov = True
    config.validate()

    if args.preflight_only:
        _run_preflight_only(
            config,
            cache_dir=args.cache_dir,
            skip_data=args.skip_data_preflight,
        )
        return

    # Identity: pretty_name (human-readable) vs run_uid (storage identity)
    pretty_name = _indexed_pretty_name(config, args.run_id)
    output_root = args.output_dir or (PROJECT_ROOT / "artifacts" / "training")

    resume_bundle = None
    is_resume = False
    run_dir_resume: Path | None = None
    explicit_ckpt = args.resume_from_checkpoint
    requested_uid = args.resume_from_run_uid or args.run_uid
    if explicit_ckpt is not None:
        try:
            run_dir_resume = checkpoint_run_dir(explicit_ckpt)
        except ValueError as exc:
            raise SystemExit(f"Resume failed: {exc}") from exc
    elif selecting_resume and requested_uid is not None:
        run_dir_resume = output_root / "runs" / requested_uid
    elif selecting_resume:
        run_dir_resume = resolve_run_dir_from_index(output_root, pretty_name)

    resume_uid: str | None = None
    one_epoch_budget_missing = False
    if run_dir_resume is not None:
        resume_uid = requested_uid or run_dir_resume.name
        if Path(resume_uid).name != resume_uid or resume_uid in {"", ".", ".."}:
            raise SystemExit(f"Invalid resume run UID: {resume_uid!r}")
        write_dir = output_root / "runs" / resume_uid
        if run_dir_resume.resolve() != write_dir.resolve():
            raise SystemExit(
                f"Cannot resume: selected run {run_dir_resume} does not match "
                f"the output run directory {write_dir}"
            )
        if (
            explicit_ckpt is not None or args.resume_from_run_uid is not None
        ) and not run_dir_resume.is_dir():
            raise SystemExit(f"Resume run does not exist: {run_dir_resume}")

    if run_dir_resume is not None and run_dir_resume.is_dir():
        disk_cfg = load_run_config(run_dir_resume)
        if args.train_one_epoch and config.max_tokens_to_train == 0:
            saved_budget = (
                disk_cfg.get("max_tokens_to_train")
                if isinstance(disk_cfg, dict)
                else None
            )
            if (
                isinstance(saved_budget, int)
                and not isinstance(saved_budget, bool)
                and saved_budget > 0
            ):
                try:
                    original_input = json.loads(
                        (run_dir_resume / "config" / "input.json").read_text()
                    )
                except (OSError, json.JSONDecodeError):
                    original_input = None
                if (
                    isinstance(original_input, dict)
                    and original_input.get("max_tokens_to_train", 0) == 0
                ):
                    # Repeat the original derived one-epoch budget, not a count
                    # of the remaining stream after the resume cursor is applied.
                    config.max_tokens_to_train = saved_budget
            if config.max_tokens_to_train == 0:
                # Automatic selection starts a fresh run when the directory holds
                # no checkpoint, for example after an attempt that died during
                # setup. Reject below only if a checkpoint is actually resumed.
                one_epoch_budget_missing = True
                if (
                    resume_mode == "required"
                    or requested_uid is not None
                    or explicit_ckpt is not None
                ):
                    raise SystemExit(_ONE_EPOCH_RESUME_MESSAGE)
        ok, reasons = configs_compatible_for_resume(disk_cfg, config.to_dict())
        if not ok:
            msg = "Cannot resume: config incompatible with checkpoint:\n" + "\n".join(
                reasons
            )
            # A changed recipe is not a continuation, even in auto mode. Reject it
            # before metadata/index writes can relabel the retained execution.
            raise SystemExit(msg)

    if run_dir_resume is not None and run_dir_resume.is_dir():
        try:
            resume_bundle = load_resume_bundle_for_run_dir(
                run_dir_resume,
                checkpoint_dir=explicit_ckpt,
                expects_adapter=config.adaptation_method == "lora",
            )
            reject_later_checkpoints(run_dir_resume, resume_bundle.step)
        except NoLocalResumeCheckpoint as exc:
            if resume_mode == "required" or requested_uid is not None:
                raise SystemExit(f"Resume failed: {exc}") from exc
            print(
                f"run_train: resume unavailable ({exc}); starting fresh run.",
                flush=True,
            )
        except (OSError, TypeError, ValueError) as exc:
            raise SystemExit(f"Resume failed: {exc}") from exc
        else:
            if one_epoch_budget_missing:
                raise SystemExit(_ONE_EPOCH_RESUME_MESSAGE)
            is_resume = True

    if not is_resume:
        if resume_mode == "required":
            raise SystemExit(
                "resume-mode=required but no resumable checkpoint was found."
            )
        # A new run needs a reachable stop: a token or step budget, or an epoch
        # limit on a stream that ends. A resume keeps the retained settings.
        if (
            config.max_tokens_to_train == 0
            and config.max_optimizer_steps is None
            and not args.train_one_epoch
            and (
                config.max_epochs is None
                or is_infinite_epoch_budget_train_stream(config)
            )
        ):
            raise SystemExit(
                "This config has no reachable stopping criterion. Set "
                "max_tokens_to_train or max_optimizer_steps, set max_epochs on a "
                "finite train stream, or pass --train-one-epoch."
            )
        run_uid = args.run_uid or generate_run_uid()
    else:
        assert run_dir_resume is not None and resume_uid is not None
        run_uid = resume_uid
        meta_path = run_dir_resume / "meta" / "run.json"
        if meta_path.exists():
            with meta_path.open(encoding="utf-8") as f:
                meta_obj = json.load(f)
            pretty_name = str(meta_obj.get("pretty_name", pretty_name))

    # Create run paths and directories
    run_paths = RunPaths(
        output_root=output_root,
        run_uid=run_uid,
        pretty_name=pretty_name,
    )
    # A fresh run must not write into a directory that already holds a run's
    # records, metrics or step checkpoints, in either layout.
    if not is_resume and (
        any(
            path.is_file()
            for path in (
                run_paths.meta_dir / "run.json",
                run_paths.config_dir / "resolved.json",
                run_paths.run_dir / "config.json",
                run_paths.run_dir / "metrics.jsonl",
                run_paths.metrics_dir / "train.jsonl",
            )
        )
        or local_step_checkpoint_dirs(run_paths.run_dir)
    ):
        raise SystemExit(
            f"Run UID {run_uid!r} already has artifacts; use required resume or a new UID."
        )
    run_paths.mkdirs()
    run_output_dir = run_paths.run_dir

    # Write metadata files
    resume_count = _write_run_metadata(
        run_paths,
        config,
        args.config,
        is_resume=is_resume,
        resume_increment=bool(is_resume),
    )

    # Write index mapping
    write_pretty_name_index(
        output_root,
        pretty_name,
        run_uid,
        run_output_dir,
        status="running",
    )

    # External logging is an explicit choice: an inherited WANDB_API_KEY alone must
    # not start uploading run data.
    artifact_writer: RunArtifactWriter | None = None
    metrics_logger: NoOpMetricsLogger | WandbMetricsLogger = NoOpMetricsLogger()
    phase = "init"
    identity_path: Path | None = None
    identity: dict | None = None
    try:
        wandb_enabled = args.wandb and not args.no_wandb
        wandb_tags = _parse_comma_list(args.wandb_tags) if args.wandb_tags else None
        if wandb_enabled:
            phase = "wandb_init"
            spec = resolve_wandb_run_spec(
                enabled=True,
                project_root=PROJECT_ROOT,
                run_output_dir=run_output_dir,
                run_id=pretty_name,
                run_uid=run_uid,
                config=config,
                wandb_project=args.wandb_project,
                wandb_entity=args.wandb_entity,
                wandb_group=args.wandb_group,
                wandb_name=args.wandb_name,
                wandb_tags=wandb_tags,
                wandb_mode=args.wandb_mode,
            )
            metrics_logger = WandbMetricsLogger(
                spec=spec,
                project_root=PROJECT_ROOT,
                run_id=pretty_name,
                run_uid=run_uid,
                config=config,
                cli_args=sys.argv,
            )

        phase = "tokenizer_load"
        tokenizer = create_tokenizer(
            config.base_model_id,
            **model_revision_kwargs(config.base_model_id, config.base_model_revision),
        )

        if config.ood_eval_datasets:
            phase = "ood_eval_preflight"
            ood_pf = validate_ood_eval_preflight(config)
            if not ood_pf.get("passed", False):
                msg = format_ood_preflight_failure_message(result=ood_pf)
                print(msg, file=sys.stderr)
                raise SystemExit(msg)

        if not args.skip_data_preflight:
            phase = "document_source_preflight"
            src_pf = validate_document_source_preflight(
                config, cache_dir=args.cache_dir
            )
            for w in src_pf.get("warnings", []):
                print(f"warning: document-source preflight: {w}", file=sys.stderr)
            if not src_pf.get("passed", False):
                msg = format_source_preflight_failure_message(result=src_pf)
                print(msg, file=sys.stderr)
                raise SystemExit(msg)

        phase = "device_setup"
        if args.device == "auto":
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            device_map = None
        elif args.device == "cpu":
            device = torch.device("cpu")
            device_map = "cpu"
        else:
            device = torch.device(args.device)
            device_map = None
        phase = "model_build"
        # The trainer seeds its loop later; adapter initialization must also be paired
        # across runs that differ only in their objective or penalty coefficient.
        set_global_seed(config.random_seed, seed_cuda=device.type == "cuda")
        model = build_model_for_run(config, device_map=device_map)
        identity = _input_identity(config, model, tokenizer)
        identity["hub_datasets"] = hub_inputs
        attempt_path = get_inputs_path(run_output_dir, resume_count)
        attempt_path.parent.mkdir(parents=True, exist_ok=True)
        with attempt_path.open("x", encoding="utf-8") as file:
            identity_path = attempt_path
            json.dump(identity, file, indent=2)
        phase = "model_to_device"
        model = model.to(device)
        if is_resume:
            assert resume_bundle is not None
            phase = "resume_load_weights"
            model = apply_training_checkpoint_weights(
                model,
                resume_bundle.checkpoint_dir,
                device=device,
            )

        resume_skip_blocks = 0
        if is_resume and resume_bundle is not None:
            resume_skip_blocks = skip_blocks_from_state_dict(
                resume_bundle.restart_state.data_cursor_state
            )

        phase = "train_dataset"
        train_dataset = create_block_dataset_for_run(
            config,
            tokenizer,
            split_name=config.dataset_split_name_train,
            cache_dir=args.cache_dir,
            resume_skip_blocks=resume_skip_blocks,
        )
        if config.batch_padding == "dynamic":
            pad_id = getattr(tokenizer, "pad_token_id", None) or getattr(
                tokenizer, "eos_token_id", 0
            )
            collate_fn = DynamicPaddingCollator(pad_token_id=pad_id)
        else:
            collate_fn = _collate_blocks
        if not args.skip_data_preflight:
            phase = "data_preflight"
            preflight = validate_training_data_preflight(
                config,
                tokenizer,
                **({"cache_dir": args.cache_dir} if args.cache_dir is not None else {}),
            )
            for w in preflight.get("warnings", []):
                print(f"warning: data preflight: {w}", file=sys.stderr)
            if not preflight.get("passed", False):
                msg = format_preflight_failure_message(
                    dataset_id=config.fine_tuning_dataset_id,
                    supervision_mode=config.supervision_mode,
                    result=preflight,
                )
                raise SystemExit(msg)
        phase = "train_dataloader"
        train_loader = DataLoader(
            train_dataset,
            batch_size=config.micro_batch_size_sequences,
            collate_fn=collate_fn,
        )

        phase = "epoch_token_budget"
        if int(config.max_tokens_to_train) > 0:
            # Token-budget runs do not need a full-dataloader epoch scan; skipping
            # avoids hangs on infinite interleaved streams (``mix:``).
            epoch_tokens_budget, epoch_budget_cache_hit, epoch_budget_key = (
                None,
                False,
                "disabled_for_token_budget",
            )
        else:
            budget_loader = train_loader
            if resume_skip_blocks > 0:
                # A one-epoch count needs the whole stream. The training dataset
                # starts after the resume cursor and applies it once, so count
                # on a separate dataset that has no cursor.
                budget_loader = DataLoader(
                    create_block_dataset_for_run(
                        config,
                        tokenizer,
                        split_name=config.dataset_split_name_train,
                        cache_dir=args.cache_dir,
                    ),
                    batch_size=config.micro_batch_size_sequences,
                    collate_fn=collate_fn,
                )
            epoch_tokens_budget, epoch_budget_cache_hit, epoch_budget_key = (
                get_or_compute_epoch_token_budget(
                    PROJECT_ROOT,
                    config,
                    tokenizer,
                    budget_loader,
                    cache_dir=args.cache_dir,
                )
            )
        if args.train_one_epoch and config.max_tokens_to_train == 0:
            if epoch_tokens_budget is not None:
                config.max_tokens_to_train = epoch_tokens_budget
            elif is_infinite_epoch_budget_train_stream(config):
                raise SystemExit(
                    "--train-one-epoch requires a finite train stream or a cached epoch "
                    "token budget, but the mixture has no document cap. "
                    "Set max_train_documents or max_tokens_to_train explicitly."
                )

        phase = "optimizer_setup"
        trainable = [p for p in model.parameters() if p.requires_grad]
        optimizer = create_optimizer(
            config,
            trainable,
            named_params=model.named_parameters(),
        )
        identity["optimizer_groups"] = [
            {
                "parameter_tensors": len(group["params"]),
                "parameter_elements": sum(p.numel() for p in group["params"]),
                "weight_decay": group.get("weight_decay"),
            }
            for group in optimizer.param_groups
        ]
        phase = "artifact_writer_init"
        artifact_writer = RunArtifactWriter(run_paths, metrics_logger=metrics_logger)
        artifact_writer.append_metrics(
            {
                "step": 0,
                "epoch_tokens_budget": epoch_tokens_budget,
                "epoch_tokens_budget_cache_hit": epoch_budget_cache_hit,
                "epoch_tokens_budget_key": epoch_budget_key,
            }
        )
        phase = "trainer_construct"
        trainer = CausalLmTrainer(
            model=model,
            train_dataloader=train_loader,
            optimizer=optimizer,
            config=config,
            artifact_writer=artifact_writer,
            tokenizer=tokenizer,
            cache_dir=args.cache_dir,
        )
        phase = "train_loop"
        install_preemption_handlers()
        resume_state = (
            resume_bundle.restart_state if is_resume and resume_bundle else None
        )
        trainer.train(resume_state=resume_state)
        # Mark run as successful
        update_run_status(run_paths, "success")
        latest_ck: str | None = None
        latest_st: int | None = None
        try:
            latest_dir = resolve_latest_checkpoint_dir(run_paths.run_dir)
            rs = load_restart_state(latest_dir / "restart_state.pt")
            latest_ck = str(latest_dir)
            latest_st = int(rs.step)
            update_meta_resume_fields(
                run_paths,
                latest_checkpoint_dir=latest_ck,
                latest_step=latest_st,
            )
        except (OSError, TypeError, ValueError):
            pass
        write_pretty_name_index(
            output_root,
            pretty_name,
            run_uid,
            run_output_dir,
            status="success",
            latest_checkpoint_dir=latest_ck,
            latest_resume_step=latest_st,
        )
    except TrainingPreempted:
        phase = "preempted"
        try:
            latest_dir = resolve_latest_checkpoint_dir(run_paths.run_dir)
            rs = load_restart_state(latest_dir / "restart_state.pt")
            update_meta_resume_fields(
                run_paths,
                latest_checkpoint_dir=str(latest_dir),
                latest_step=int(rs.step),
                last_preemption_signal=last_preemption_signal(),
            )
        except (OSError, TypeError, ValueError):
            update_meta_resume_fields(
                run_paths,
                latest_checkpoint_dir=None,
                latest_step=None,
                last_preemption_signal=last_preemption_signal(),
            )
        update_run_status(run_paths, "preempted")
        write_pretty_name_index(
            output_root,
            pretty_name,
            run_uid,
            run_output_dir,
            status="preempted",
        )
        return
    except (Exception, SystemExit) as exc:
        tb_text = traceback.format_exc()
        write_failure_capsule(
            run_paths,
            exc=exc,
            phase=phase,
            extra={"argv": list(sys.argv)},
        )
        if isinstance(metrics_logger, WandbMetricsLogger):
            metrics_logger.mark_run_failed(
                phase=phase,
                exc=exc,
                traceback_text=tb_text,
            )
        update_run_status(run_paths, "failed")
        write_pretty_name_index(
            output_root, pretty_name, run_uid, run_output_dir, status="failed"
        )
        raise
    finally:
        if identity_path is not None and identity is not None:
            try:
                temporary = identity_path.with_suffix(".tmp")
                temporary.write_text(json.dumps(identity, indent=2), encoding="utf-8")
                temporary.replace(identity_path)
            except OSError as exc:
                print(
                    f"warning: could not update input provenance: {exc}",
                    file=sys.stderr,
                )
        # Ensure wandb flushes even on early returns/exceptions.
        if artifact_writer is not None:
            artifact_writer.finish()


def _write_run_metadata(
    run_paths: RunPaths,
    config: RunConfig,
    input_config_path: Path,
    *,
    is_resume: bool = False,
    resume_increment: bool = False,
) -> int:
    """Write attempt metadata and return its resume count."""
    meta_path = run_paths.meta_dir / "run.json"
    created_at: str | None = None
    resume_count = 0
    slurm_restart_count = 0
    prev: dict | None = None
    if meta_path.exists():
        with meta_path.open(encoding="utf-8") as f:
            prev = json.load(f)
        created_at = prev.get("created_at")
        resume_count = int(prev.get("resume_count", 0))
        slurm_restart_count = int(prev.get("slurm_restart_count", 0))
    if resume_increment:
        resume_count += 1
    if os.environ.get("SLURM_RESTART_COUNT") is not None:
        try:
            slurm_restart_count = int(os.environ["SLURM_RESTART_COUNT"])
        except ValueError:
            pass

    artifact_marker: dict[str, str] | None = None
    env_marker = read_run_artifact_marker_from_env(os.environ)
    if env_marker is not None:
        artifact_marker = env_marker.to_dict()
    elif prev is not None:
        artifact_marker = marker_dict_from_metadata(prev.get("artifact_marker"))

    # meta/run.json
    write_run_meta(
        run_paths,
        status="running",
        slurm_job_id=os.environ.get("SLURM_JOB_ID"),
        slurm_array_job_id=os.environ.get("SLURM_ARRAY_JOB_ID"),
        slurm_array_task_id=os.environ.get("SLURM_ARRAY_TASK_ID"),
        created_at=created_at,
        resume_count=resume_count,
        slurm_restart_count=slurm_restart_count,
        artifact_marker=artifact_marker,
    )

    # Source and environment records. meta/git.json and meta/env.json describe the
    # original attempt and are never rewritten; a resume records its own beside
    # that attempt's input identity under meta/resume/<count>/.
    attempt_meta_dir: Path | None = None
    if is_resume:
        attempt_meta_dir = run_paths.meta_dir / "resume" / f"{resume_count:06d}"
        attempt_meta_dir.mkdir(parents=True, exist_ok=True)
    git_commit = _try_run_git(PROJECT_ROOT, ["rev-parse", "HEAD"])
    git_branch = _try_run_git(PROJECT_ROOT, ["rev-parse", "--abbrev-ref", "HEAD"])
    is_dirty = _try_run_git(PROJECT_ROOT, ["status", "--porcelain"])
    write_git_meta(
        run_paths,
        git_commit=git_commit,
        git_branch=git_branch,
        git_is_dirty=bool(is_dirty),
        directory=attempt_meta_dir,
    )

    torch_version: str | None = None
    cuda_version: str | None = None
    try:
        import torch as _torch

        torch_version = _torch.__version__
        if _torch.cuda.is_available():
            cuda_version = _torch.version.cuda
    except Exception:
        pass
    write_env_meta(
        run_paths,
        hostname=socket.gethostname(),
        python_version=sys.version.split()[0],
        torch_version=torch_version,
        cuda_version=cuda_version,
        directory=attempt_meta_dir,
    )

    config_dir = run_paths.config_dir
    if is_resume:
        # Keep each attempt's requested/resolved settings without relabeling the
        # original run. Exclusive creation also protects earlier resume records.
        config_dir = config_dir / "resume" / f"{resume_count:06d}"
        config_dir.mkdir(parents=True, exist_ok=False)

    # Input config bytes, including legacy fields when resuming an archived run.
    dst_config = config_dir / "input.json"
    try:
        shutil.copy(input_config_path, dst_config)
    except shutil.SameFileError:
        # The input config already lives at this path; nothing to do.
        pass

    # The effective config for this attempt; originals stay unchanged on resume.
    with (config_dir / "resolved.json").open("w") as f:
        json.dump(config.to_dict(), f, indent=2)
    return resume_count


if __name__ == "__main__":
    main()
