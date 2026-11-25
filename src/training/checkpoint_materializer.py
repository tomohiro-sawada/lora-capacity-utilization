"""Materialize a Stage-1 LoRA run checkpoint into a Stage-2 FF-loadable snapshot.

This module provides the core logic behind III.2 (LoRA trajectory → FF stage):
given a training *run directory* and a step checkpoint, produce a Hugging Face
snapshot directory containing **plain causal LM weights** for the run's base
architecture (no PEFT adapter). Any causal LM
supported by ``model.architecture_spec`` + ``create_causal_lm`` (NeoX, Llama,
Qwen2, OLMo-2, etc.) can be materialized the same way.

The goal is to support a workflow like:
1) Run LoRA training for K steps (checkpointing enabled).
2) Materialize the K-step checkpoint into a full-weight snapshot.
3) Start a new run with adaptation_method=\"ff\" and base_model_id pointing at
   the materialized snapshot directory.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import torch

from model.model_factory import create_causal_lm, create_tokenizer
from training.checkpoint_loader import validate_local_checkpoint_model_files
from training.resume_resolver import (
    load_checkpoint_restart_state,
    local_step_checkpoint_dirs,
    validate_owned_checkpoint,
)
from training.run_config import RunConfig, model_revision_kwargs
from training.run_layout_compat import (
    get_tokenizer_dir,
    load_run_config,
)
from training.run_paths import resolve_run_dir_from_index


class MaterializeError(RuntimeError):
    """Raised when a run checkpoint cannot be materialized."""


def _load_run_config_as_dataclass(run_dir: Path) -> RunConfig:
    cfg = RunConfig.from_dict(load_run_config(run_dir))
    cfg.validate()
    return cfg


def resolve_run_dir(
    *,
    output_root: Path,
    run_uid: str | None = None,
    pretty_name: str | None = None,
) -> Path:
    """Resolve a run directory from either run_uid or pretty_name."""
    output_root = Path(output_root)
    if bool(run_uid) == bool(pretty_name):
        raise ValueError("Pass exactly one of run_uid or pretty_name")
    if run_uid is not None:
        run_dir = output_root / "runs" / run_uid
        if not run_dir.is_dir():
            raise FileNotFoundError(
                f"Run directory not found for run_uid={run_uid!r}: {run_dir}"
            )
        return run_dir
    resolved = resolve_run_dir_from_index(output_root, pretty_name=pretty_name or "")
    if resolved is None:
        raise FileNotFoundError(
            f"Could not resolve run directory from index for pretty_name={pretty_name!r} under {output_root}"
        )
    return resolved


def resolve_step_checkpoint_dir(
    run_dir: Path, *, step: int | None = None
) -> tuple[int, Path]:
    """Resolve a step checkpoint directory (default: latest)."""
    checkpoints = local_step_checkpoint_dirs(Path(run_dir))
    if not checkpoints:
        raise FileNotFoundError(
            f"No step checkpoints found under {run_dir}/checkpoints"
        )
    if step is None:
        return checkpoints[-1]
    for checkpoint_step, path in reversed(checkpoints):
        if checkpoint_step == step:
            return checkpoint_step, path
    available = ", ".join(f"step_{number}" for number, _ in checkpoints[-10:])
    raise FileNotFoundError(
        f"Requested checkpoint step_{step} not found under {run_dir}/checkpoints. "
        f"Recent available: {available}"
    )


def _copy_tokenizer_if_present(run_dir: Path, out_dir: Path) -> bool:
    tok_dir = get_tokenizer_dir(run_dir)
    files = (
        [path for path in tok_dir.iterdir() if path.is_file()]
        if tok_dir.is_dir()
        else []
    )
    if not files:
        return False

    # Keep a copy under out_dir/tokenizer for debugging/back-compat.
    dst_subdir = out_dir / "tokenizer"
    if not dst_subdir.exists():
        shutil.copytree(tok_dir, dst_subdir)

    # Also flatten tokenizer artifacts into the snapshot root so that
    # AutoTokenizer.from_pretrained(out_dir) works (HF expects tokenizer files
    # alongside config.json by default).
    for child in files:
        dst = out_dir / child.name
        if dst.exists():
            continue
        shutil.copy2(child, dst)
    return True


def _materialize_tokenizer(config: RunConfig, run_dir: Path, out_dir: Path) -> None:
    if (
        _copy_tokenizer_if_present(run_dir, out_dir)
        or config.base_model_revision is None
    ):
        return
    tokenizer = create_tokenizer(
        config.base_model_id, revision=config.base_model_revision
    )
    tokenizer.save_pretrained(out_dir)


def _write_materialize_meta(
    *,
    out_dir: Path,
    run_dir: Path,
    checkpoint_dir: Path,
    step: int,
    config: RunConfig,
    materialize_kind: str,
    extra: dict[str, Any] | None = None,
) -> None:
    meta: dict[str, Any] = {
        "run_dir": str(run_dir),
        "checkpoint_dir": str(checkpoint_dir),
        "checkpoint_step": int(step),
        "base_model_id": config.base_model_id,
        "base_model_revision": config.base_model_revision,
        "adaptation_method": config.adaptation_method,
        "adapter_type": getattr(config, "adapter_type", None),
        "trainable_parameter_policy": config.trainable_parameter_policy,
        "materialize_kind": materialize_kind,
    }
    # meta/git.json is the original attempt's source. A resumed run records each
    # later attempt's source separately, and the checkpoint may come from one.
    git_path = run_dir / "meta" / "git.json"
    if git_path.exists():
        try:
            meta["git"] = json.loads(git_path.read_text())
        except Exception:
            pass
    resume_git: dict[str, Any] = {}
    for attempt_path in sorted((run_dir / "meta" / "resume").glob("*/git.json")):
        try:
            resume_git[attempt_path.parent.name] = json.loads(attempt_path.read_text())
        except Exception:
            pass
    if resume_git:
        meta["git_resume"] = resume_git
    if extra:
        meta.update(extra)
    (out_dir / "materialize_meta.json").write_text(
        json.dumps(meta, indent=2), encoding="utf-8"
    )


def materialize_run_step_checkpoint_to_snapshot(
    *,
    run_dir: Path,
    checkpoint_dir: Path,
    step: int,
    out_dir: Path,
    device: torch.device,
    torch_dtype: torch.dtype | None = None,
    device_map: str | dict | None = None,
    low_cpu_mem_usage: bool = True,
) -> Path:
    """Materialize a run checkpoint into a plain HF snapshot directory.

    Args:
        run_dir: Training run directory (new or legacy layout).
        checkpoint_dir: Step checkpoint directory.
        step: Step number for metadata.
        out_dir: Output directory to write the materialized snapshot.
        device: Device to place models on for merge/materialization.
        torch_dtype: Optional dtype for loading base model (e.g. bfloat16).
        device_map: Optional transformers device_map for loading the base model.
        low_cpu_mem_usage: Passed to transformers loaders when applicable.

    Returns:
        Path to out_dir.
    """
    run_dir = Path(run_dir)
    out_dir = Path(out_dir)
    config = _load_run_config_as_dataclass(run_dir)
    try:
        checkpoint_dir, path_step = validate_owned_checkpoint(run_dir, checkpoint_dir)
        if path_step is not None and path_step != step:
            raise ValueError(
                f"Requested step {step} differs from checkpoint path step {path_step}"
            )
        is_adapter = validate_local_checkpoint_model_files(
            checkpoint_dir, expects_adapter=config.adaptation_method == "lora"
        )
        # Legacy model-only checkpoints can be merged without a restart state.
        load_checkpoint_restart_state(
            checkpoint_dir, expected_step=step, required=False
        )
        if not is_adapter and not (checkpoint_dir / "config.json").is_file():
            raise FileNotFoundError(
                f"Missing local model config under {checkpoint_dir}"
            )
    except (OSError, TypeError, ValueError) as exc:
        raise MaterializeError(str(exc)) from exc

    out_dir.mkdir(parents=True, exist_ok=True)
    if is_adapter:
        # Load base, apply adapter, then merge_and_unload into base weights.
        base = create_causal_lm(
            config.base_model_id,
            torch_dtype=torch_dtype,
            device_map=device_map,
            **model_revision_kwargs(config.base_model_id, config.base_model_revision),
        )
        if device_map is None or device_map == "cpu":
            base = base.to(device)

        from peft import PeftModel

        peft_model = PeftModel.from_pretrained(
            base,
            str(checkpoint_dir),
            is_trainable=False,
            local_files_only=True,
            torch_device=str(device),
        )
        merged = peft_model.merge_and_unload()
        merged.save_pretrained(out_dir, safe_serialization=True)
        _materialize_tokenizer(config, run_dir, out_dir)
        _write_materialize_meta(
            out_dir=out_dir,
            run_dir=run_dir,
            checkpoint_dir=checkpoint_dir,
            step=step,
            config=config,
            materialize_kind="peft_merge_and_unload",
        )
        return out_dir

    # Dense checkpoints already contain a plain model.
    model = create_causal_lm(
        str(checkpoint_dir),
        torch_dtype=torch_dtype,
        device_map=device_map,
        local_files_only=True,
    )
    if device_map is None or device_map == "cpu":
        model = model.to(device)
    model.save_pretrained(out_dir, safe_serialization=True)
    _materialize_tokenizer(config, run_dir, out_dir)
    _write_materialize_meta(
        out_dir=out_dir,
        run_dir=run_dir,
        checkpoint_dir=checkpoint_dir,
        step=step,
        config=config,
        materialize_kind="ff_resave",
    )
    return out_dir
