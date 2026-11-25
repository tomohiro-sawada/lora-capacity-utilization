"""Load training checkpoint weights onto an already-built model.

Used by resume entrypoints after :func:`model_factory.build_model_for_run`.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from transformers import PreTrainedModel


def _tie_allowed_missing_param_names(model: PreTrainedModel) -> frozenset[str]:
    """HF tied-weight targets whose sources may appear alone in saved checkpoints."""
    getter = getattr(model, "get_expanded_tied_weights_keys", None)
    if getter is None:
        return frozenset()
    expanded = getter(all_submodels=True)
    return frozenset(expanded.keys())


def _apply_dense_state_dict_with_hf_tying(
    model: PreTrainedModel,
    state_dict: dict[str, torch.Tensor],
    *,
    checkpoint_dir: Path,
) -> None:
    """Like ``strict=True`` loading, but allow omitted tied LM head weights (HF convention).

    ``save_pretrained`` checkpoints often omit ``lm_head.weight`` when
    ``tie_word_embeddings=True`` because only ``model.embed_tokens.weight`` is stored.
    """
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    if unexpected:
        unexpected_sorted = sorted(unexpected)
        raise RuntimeError(
            "Unexpected keys when loading dense checkpoint "
            f"{checkpoint_dir}: {unexpected_sorted}"
        )
    missing_set = set(missing)
    allowed_missing = _tie_allowed_missing_param_names(model)
    not_allowed = sorted(missing_set - allowed_missing)
    if not_allowed:
        raise RuntimeError(
            "Dense checkpoint missing required parameters "
            f"(checkpoint_dir={checkpoint_dir}): {not_allowed}"
        )

    if missing_set and hasattr(model, "tie_weights"):
        model.tie_weights(missing_keys=missing_set, recompute_mapping=False)


_DENSE_SHARD_INDEX_NAMES = (
    "model.safetensors.index.json",
    "pytorch_model.bin.index.json",
)
_ADAPTER_WEIGHT_NAMES = ("adapter_model.safetensors", "adapter_model.bin")


def _require_checkpoint_file(path: Path) -> None:
    if not path.is_file():
        raise FileNotFoundError(f"Missing local checkpoint file: {path}")
    if path.stat().st_size == 0:
        raise ValueError(f"Empty local checkpoint file: {path}")


def validate_local_checkpoint_model_files(
    checkpoint_dir: Path, *, expects_adapter: bool | None = None
) -> bool:
    """Check the required local model files and return whether they are PEFT files."""
    if not checkpoint_dir.is_dir():
        raise FileNotFoundError(f"Checkpoint directory not found: {checkpoint_dir}")

    adapter_config = checkpoint_dir / "adapter_config.json"
    adapter_weights = tuple(checkpoint_dir / name for name in _ADAPTER_WEIGHT_NAMES)
    has_adapter_files = adapter_config.exists() or any(
        path.exists() for path in adapter_weights
    )
    if expects_adapter is True or has_adapter_files:
        if expects_adapter is False:
            raise ValueError(f"Expected a dense checkpoint under {checkpoint_dir}")
        _require_checkpoint_file(adapter_config)
        with adapter_config.open(encoding="utf-8") as f:
            if not isinstance(json.load(f), dict):
                raise ValueError(f"Expected a JSON object in {adapter_config}")
        for path in adapter_weights:
            if path.exists():
                _require_checkpoint_file(path)
                return True
        raise FileNotFoundError(
            f"Missing local adapter weights under {checkpoint_dir}: "
            "expected adapter_model.safetensors or adapter_model.bin"
        )

    for name in _DENSE_SHARD_INDEX_NAMES:
        index = checkpoint_dir / name
        if index.exists():
            _require_checkpoint_file(index)
            with index.open(encoding="utf-8") as f:
                payload = json.load(f)
            weight_map = (
                payload.get("weight_map") if isinstance(payload, dict) else None
            )
            if not isinstance(weight_map, dict) or not weight_map:
                raise ValueError(f"Invalid weight_map in {index}")
            for shard in weight_map.values():
                if (
                    not isinstance(shard, str)
                    or Path(shard).name != shard
                    or shard == ".."
                ):
                    raise ValueError(f"Invalid local shard name in {index}: {shard!r}")
            for shard in set(weight_map.values()):
                _require_checkpoint_file(checkpoint_dir / shard)
            return False
    for name in ("model.safetensors", "pytorch_model.bin"):
        path = checkpoint_dir / name
        if path.exists():
            _require_checkpoint_file(path)
            return False
    raise FileNotFoundError(f"Missing local dense model weights under {checkpoint_dir}")


def _load_non_peft_dense_weights(
    model: PreTrainedModel,
    checkpoint_dir: Path,
    *,
    strict: bool = True,
) -> None:
    """Load full dense weights from a Hugging Face model checkpoint directory.

    Supports:
    - sharded safetensors / pytorch bins (via ``load_sharded_checkpoint``),
    - single ``model.safetensors`` (typical for local ``save_pretrained``),
    - single ``pytorch_model.bin``.
    """
    try:
        from transformers.trainer_utils import load_sharded_checkpoint
    except Exception as exc:  # pragma: no cover
        raise RuntimeError(
            "transformers.trainer_utils.load_sharded_checkpoint not available"
        ) from exc

    if any((checkpoint_dir / name).exists() for name in _DENSE_SHARD_INDEX_NAMES):
        # Match single-file path: allow omitted tied targets (e.g. lm_head when tied).
        load_result = load_sharded_checkpoint(
            model, str(checkpoint_dir), strict=False, prefer_safe=True
        )
        if load_result.unexpected_keys:
            unexpected_sorted = sorted(load_result.unexpected_keys)
            raise RuntimeError(
                "Unexpected keys when loading sharded checkpoint "
                f"{checkpoint_dir}: {unexpected_sorted}"
            )
        missing_set = set(load_result.missing_keys)
        allowed_missing = _tie_allowed_missing_param_names(model)
        not_allowed = sorted(missing_set - allowed_missing)
        if strict and not_allowed:
            raise RuntimeError(
                "Sharded checkpoint missing required parameters "
                f"(checkpoint_dir={checkpoint_dir}): {not_allowed}"
            )
        if missing_set and hasattr(model, "tie_weights"):
            model.tie_weights(missing_keys=missing_set, recompute_mapping=False)
        return

    single_safe = checkpoint_dir / "model.safetensors"
    if single_safe.is_file():
        import safetensors.torch as safetensors_torch

        state_dict = safetensors_torch.load_file(str(single_safe))
        if strict:
            _apply_dense_state_dict_with_hf_tying(
                model, state_dict, checkpoint_dir=checkpoint_dir
            )
        else:
            model.load_state_dict(state_dict, strict=False)
        return

    single_bin = checkpoint_dir / "pytorch_model.bin"
    if single_bin.is_file():
        state_dict = torch.load(single_bin, map_location="cpu", weights_only=True)
        if strict:
            _apply_dense_state_dict_with_hf_tying(
                model, state_dict, checkpoint_dir=checkpoint_dir
            )
        else:
            model.load_state_dict(state_dict, strict=False)
        return

    raise ValueError(
        "No recognizable dense checkpoint in "
        f"{checkpoint_dir}: expected a shard index "
        "(model.safetensors.index.json or pytorch_model.bin.index.json), "
        "or model.safetensors, or pytorch_model.bin."
    )


def apply_training_checkpoint_weights(
    model: PreTrainedModel,
    checkpoint_dir: Path | str,
    *,
    device: torch.device | None = None,
) -> PreTrainedModel:
    """Load adapter or full weights from a run step checkpoint directory.

    - Standard PEFT: ``adapter_config.json`` present → ``PeftModel.from_pretrained``.
    - Dense (FF): load dense weights (sharded via
      ``load_sharded_checkpoint``, or single ``model.safetensors`` / ``pytorch_model.bin``).

    Args:
        model: Model returned by ``build_model_for_run`` (already on device).
        checkpoint_dir: Path to ``checkpoints/step/NNNNNN/`` (or legacy ``step_N``).
        device: Optional device for Peft load when needed.
    """
    checkpoint_dir = Path(checkpoint_dir)
    if validate_local_checkpoint_model_files(checkpoint_dir):
        from peft import PeftModel

        if not isinstance(model, PeftModel):
            return PeftModel.from_pretrained(
                model,
                str(checkpoint_dir),
                is_trainable=True,
                local_files_only=True,
                torch_device=str(device) if device is not None else None,
            )
        model.load_adapter(
            str(checkpoint_dir), adapter_name="default", local_files_only=True
        )
        if hasattr(model, "set_adapter"):
            model.set_adapter("default")
        return model

    _load_non_peft_dense_weights(model, checkpoint_dir, strict=True)
    return model
