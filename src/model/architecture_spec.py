"""Architecture-specific module naming for trainable policies and adapters."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from transformers import PreTrainedModel


@dataclass(frozen=True)
class ModelArchitectureSpec:
    """Canonical module names used by the training pipeline for one architecture."""

    model_type: str
    mlp_w_down_module_name: str
    mlp_w_up_module_name: str
    norm_module_suffixes: tuple[str, ...]


_ARCHITECTURE_SPECS: dict[str, ModelArchitectureSpec] = {
    "gpt_neox": ModelArchitectureSpec(
        model_type="gpt_neox",
        mlp_w_down_module_name="dense_4h_to_h",
        mlp_w_up_module_name="dense_h_to_4h",
        norm_module_suffixes=("input_layernorm", "post_attention_layernorm"),
    ),
    "llama": ModelArchitectureSpec(
        model_type="llama",
        mlp_w_down_module_name="down_proj",
        mlp_w_up_module_name="up_proj",
        norm_module_suffixes=("input_layernorm", "post_attention_layernorm"),
    ),
    "qwen2": ModelArchitectureSpec(
        model_type="qwen2",
        mlp_w_down_module_name="down_proj",
        mlp_w_up_module_name="up_proj",
        norm_module_suffixes=("input_layernorm", "post_attention_layernorm"),
    ),
    "olmo2": ModelArchitectureSpec(
        model_type="olmo2",
        mlp_w_down_module_name="down_proj",
        mlp_w_up_module_name="up_proj",
        norm_module_suffixes=(
            "post_attention_layernorm",
            "post_feedforward_layernorm",
        ),
    ),
}


def get_architecture_spec_for_model_type(model_type: str) -> ModelArchitectureSpec:
    """Return the architecture spec for a Transformers ``model_type``."""
    resolved = _ARCHITECTURE_SPECS.get(model_type)
    if resolved is None:
        supported = ", ".join(sorted(_ARCHITECTURE_SPECS))
        raise ValueError(
            f"Unsupported causal LM architecture {model_type!r}. "
            f"Supported model types: {supported}"
        )
    return resolved


def get_architecture_spec_for_model(model: PreTrainedModel) -> ModelArchitectureSpec:
    """Return the architecture spec for a loaded model instance."""
    model_type = getattr(getattr(model, "config", None), "model_type", None)
    if not isinstance(model_type, str) or not model_type:
        raise ValueError(
            f"Could not determine model_type for loaded model {type(model).__name__}"
        )
    return get_architecture_spec_for_model_type(model_type)


def resolve_model_type_from_base_model_id(
    base_model_id: str, *, revision: str | None = None
) -> str:
    """Best-effort ``config.model_type`` for a HF hub id or local snapshot directory.

    Used by analysis scripts when choosing W_down tensor name patterns. Falls
    back to ``gpt_neox`` if config cannot be read (offline hub id without cache).
    """
    from training.run_config import model_revision_kwargs

    if not (base_model_id and str(base_model_id).strip()):
        return "gpt_neox"
    revision_kwargs = model_revision_kwargs(base_model_id, revision)
    root = Path(base_model_id).expanduser()
    cfg_path = root / "config.json"
    if root.is_dir() and cfg_path.is_file():
        try:
            data = json.loads(cfg_path.read_text(encoding="utf-8"))
            mt = data.get("model_type")
            if isinstance(mt, str) and mt:
                return mt
        except (OSError, json.JSONDecodeError):
            pass
    try:
        from transformers import AutoConfig

        return AutoConfig.from_pretrained(
            base_model_id, local_files_only=True, **revision_kwargs
        ).model_type
    except Exception:
        return "gpt_neox"
