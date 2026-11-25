"""Single source-of-truth run configuration for training.

RunConfig encodes committed pilot decisions and toggles for future ablations.
Validation and to_dict() keep artifact writing and invariants in one place.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any

from data.dataset_id_validation import (
    iter_dataset_ids,
    validate_fine_tuning_dataset_id,
)

# Fields that existed while the trainer also implemented DPO. Run configs archived
# before that objective was removed still serialize them, always at these values
# for SFT runs. They are accepted only at the value that never affected SFT and
# are then dropped; any other value asks for behavior this code no longer has.
_RETIRED_DPO_FIELD_INERT_VALUES: dict[str, Any] = {
    "preference_dataset_id": None,
    "preference_split_name_train": "train",
    "preference_split_name_validation": "validation",
    "dpo_beta": 0.1,
    "dpo_label_smoothing": 0.0,
    "dpo_reference_free": False,
    "dpo_reference_strategy": "separate",
    "dpo_max_length_tokens": None,
    "dpo_max_prompt_length_tokens": None,
}

# Fields that configured adapter parameterizations other than standard LoRA
# (norm-bounded, LoRA-XS, SingLoRA, VeRA, SVF, PiSSA, TinyLoRA, orthogonal LoRA).
# Standard-LoRA and dense run configs archived before those adapters were removed
# serialize them at these defaults, which never affected such runs.
_RETIRED_ADAPTER_FIELD_INERT_VALUES: dict[str, Any] = {
    "svf_start_index": 0,
    "spectral_bound_delta": None,
    "cayley_inverse_eps": 1e-6,
    "spectral_bound_tol": 1e-6,
    "singlora_ramp_steps": 1000,
    "vera_d_init": 0.1,
    "vera_random_seed": 0,
    "tinylora_u": 1,
    "tinylora_n_tie": 1,
    "tinylora_random_seed": 0,
    "tinylora_start_index": 0,
    "orthogonal_num_frozen_sv": 0,
}

# All retired fields: accepted only at their inert value, then dropped.
RETIRED_FIELD_INERT_VALUES: dict[str, Any] = {
    **_RETIRED_DPO_FIELD_INERT_VALUES,
    **_RETIRED_ADAPTER_FIELD_INERT_VALUES,
}

_INPUT_REVISION_FIELDS = ("base_model_revision", "dataset_revisions")


def local_model_snapshot_revision(model_path: str) -> str | None:
    """Return the revision encoded by a local Hugging Face cache snapshot path."""
    path = Path(model_path).expanduser().resolve()
    if (
        path.is_dir()
        and path.parent.name == "snapshots"
        and path.parent.parent.name.startswith("models--")
        and re.fullmatch(r"[a-f0-9]{40}", path.name)
    ):
        return path.name
    return None


def model_revision_kwargs(model_id: str, revision: str | None) -> dict[str, str]:
    """Resolve optional Hub loader kwargs and validate local snapshot overrides."""
    if revision is None:
        return {}
    _validate_revision("base_model_revision", revision)
    path = Path(model_id).expanduser()
    if path.is_dir() or path.is_absolute() or model_id.startswith(("./", "../", "~/")):
        if local_model_snapshot_revision(model_id) != revision:
            raise ValueError(
                "base_model_revision must agree with the revision encoded in the "
                f"local Hugging Face snapshot path {model_id!r}"
            )
        return {}
    return {"revision": revision}


def _validate_revision(field_name: str, revision: object) -> None:
    if (
        not isinstance(revision, str)
        or not revision
        or any(c.isspace() for c in revision)
    ):
        raise ValueError(
            f"{field_name} must be a non-empty revision string without whitespace"
        )


@dataclass
class RunConfig:
    """Configuration for a single training run. All fields are pilot-committed or ablation toggles."""

    # Identity
    base_model_id: str
    fine_tuning_dataset_id: str

    # Dataset splits
    dataset_split_name_train: str
    dataset_split_name_validation: str

    # Sequence construction
    context_length_tokens: int

    # Trainability and adaptation (no defaults: required)
    trainable_parameter_policy: str
    adaptation_method: str  # "ff" or "lora"

    # Optional / defaults below
    base_model_revision: str | None = None
    dataset_revisions: dict[str, str] | None = None

    # Loader storage/compute dtype, not AMP; None preserves the loader's default.
    model_dtype: str | None = None  # None | "float32" | "float16" | "bfloat16"
    pack_documents_into_blocks: bool = False
    batch_padding: str = "fixed"  # "fixed" (pad to context_length in builder) or "dynamic" (pad in collator)
    # Loss mask: assistant-only (default) vs full-sequence LM loss on all non-pad tokens
    supervision_mode: str = "assistant_only"
    # Training objective. Only token-level supervised fine-tuning is implemented;
    # the field is kept because archived run configs and run identities record it.
    objective_name: str = "sft"
    train_dataset_fraction: float | None = None
    max_train_documents: int | None = None

    # LoRA params (must be None when adaptation_method == "ff")
    lora_rank: int | None = None
    lora_alpha: float | None = None
    lora_dropout: float | None = None

    # Adapter parameterization. Only standard (PEFT) LoRA is implemented; the
    # field is kept because archived run configs and run identities record it.
    adapter_type: str = "standard_lora"

    # Training
    micro_batch_size_sequences: int = 1
    gradient_accumulation_steps: int = 1
    learning_rate: float = 1e-5
    warmup_steps: int = (
        0  # 0 = disabled; linear ramp to peak LR over this many optimizer steps
    )
    lr_schedule_type: str = "linear_warmup"  # "linear_warmup" | "warmup_cosine"
    lr_schedule_total_optimizer_steps: int | None = None
    lr_min_ratio: float = 0.0
    max_tokens_to_train: int = 0  # 0 = disabled; counts supervised target tokens
    max_optimizer_steps: int | None = None  # None = disabled; counts optimizer updates
    max_epochs: int | None = None
    epoch_boundary_behavior: str | None = (
        None  # "recycle" | "count_and_recycle" | "count_and_stop"
    )

    # Optimizer selection
    optimizer_name: str = "adamw"
    weight_decay: float = 0.01
    sgd_momentum: float = 0.0
    sgd_nesterov: bool = False

    # Evaluation and checkpoint cadence (Stage 3)
    eval_every_optimizer_steps: int | None = 100
    max_validation_batches: int | None = 50
    checkpoint_every_optimizer_steps: int | None = 100
    # Rolling resume symlink cadence (None = promote resume alias on every step ckpt).
    resume_checkpoint_every_optimizer_steps: int | None = None

    # Control-set evaluation (Stage 6: forgetting / perplexity drift)
    control_dataset_id: str | None = None
    control_split_name: str | None = None
    control_eval_every_optimizer_steps: int | None = None
    control_max_batches: int | None = None

    # OOD evaluation (same cadence as validation when eval_every_optimizer_steps is set)
    ood_eval_datasets: dict[str, str] | None = None
    ood_max_batches: int | None = None

    # Early stopping
    enable_early_stopping: bool = False
    early_stop_train_loss_threshold: float | None = None

    # EMA for loss logging
    loss_ema_beta: float = 0.99

    # Rank regularization (LoRA only; inactive when rank_penalty_type == "none")
    # "entropy" minimizes negative logarithmic Rényi-2 entropy.
    rank_penalty_type: str = "none"  # "none" | "entropy"
    rank_penalty_weight: float = 0.0
    rank_penalty_targets: str = "all_lora_modules"
    record_rank_metrics: bool = False
    rank_metric_every_optimizer_steps: int | None = None
    rank_penalty_eps: float = 1e-8
    rank_penalty_reduction: str = "sum"  # "sum" (later: "mean")
    rank_penalty_warmup_steps: int = 0  # 0 = disabled; ramp to full weight
    rank_penalty_schedule_type: str = "linear"  # "linear" | "cosine" (if warmup > 0)
    rank_penalty_start_step: int = 0  # step S to start ramp; hold at w0 before S
    rank_penalty_initial_weight: float | None = None  # optional w0 for boost schedules

    # Retired geometry fields are serialized at their inert defaults.
    rank_penalty_geometry_type: str = "none"
    rank_penalty_geometry_e_on: float = 1e-4
    rank_penalty_geometry_e_full: float = 1e-3
    rank_penalty_geometry_alpha: float = 2.0
    rank_penalty_geometry_eps: float = 1e-12
    rank_penalty_geometry_aggregate: str = "mean"
    rank_penalty_geometry_detach: bool = True

    # Full finetuning only: device string for SVD on ΔW (e.g. "cpu"); None = param device
    ff_rank_metric_svd_device: str | None = None

    # Reproducibility
    random_seed: int = 0

    # Step diagnostics (grad norms, token audit, optional update ratios / sanity generate)
    log_grad_diagnostics: bool = True
    max_grad_norm: float | None = None
    log_token_audit: bool = True
    log_param_counts: bool = True
    baseline_eval_at_start: bool = False
    log_adapter_diagnostics: bool = True
    adapter_diagnostics_every_optimizer_steps: int | None = 1
    update_ratio_every_optimizer_steps: int | None = None
    update_ratio_track_patterns: list[str] | None = None
    sanity_generate_every_optimizer_steps: int | None = None
    sanity_generate_prompt: str | None = None
    sanity_generate_max_new_tokens: int = 64

    # Debug sample dumps (optional; rate-limited via DebugDumper)
    debug_dump_first_n_optimizer_steps: int = (
        0  # 0 = disabled; dump once per step in [1, N]
    )
    debug_dump_cooldown_optimizer_steps: int = (
        0  # minimum steps between dumps (0 = allow back-to-back)
    )
    debug_dump_max_events: int = 64
    debug_trigger_grad_norm_l2: float | None = (
        None  # dump when pre-clip grad L2 norm exceeds this
    )
    debug_trigger_loss_spike_ratio: float | None = (
        None  # dump when loss_raw > ratio * prior EMA
    )
    debug_dump_decode_tokens: bool = True
    debug_dump_text_max_chars: int = 2048

    def __post_init__(self) -> None:
        if self.dataset_revisions == {}:
            self.dataset_revisions = None

    @staticmethod
    def input_revision_identity(data: Mapping[str, Any]) -> dict[str, Any]:
        """Return just the explicit input pins that participate in run identity."""
        return {
            key: data[key]
            for key in _INPUT_REVISION_FIELDS
            if data.get(key) is not None
            and (key != "dataset_revisions" or data[key] != {})
        }

    @classmethod
    def config_hash_payload(cls, data: Mapping[str, Any]) -> dict[str, Any]:
        """Keep legacy hashes when new input revision fields are unset."""
        return {
            **{
                key: value
                for key, value in data.items()
                if key not in _INPUT_REVISION_FIELDS
            },
            **cls.input_revision_identity(data),
        }

    @classmethod
    def supported_fields_from_dict(cls, data: Mapping[str, Any]) -> dict[str, Any]:
        """Return ``data`` restricted to RunConfig fields without ignoring any key.

        Unknown keys raise instead of being dropped: a misspelled or unsupported
        setting must not silently fall back to a default. Keys in
        ``RETIRED_FIELD_INERT_VALUES`` are accepted only at their inert value, then
        dropped, so configs archived by earlier runs remain readable. Use this for
        partial dicts; use ``from_dict`` for full configs.

        Raises:
            ValueError: on unknown keys or a retired key with a non-inert value.
        """
        known = {f.name for f in fields(cls)}
        kwargs: dict[str, Any] = {}
        unknown: list[str] = []
        for key, value in data.items():
            if key in known:
                kwargs[key] = value
            elif key in _RETIRED_DPO_FIELD_INERT_VALUES:
                if value != _RETIRED_DPO_FIELD_INERT_VALUES[key]:
                    raise ValueError(
                        f"config field {key!r}={value!r} belongs to the removed DPO "
                        "objective; only supervised fine-tuning is implemented"
                    )
            elif key in _RETIRED_ADAPTER_FIELD_INERT_VALUES:
                if value != _RETIRED_ADAPTER_FIELD_INERT_VALUES[key]:
                    raise ValueError(
                        f"config field {key!r}={value!r} belongs to a removed "
                        "adapter parameterization; only standard LoRA is implemented"
                    )
            else:
                unknown.append(key)
        if unknown:
            raise ValueError(
                f"unknown RunConfig field(s): {sorted(unknown)}; "
                "see src/training/run_config.py for the supported fields"
            )
        return kwargs

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> RunConfig:
        """Build a config from a JSON object; see ``supported_fields_from_dict``.

        Call ``validate()`` on the result; this only checks which keys are present.
        """
        return cls(**cls.supported_fields_from_dict(data))

    def validate(self) -> None:
        """Check invariants. Raises ValueError if config is invalid."""
        model_revision_kwargs(self.base_model_id, self.base_model_revision)
        if self.model_dtype not in (None, "float32", "float16", "bfloat16"):
            raise ValueError(
                "model_dtype must be None, 'float32', 'float16', or 'bfloat16', "
                f"got {self.model_dtype!r}"
            )
        if self.context_length_tokens <= 0:
            raise ValueError(
                f"context_length_tokens must be positive, got {self.context_length_tokens}"
            )
        if self.max_train_documents is not None and self.max_train_documents < 1:
            raise ValueError(
                "max_train_documents must be >= 1 when set, "
                f"got {self.max_train_documents}"
            )
        if self.train_dataset_fraction is not None:
            if not (0.0 < self.train_dataset_fraction <= 1.0):
                raise ValueError(
                    "train_dataset_fraction must be in (0, 1] when set, "
                    f"got {self.train_dataset_fraction}"
                )
            if self.max_train_documents is not None:
                raise ValueError(
                    "train_dataset_fraction and max_train_documents are mutually exclusive; "
                    "set only one train-data limiter"
                )
        if self.batch_padding not in ("fixed", "dynamic"):
            raise ValueError(
                f"batch_padding must be 'fixed' or 'dynamic', got {self.batch_padding!r}"
            )
        allowed_supervision = ("assistant_only", "full")
        if self.supervision_mode not in allowed_supervision:
            raise ValueError(
                f"supervision_mode must be one of {allowed_supervision}, "
                f"got {self.supervision_mode!r}"
            )
        if self.objective_name != "sft":
            raise ValueError(
                "objective_name must be 'sft' (the DPO objective was removed), "
                f"got {self.objective_name!r}"
            )
        if self.adaptation_method not in ("ff", "lora"):
            raise ValueError(
                f"adaptation_method must be 'ff' or 'lora', got {self.adaptation_method!r}"
            )
        try:
            validate_fine_tuning_dataset_id(self.fine_tuning_dataset_id)
        except ValueError as exc:
            raise ValueError(
                f"fine_tuning_dataset_id={self.fine_tuning_dataset_id!r} is invalid: {exc}"
            ) from exc
        if self.control_dataset_id is not None:
            try:
                validate_fine_tuning_dataset_id(self.control_dataset_id)
            except ValueError as exc:
                raise ValueError(
                    f"control_dataset_id={self.control_dataset_id!r} is invalid: {exc}"
                ) from exc
        if self.adaptation_method == "ff":
            if (
                self.lora_rank is not None
                or self.lora_alpha is not None
                or self.lora_dropout is not None
            ):
                raise ValueError(
                    "LoRA params (lora_rank, lora_alpha, lora_dropout) must be None when adaptation_method is 'ff'"
                )
        else:
            if (
                self.lora_rank is None
                or self.lora_alpha is None
                or self.lora_dropout is None
            ):
                raise ValueError(
                    "LoRA params (lora_rank, lora_alpha, lora_dropout) must be set when adaptation_method is 'lora'"
                )
            if self.lora_rank <= 0:
                raise ValueError(f"lora_rank must be positive, got {self.lora_rank}")

        if self.adapter_type != "standard_lora":
            raise ValueError(
                "adapter_type must be 'standard_lora' (the only implemented adapter "
                f"parameterization), got {self.adapter_type!r}"
            )
        if self.micro_batch_size_sequences < 1:
            raise ValueError(
                f"micro_batch_size_sequences must be >= 1, got {self.micro_batch_size_sequences}"
            )
        if self.gradient_accumulation_steps < 1:
            raise ValueError(
                f"gradient_accumulation_steps must be >= 1, got {self.gradient_accumulation_steps}"
            )
        if self.learning_rate <= 0:
            raise ValueError(
                f"learning_rate must be positive, got {self.learning_rate}"
            )
        if self.optimizer_name not in ("adamw", "sgd"):
            raise ValueError(
                f"optimizer_name must be 'adamw' or 'sgd', got {self.optimizer_name!r}"
            )
        if self.weight_decay < 0:
            raise ValueError(
                f"weight_decay must be non-negative, got {self.weight_decay}"
            )
        if self.optimizer_name == "sgd":
            if self.sgd_momentum < 0:
                raise ValueError(
                    f"sgd_momentum must be non-negative, got {self.sgd_momentum}"
                )
            if self.sgd_nesterov and self.sgd_momentum <= 0:
                raise ValueError(
                    "sgd_nesterov requires sgd_momentum > 0, "
                    f"got sgd_momentum={self.sgd_momentum}"
                )
        if self.warmup_steps < 0:
            raise ValueError(
                f"warmup_steps must be non-negative, got {self.warmup_steps}"
            )
        allowed_lr_schedules = ("linear_warmup", "warmup_cosine")
        if self.lr_schedule_type not in allowed_lr_schedules:
            raise ValueError(
                f"lr_schedule_type must be one of {allowed_lr_schedules}, "
                f"got {self.lr_schedule_type!r}"
            )
        if not 0.0 <= self.lr_min_ratio <= 1.0:
            raise ValueError(f"lr_min_ratio must be in [0, 1], got {self.lr_min_ratio}")
        if self.lr_schedule_type == "linear_warmup":
            if self.lr_schedule_total_optimizer_steps is not None:
                raise ValueError(
                    "lr_schedule_total_optimizer_steps must be None when "
                    f"lr_schedule_type is 'linear_warmup', got {self.lr_schedule_total_optimizer_steps!r}"
                )
            if self.lr_min_ratio != 0.0:
                raise ValueError(
                    "lr_min_ratio must be 0 when lr_schedule_type is 'linear_warmup', "
                    f"got {self.lr_min_ratio}"
                )
        else:
            tot = self.lr_schedule_total_optimizer_steps
            if tot is None:
                raise ValueError(
                    "lr_schedule_total_optimizer_steps must be set when "
                    "lr_schedule_type is 'warmup_cosine'"
                )
            if tot < 1:
                raise ValueError(
                    "lr_schedule_total_optimizer_steps must be >= 1 for warmup_cosine, "
                    f"got {tot}"
                )
            if self.warmup_steps > tot:
                raise ValueError(
                    "warmup_steps must be <= lr_schedule_total_optimizer_steps for "
                    f"warmup_cosine, got warmup_steps={self.warmup_steps}, "
                    f"lr_schedule_total_optimizer_steps={tot}"
                )
        if self.max_tokens_to_train < 0:
            raise ValueError(
                f"max_tokens_to_train must be non-negative, got {self.max_tokens_to_train}"
            )
        if self.max_optimizer_steps is not None and self.max_optimizer_steps < 1:
            raise ValueError(
                "max_optimizer_steps must be >= 1 when set, "
                f"got {self.max_optimizer_steps}"
            )
        if self.max_epochs is not None and self.max_epochs < 1:
            raise ValueError(f"max_epochs must be >= 1 when set, got {self.max_epochs}")
        allowed_epoch_boundary_behaviors = (
            "recycle",
            "count_and_recycle",
            "count_and_stop",
        )
        if self.max_epochs is None:
            if self.epoch_boundary_behavior is not None:
                raise ValueError(
                    "epoch_boundary_behavior requires max_epochs to be set"
                )
        else:
            if self.epoch_boundary_behavior is None:
                raise ValueError(
                    "epoch_boundary_behavior must be set when max_epochs is set"
                )
            if self.epoch_boundary_behavior not in allowed_epoch_boundary_behaviors:
                raise ValueError(
                    "epoch_boundary_behavior must be one of "
                    f"{allowed_epoch_boundary_behaviors}, got {self.epoch_boundary_behavior!r}"
                )
            if self.epoch_boundary_behavior == "recycle":
                raise ValueError(
                    "epoch_boundary_behavior='recycle' is incompatible with max_epochs; "
                    "use 'count_and_recycle' or 'count_and_stop'"
                )
        if self.enable_early_stopping and self.early_stop_train_loss_threshold is None:
            raise ValueError(
                "early_stop_train_loss_threshold must be set when enable_early_stopping is True"
            )
        if self.loss_ema_beta <= 0 or self.loss_ema_beta > 1:
            raise ValueError(
                f"loss_ema_beta must be in (0, 1], got {self.loss_ema_beta}"
            )
        if (
            self.eval_every_optimizer_steps is not None
            and self.eval_every_optimizer_steps < 1
        ):
            raise ValueError(
                f"eval_every_optimizer_steps must be >= 1 when set, got {self.eval_every_optimizer_steps}"
            )
        if self.max_validation_batches is not None and self.max_validation_batches < 0:
            raise ValueError(
                f"max_validation_batches must be non-negative when set, got {self.max_validation_batches}"
            )
        if (
            self.checkpoint_every_optimizer_steps is not None
            and self.checkpoint_every_optimizer_steps < 1
        ):
            raise ValueError(
                f"checkpoint_every_optimizer_steps must be >= 1 when set, got {self.checkpoint_every_optimizer_steps}"
            )
        # Rank penalty: allowed types and invariants
        allowed_penalty_types = ("none", "entropy")
        if self.rank_penalty_type not in allowed_penalty_types:
            raise ValueError(
                f"rank_penalty_type must be one of {allowed_penalty_types}. The public "
                f"release does not implement {self.rank_penalty_type!r}."
            )
        if self.rank_penalty_type == "none":
            if self.rank_penalty_weight != 0.0:
                raise ValueError(
                    "rank_penalty_weight must be 0 when rank_penalty_type is 'none', "
                    f"got {self.rank_penalty_weight}"
                )
        else:
            if self.adaptation_method != "lora":
                raise ValueError(
                    "rank_penalty_type may only be set (non-'none') when adaptation_method is 'lora', "
                    f"got adaptation_method={self.adaptation_method!r}"
                )
            if self.rank_penalty_weight < 0:
                raise ValueError(
                    f"rank_penalty_weight must be non-negative, got {self.rank_penalty_weight}"
                )
        if self.rank_penalty_targets != "all_lora_modules":
            raise ValueError(
                f"rank_penalty_targets must be 'all_lora_modules', got {self.rank_penalty_targets!r}"
            )
        if (
            self.rank_metric_every_optimizer_steps is not None
            and self.rank_metric_every_optimizer_steps < 1
        ):
            raise ValueError(
                "rank_metric_every_optimizer_steps must be >= 1 when set, "
                f"got {self.rank_metric_every_optimizer_steps}"
            )
        if self.rank_penalty_eps < 0:
            raise ValueError(
                f"rank_penalty_eps must be non-negative, got {self.rank_penalty_eps}"
            )
        if self.rank_penalty_reduction not in ("sum", "mean"):
            raise ValueError(
                f"rank_penalty_reduction must be 'sum' or 'mean', got {self.rank_penalty_reduction!r}"
            )
        if self.rank_penalty_warmup_steps < 0:
            raise ValueError(
                f"rank_penalty_warmup_steps must be non-negative, got {self.rank_penalty_warmup_steps}"
            )
        if self.rank_penalty_start_step < 0:
            raise ValueError(
                f"rank_penalty_start_step must be non-negative, got {self.rank_penalty_start_step}"
            )
        if (
            self.rank_penalty_initial_weight is not None
            and self.rank_penalty_initial_weight < 0
        ):
            raise ValueError(
                "rank_penalty_initial_weight must be non-negative when set, "
                f"got {self.rank_penalty_initial_weight}"
            )
        allowed_rank_penalty_schedules = ("linear", "cosine")
        if self.rank_penalty_schedule_type not in allowed_rank_penalty_schedules:
            raise ValueError(
                "rank_penalty_schedule_type must be one of "
                f"{allowed_rank_penalty_schedules}, got {self.rank_penalty_schedule_type!r}"
            )
        # When the rank penalty is active, disallow schedule knobs that cannot take effect.
        # (Keep the inactive case permissive to avoid breaking baseline templates.)
        if self.rank_penalty_type != "none" and self.rank_penalty_weight > 0:
            if self.rank_penalty_warmup_steps <= 0:
                if self.rank_penalty_start_step != 0:
                    raise ValueError(
                        "rank_penalty_start_step must be 0 when rank_penalty_warmup_steps is 0 "
                        f"(no ramp); got rank_penalty_start_step={self.rank_penalty_start_step}"
                    )
                if self.rank_penalty_initial_weight is not None:
                    raise ValueError(
                        "rank_penalty_initial_weight must be None when rank_penalty_warmup_steps is 0 "
                        f"(no ramp); got rank_penalty_initial_weight={self.rank_penalty_initial_weight}"
                    )
        for field in fields(self):
            if not field.name.startswith("rank_penalty_geometry_"):
                continue
            value = getattr(self, field.name)
            if value != field.default or (
                isinstance(field.default, bool) and not isinstance(value, bool)
            ):
                raise ValueError(
                    f"{field.name} must retain its default {field.default!r}; "
                    "the public release does not implement norm-gate scheduling"
                )
        if self.ff_rank_metric_svd_device is not None:
            dev = self.ff_rank_metric_svd_device.strip()
            if not dev:
                raise ValueError("ff_rank_metric_svd_device must be non-empty when set")
            self.ff_rank_metric_svd_device = dev
        if self.ood_eval_datasets is not None:
            if not self.ood_eval_datasets:
                raise ValueError("ood_eval_datasets must be non-empty when set")
            cat_pat = re.compile(r"^[A-Za-z0-9_]+$")
            for category, dataset_id in self.ood_eval_datasets.items():
                if not cat_pat.fullmatch(category):
                    raise ValueError(
                        "ood_eval_datasets keys must match [A-Za-z0-9_]+ for stable "
                        f"metric names; got category={category!r}"
                    )
                if not isinstance(dataset_id, str) or not dataset_id.strip():
                    raise ValueError(
                        f"ood_eval_datasets[{category!r}] must be a non-empty string dataset id"
                    )
                if dataset_id.startswith(("local_jsonl:", "local_messages_jsonl:")):
                    continue
                try:
                    validate_fine_tuning_dataset_id(dataset_id)
                except ValueError as exc:
                    raise ValueError(
                        "ood_eval_datasets values must be local_jsonl:<path>, "
                        "local_messages_jsonl:<path>, or a built-in fine_tuning_dataset_id "
                        f"(see data.dataset_id_validation); category={category!r}, "
                        f"dataset_id={dataset_id!r}: {exc}"
                    ) from exc
        if self.dataset_revisions is not None:
            if not isinstance(self.dataset_revisions, dict):
                raise ValueError(
                    "dataset_revisions must map Hub repository IDs to revisions"
                )
            if not self.dataset_revisions:
                self.dataset_revisions = None
            else:
                dataset_ids = [self.fine_tuning_dataset_id]
                if self.control_dataset_id is not None:
                    dataset_ids.append(self.control_dataset_id)
                dataset_ids.extend((self.ood_eval_datasets or {}).values())
                used_repos = {
                    leaf.split(":", 1)[0]
                    for dataset_id in dataset_ids
                    for leaf in iter_dataset_ids(dataset_id)
                    if not leaf.startswith(("local_jsonl:", "local_messages_jsonl:"))
                }
                for key, revision in self.dataset_revisions.items():
                    if key not in used_repos:
                        raise ValueError(
                            f"dataset_revisions contains an unused Hub repository ID: {key!r}"
                        )
                    _validate_revision(f"dataset_revisions[{key!r}]", revision)
        if self.ood_max_batches is not None and self.ood_max_batches < 0:
            raise ValueError(
                f"ood_max_batches must be non-negative when set, got {self.ood_max_batches}"
            )
        if self.max_grad_norm is not None and self.max_grad_norm <= 0:
            raise ValueError(
                f"max_grad_norm must be positive when set, got {self.max_grad_norm}"
            )
        if self.adapter_diagnostics_every_optimizer_steps is not None:
            if self.adapter_diagnostics_every_optimizer_steps < 1:
                raise ValueError(
                    "adapter_diagnostics_every_optimizer_steps must be >= 1 when set, "
                    f"got {self.adapter_diagnostics_every_optimizer_steps}"
                )
        if self.update_ratio_every_optimizer_steps is not None:
            if self.update_ratio_every_optimizer_steps < 1:
                raise ValueError(
                    "update_ratio_every_optimizer_steps must be >= 1 when set, "
                    f"got {self.update_ratio_every_optimizer_steps}"
                )
            if (
                self.update_ratio_track_patterns is not None
                and not self.update_ratio_track_patterns
            ):
                raise ValueError(
                    "update_ratio_track_patterns must be a non-empty list when set"
                )
        if self.sanity_generate_every_optimizer_steps is not None:
            if self.sanity_generate_every_optimizer_steps < 1:
                raise ValueError(
                    "sanity_generate_every_optimizer_steps must be >= 1 when set, "
                    f"got {self.sanity_generate_every_optimizer_steps}"
                )
            if not (
                self.sanity_generate_prompt and self.sanity_generate_prompt.strip()
            ):
                raise ValueError(
                    "sanity_generate_prompt must be non-empty when "
                    "sanity_generate_every_optimizer_steps is set"
                )
        if self.sanity_generate_max_new_tokens < 1:
            raise ValueError(
                f"sanity_generate_max_new_tokens must be >= 1, got {self.sanity_generate_max_new_tokens}"
            )
        if self.debug_dump_first_n_optimizer_steps < 0:
            raise ValueError(
                "debug_dump_first_n_optimizer_steps must be non-negative, "
                f"got {self.debug_dump_first_n_optimizer_steps}"
            )
        if self.debug_dump_cooldown_optimizer_steps < 0:
            raise ValueError(
                "debug_dump_cooldown_optimizer_steps must be non-negative, "
                f"got {self.debug_dump_cooldown_optimizer_steps}"
            )
        if self.debug_dump_max_events < 1:
            raise ValueError(
                f"debug_dump_max_events must be >= 1, got {self.debug_dump_max_events}"
            )
        if (
            self.debug_trigger_grad_norm_l2 is not None
            and self.debug_trigger_grad_norm_l2 <= 0
        ):
            raise ValueError(
                "debug_trigger_grad_norm_l2 must be positive when set, "
                f"got {self.debug_trigger_grad_norm_l2}"
            )
        if (
            self.debug_trigger_loss_spike_ratio is not None
            and self.debug_trigger_loss_spike_ratio <= 0
        ):
            raise ValueError(
                "debug_trigger_loss_spike_ratio must be positive when set, "
                f"got {self.debug_trigger_loss_spike_ratio}"
            )
        if self.debug_dump_text_max_chars < 1:
            raise ValueError(
                f"debug_dump_text_max_chars must be >= 1, got {self.debug_dump_text_max_chars}"
            )

    def to_dict(self) -> dict[str, Any]:
        """Return a dict of all fields for artifact writing. Values are serialization-friendly."""
        out: dict[str, Any] = {}
        for f in fields(self):
            val = getattr(self, f.name)
            out[f.name] = None if f.name == "dataset_revisions" and val == {} else val
        return out
