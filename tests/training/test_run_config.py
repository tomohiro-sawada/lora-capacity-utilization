"""Tests for RunConfig: validation and to_dict."""

from __future__ import annotations

import json

import pytest

from training.resume_resolver import configs_compatible_for_resume
from training.run_config import RunConfig


@pytest.mark.parametrize("model_dtype", [None, "float32", "float16", "bfloat16"])
def test_run_config_model_dtype_json_roundtrip(model_dtype):
    config = _minimal_ff()
    config.model_dtype = model_dtype
    config.validate()
    payload = json.loads(json.dumps(config.to_dict()))
    assert payload["model_dtype"] == model_dtype
    restored = RunConfig(**payload)
    restored.validate()
    assert restored.to_dict() == config.to_dict()


def test_run_config_legacy_missing_model_dtype_defaults_to_none():
    payload = _minimal_ff().to_dict()
    payload.pop("model_dtype")
    config = RunConfig(**payload)
    config.validate()
    assert config.model_dtype is None
    assert config.to_dict()["model_dtype"] is None


@pytest.mark.parametrize(
    "model_dtype", ["auto", "fp32", "torch.float32", "float64", "", 32, False]
)
def test_run_config_rejects_invalid_model_dtype(model_dtype):
    config = _minimal_ff()
    config.model_dtype = model_dtype
    with pytest.raises(ValueError, match="model_dtype must be"):
        config.validate()


@pytest.mark.parametrize(
    "disk_dtype", ["missing", None, "float32", "float16", "bfloat16"]
)
@pytest.mark.parametrize(
    "incoming_dtype", ["missing", None, "float32", "float16", "bfloat16"]
)
def test_resume_model_dtype_compatibility(disk_dtype, incoming_dtype):
    disk = _minimal_ff().to_dict()
    incoming = _minimal_ff().to_dict()
    for payload, dtype in ((disk, disk_dtype), (incoming, incoming_dtype)):
        if dtype == "missing":
            payload.pop("model_dtype")
        else:
            payload["model_dtype"] = dtype
    compatible, reasons = configs_compatible_for_resume(disk, incoming)
    expected_disk = None if disk_dtype == "missing" else disk_dtype
    expected_incoming = None if incoming_dtype == "missing" else incoming_dtype
    assert compatible is (expected_disk == expected_incoming)
    if compatible:
        assert reasons == []
    else:
        assert reasons == [
            f"mismatch model_dtype: disk={expected_disk!r} incoming={expected_incoming!r}"
        ]


# --- Tests for minimal FF config ---


def test_run_config_minimal_ff_passes_validation():
    """Constructing a minimal FF config passes validation."""
    config = RunConfig(
        base_model_id="EleutherAI/pythia-70m",
        fine_tuning_dataset_id="openai/gsm8k",
        dataset_split_name_train="train",
        dataset_split_name_validation="validation",
        context_length_tokens=512,
        trainable_parameter_policy="mlp_w_down_only_frozen_norms_frozen_biases",
        adaptation_method="ff",
        lora_rank=None,
        lora_alpha=None,
        lora_dropout=None,
    )
    config.validate()


def test_run_config_minimal_ff_to_dict_contains_expected_keys():
    """to_dict() contains at least the key subset needed for artifacts."""
    config = RunConfig(
        base_model_id="EleutherAI/pythia-70m",
        fine_tuning_dataset_id="openai/gsm8k",
        dataset_split_name_train="train",
        dataset_split_name_validation="validation",
        context_length_tokens=512,
        trainable_parameter_policy="mlp_w_down_only_frozen_norms_frozen_biases",
        adaptation_method="ff",
        lora_rank=None,
        lora_alpha=None,
        lora_dropout=None,
    )
    d = config.to_dict()
    assert "base_model_id" in d
    assert "fine_tuning_dataset_id" in d
    assert "adaptation_method" in d
    assert d["adaptation_method"] == "ff"
    assert "context_length_tokens" in d
    assert d["context_length_tokens"] == 512


# --- Tests for LoRA config ---


def test_run_config_minimal_lora_passes_validation():
    """Constructing a minimal LoRA config passes validation."""
    config = RunConfig(
        base_model_id="EleutherAI/pythia-70m",
        fine_tuning_dataset_id="openai/gsm8k",
        dataset_split_name_train="train",
        dataset_split_name_validation="validation",
        context_length_tokens=512,
        trainable_parameter_policy="mlp_w_down_only_frozen_norms_frozen_biases",
        adaptation_method="lora",
        lora_rank=16,
        lora_alpha=32.0,
        lora_dropout=0.0,
    )
    config.validate()


def test_run_config_minimal_lora_to_dict_contains_expected_keys():
    """to_dict() for LoRA config contains LoRA fields."""
    config = RunConfig(
        base_model_id="EleutherAI/pythia-70m",
        fine_tuning_dataset_id="openai/gsm8k",
        dataset_split_name_train="train",
        dataset_split_name_validation="validation",
        context_length_tokens=512,
        trainable_parameter_policy="mlp_w_down_only_frozen_norms_frozen_biases",
        adaptation_method="lora",
        lora_rank=16,
        lora_alpha=32.0,
        lora_dropout=0.0,
    )
    d = config.to_dict()
    assert d["adaptation_method"] == "lora"
    assert d["lora_rank"] == 16
    assert d["lora_alpha"] == 32.0
    assert d["lora_dropout"] == 0.0


# --- Tests for invalid combinations ---


def test_run_config_ff_with_lora_rank_fails_validation():
    """adaptation_method='ff' but lora_rank set fails validation."""
    config = RunConfig(
        base_model_id="EleutherAI/pythia-70m",
        fine_tuning_dataset_id="openai/gsm8k",
        dataset_split_name_train="train",
        dataset_split_name_validation="validation",
        context_length_tokens=512,
        trainable_parameter_policy="mlp_w_down_only_frozen_norms_frozen_biases",
        adaptation_method="ff",
        lora_rank=16,
        lora_alpha=None,
        lora_dropout=None,
    )
    with pytest.raises(
        ValueError, match="LoRA params.*must be None when adaptation_method is 'ff'"
    ):
        config.validate()


def test_run_config_lora_with_missing_lora_params_fails_validation():
    """adaptation_method='lora' but lora_rank None fails validation."""
    config = RunConfig(
        base_model_id="EleutherAI/pythia-70m",
        fine_tuning_dataset_id="openai/gsm8k",
        dataset_split_name_train="train",
        dataset_split_name_validation="validation",
        context_length_tokens=512,
        trainable_parameter_policy="mlp_w_down_only_frozen_norms_frozen_biases",
        adaptation_method="lora",
        lora_rank=None,
        lora_alpha=32.0,
        lora_dropout=0.0,
    )
    with pytest.raises(
        ValueError, match="LoRA params.*must be set when adaptation_method is 'lora'"
    ):
        config.validate()


def test_run_config_invalid_adaptation_method_fails_validation():
    """adaptation_method not 'ff' or 'lora' fails validation."""
    config = RunConfig(
        base_model_id="EleutherAI/pythia-70m",
        fine_tuning_dataset_id="openai/gsm8k",
        dataset_split_name_train="train",
        dataset_split_name_validation="validation",
        context_length_tokens=512,
        trainable_parameter_policy="mlp_w_down_only_frozen_norms_frozen_biases",
        adaptation_method="qlora",
        lora_rank=None,
        lora_alpha=None,
        lora_dropout=None,
    )
    with pytest.raises(ValueError, match="adaptation_method must be 'ff' or 'lora'"):
        config.validate()


def test_run_config_non_positive_context_length_fails_validation():
    """context_length_tokens <= 0 fails validation."""
    config = RunConfig(
        base_model_id="EleutherAI/pythia-70m",
        fine_tuning_dataset_id="openai/gsm8k",
        dataset_split_name_train="train",
        dataset_split_name_validation="validation",
        context_length_tokens=0,
        trainable_parameter_policy="mlp_w_down_only_frozen_norms_frozen_biases",
        adaptation_method="ff",
        lora_rank=None,
        lora_alpha=None,
        lora_dropout=None,
    )
    with pytest.raises(ValueError, match="context_length_tokens must be positive"):
        config.validate()


def test_run_config_invalid_batch_padding_fails_validation():
    """batch_padding not 'fixed' or 'dynamic' fails validation."""
    config = RunConfig(
        base_model_id="EleutherAI/pythia-70m",
        fine_tuning_dataset_id="openai/gsm8k",
        dataset_split_name_train="train",
        dataset_split_name_validation="validation",
        context_length_tokens=512,
        trainable_parameter_policy="mlp_w_down_only_frozen_norms_frozen_biases",
        adaptation_method="ff",
        lora_rank=None,
        lora_alpha=None,
        lora_dropout=None,
        batch_padding="longest",
    )
    with pytest.raises(ValueError, match="batch_padding must be 'fixed' or 'dynamic'"):
        config.validate()


def test_run_config_early_stopping_without_threshold_fails_validation():
    """enable_early_stopping True but early_stop_train_loss_threshold None fails."""
    config = RunConfig(
        base_model_id="EleutherAI/pythia-70m",
        fine_tuning_dataset_id="openai/gsm8k",
        dataset_split_name_train="train",
        dataset_split_name_validation="validation",
        context_length_tokens=512,
        trainable_parameter_policy="mlp_w_down_only_frozen_norms_frozen_biases",
        adaptation_method="ff",
        lora_rank=None,
        lora_alpha=None,
        lora_dropout=None,
        enable_early_stopping=True,
        early_stop_train_loss_threshold=None,
    )
    with pytest.raises(ValueError, match="early_stop_train_loss_threshold must be set"):
        config.validate()


def test_run_config_warmup_steps_zero_passes_validation():
    """warmup_steps=0 (disabled) passes validation."""
    config = RunConfig(
        base_model_id="EleutherAI/pythia-70m",
        fine_tuning_dataset_id="openai/gsm8k",
        dataset_split_name_train="train",
        dataset_split_name_validation="validation",
        context_length_tokens=512,
        trainable_parameter_policy="mlp_w_down_only_frozen_norms_frozen_biases",
        adaptation_method="ff",
        lora_rank=None,
        lora_alpha=None,
        lora_dropout=None,
        warmup_steps=0,
    )
    config.validate()
    assert config.warmup_steps == 0


def test_run_config_warmup_steps_negative_fails_validation():
    """warmup_steps < 0 fails validation."""
    config = RunConfig(
        base_model_id="EleutherAI/pythia-70m",
        fine_tuning_dataset_id="openai/gsm8k",
        dataset_split_name_train="train",
        dataset_split_name_validation="validation",
        context_length_tokens=512,
        trainable_parameter_policy="mlp_w_down_only_frozen_norms_frozen_biases",
        adaptation_method="ff",
        lora_rank=None,
        lora_alpha=None,
        lora_dropout=None,
        warmup_steps=-1,
    )
    with pytest.raises(ValueError, match="warmup_steps must be non-negative"):
        config.validate()


def test_run_config_warmup_cosine_valid_passes():
    """warmup_cosine with total steps and min_ratio passes."""
    config = RunConfig(
        base_model_id="EleutherAI/pythia-70m",
        fine_tuning_dataset_id="openai/gsm8k",
        dataset_split_name_train="train",
        dataset_split_name_validation="validation",
        context_length_tokens=512,
        trainable_parameter_policy="mlp_w_down_only_frozen_norms_frozen_biases",
        adaptation_method="ff",
        lora_rank=None,
        lora_alpha=None,
        lora_dropout=None,
        lr_schedule_type="warmup_cosine",
        lr_schedule_total_optimizer_steps=100,
        warmup_steps=10,
        lr_min_ratio=0.1,
    )
    config.validate()


def test_run_config_warmup_cosine_missing_total_fails():
    """warmup_cosine without lr_schedule_total_optimizer_steps fails."""
    config = RunConfig(
        base_model_id="EleutherAI/pythia-70m",
        fine_tuning_dataset_id="openai/gsm8k",
        dataset_split_name_train="train",
        dataset_split_name_validation="validation",
        context_length_tokens=512,
        trainable_parameter_policy="mlp_w_down_only_frozen_norms_frozen_biases",
        adaptation_method="ff",
        lora_rank=None,
        lora_alpha=None,
        lora_dropout=None,
        lr_schedule_type="warmup_cosine",
    )
    with pytest.raises(
        ValueError, match="lr_schedule_total_optimizer_steps must be set"
    ):
        config.validate()


def test_run_config_linear_warmup_rejects_cosine_total():
    """linear_warmup must not set lr_schedule_total_optimizer_steps."""
    config = RunConfig(
        base_model_id="EleutherAI/pythia-70m",
        fine_tuning_dataset_id="openai/gsm8k",
        dataset_split_name_train="train",
        dataset_split_name_validation="validation",
        context_length_tokens=512,
        trainable_parameter_policy="mlp_w_down_only_frozen_norms_frozen_biases",
        adaptation_method="ff",
        lora_rank=None,
        lora_alpha=None,
        lora_dropout=None,
        lr_schedule_total_optimizer_steps=50,
    )
    with pytest.raises(
        ValueError, match="lr_schedule_total_optimizer_steps must be None"
    ):
        config.validate()


def test_run_config_eval_every_steps_zero_fails_validation():
    """eval_every_optimizer_steps < 1 when set fails validation."""
    config = RunConfig(
        base_model_id="EleutherAI/pythia-70m",
        fine_tuning_dataset_id="openai/gsm8k",
        dataset_split_name_train="train",
        dataset_split_name_validation="validation",
        context_length_tokens=512,
        trainable_parameter_policy="mlp_w_down_only",
        adaptation_method="ff",
        lora_rank=None,
        lora_alpha=None,
        lora_dropout=None,
        eval_every_optimizer_steps=0,
    )
    with pytest.raises(ValueError, match="eval_every_optimizer_steps"):
        config.validate()


def test_run_config_max_tokens_to_train_negative_fails_validation():
    """max_tokens_to_train < 0 fails validation."""
    config = RunConfig(
        base_model_id="EleutherAI/pythia-70m",
        fine_tuning_dataset_id="openai/gsm8k",
        dataset_split_name_train="train",
        dataset_split_name_validation="validation",
        context_length_tokens=512,
        trainable_parameter_policy="mlp_w_down_only_frozen_norms_frozen_biases",
        adaptation_method="ff",
        lora_rank=None,
        lora_alpha=None,
        lora_dropout=None,
        max_tokens_to_train=-1,
    )
    with pytest.raises(ValueError, match="max_tokens_to_train must be non-negative"):
        config.validate()


def test_run_config_max_optimizer_steps_none_passes_validation():
    """max_optimizer_steps=None leaves training budget unconstrained by step count."""
    config = RunConfig(
        base_model_id="EleutherAI/pythia-70m",
        fine_tuning_dataset_id="openai/gsm8k",
        dataset_split_name_train="train",
        dataset_split_name_validation="validation",
        context_length_tokens=512,
        trainable_parameter_policy="mlp_w_down_only_frozen_norms_frozen_biases",
        adaptation_method="ff",
        lora_rank=None,
        lora_alpha=None,
        lora_dropout=None,
        max_optimizer_steps=None,
    )
    config.validate()


@pytest.mark.parametrize("max_optimizer_steps", [0, -1])
def test_run_config_max_optimizer_steps_invalid_fails_validation(
    max_optimizer_steps: int,
):
    """max_optimizer_steps must be positive when set."""
    config = RunConfig(
        base_model_id="EleutherAI/pythia-70m",
        fine_tuning_dataset_id="openai/gsm8k",
        dataset_split_name_train="train",
        dataset_split_name_validation="validation",
        context_length_tokens=512,
        trainable_parameter_policy="mlp_w_down_only_frozen_norms_frozen_biases",
        adaptation_method="ff",
        lora_rank=None,
        lora_alpha=None,
        lora_dropout=None,
        max_optimizer_steps=max_optimizer_steps,
    )
    with pytest.raises(ValueError, match="max_optimizer_steps must be >= 1"):
        config.validate()


def test_run_config_token_and_step_budgets_can_coexist():
    """Token and step budgets can both be set so trainer may stop at either limit."""
    config = RunConfig(
        base_model_id="EleutherAI/pythia-70m",
        fine_tuning_dataset_id="openai/gsm8k",
        dataset_split_name_train="train",
        dataset_split_name_validation="validation",
        context_length_tokens=512,
        trainable_parameter_policy="mlp_w_down_only_frozen_norms_frozen_biases",
        adaptation_method="ff",
        lora_rank=None,
        lora_alpha=None,
        lora_dropout=None,
        max_tokens_to_train=4096,
        max_optimizer_steps=8,
    )
    config.validate()


# --- Tests for epoch and train-fraction controls ---


def test_run_config_train_dataset_fraction_valid_passes_validation():
    config = _minimal_ff()
    config.train_dataset_fraction = 0.1
    config.validate()


def test_run_config_train_dataset_fraction_out_of_range_fails():
    config = _minimal_ff()
    config.train_dataset_fraction = 1.5
    with pytest.raises(ValueError, match="train_dataset_fraction must be in"):
        config.validate()


def test_run_config_train_fraction_and_max_train_documents_conflict():
    config = _minimal_ff()
    config.train_dataset_fraction = 0.1
    config.max_train_documents = 10
    with pytest.raises(ValueError, match="mutually exclusive"):
        config.validate()


def test_run_config_epoch_controls_count_and_stop_pass_validation():
    config = _minimal_ff()
    config.max_epochs = 2
    config.epoch_boundary_behavior = "count_and_stop"
    config.validate()


def test_run_config_epoch_controls_reject_recycle_with_max_epochs():
    config = _minimal_ff()
    config.max_epochs = 2
    config.epoch_boundary_behavior = "recycle"
    with pytest.raises(ValueError, match="incompatible with max_epochs"):
        config.validate()


def test_run_config_epoch_controls_require_pairing():
    config = _minimal_ff()
    config.max_epochs = 2
    with pytest.raises(ValueError, match="epoch_boundary_behavior must be set"):
        config.validate()
    config2 = _minimal_ff()
    config2.epoch_boundary_behavior = "count_and_stop"
    with pytest.raises(ValueError, match="requires max_epochs"):
        config2.validate()


# --- Tests for rank penalty validation ---


def test_run_config_rank_penalty_non_none_requires_lora():
    """rank_penalty_type != 'none' with adaptation_method='ff' fails validation."""
    config = RunConfig(
        base_model_id="EleutherAI/pythia-70m",
        fine_tuning_dataset_id="openai/gsm8k",
        dataset_split_name_train="train",
        dataset_split_name_validation="validation",
        context_length_tokens=512,
        trainable_parameter_policy="mlp_w_down_only_frozen_norms_frozen_biases",
        adaptation_method="ff",
        lora_rank=None,
        lora_alpha=None,
        lora_dropout=None,
        rank_penalty_type="entropy",
        rank_penalty_weight=0.01,
    )
    with pytest.raises(
        ValueError,
        match="rank_penalty_type may only be set.*when adaptation_method is 'lora'",
    ):
        config.validate()


def test_run_config_rank_penalty_none_requires_zero_weight():
    """rank_penalty_type='none' with non-zero weight fails validation."""
    config = RunConfig(
        base_model_id="EleutherAI/pythia-70m",
        fine_tuning_dataset_id="openai/gsm8k",
        dataset_split_name_train="train",
        dataset_split_name_validation="validation",
        context_length_tokens=512,
        trainable_parameter_policy="mlp_w_down_only_frozen_norms_frozen_biases",
        adaptation_method="lora",
        lora_rank=16,
        lora_alpha=32.0,
        lora_dropout=0.0,
        rank_penalty_type="none",
        rank_penalty_weight=0.01,
    )
    with pytest.raises(
        ValueError,
        match="rank_penalty_weight must be 0 when rank_penalty_type is 'none'",
    ):
        config.validate()


def test_run_config_rank_penalty_lora_entropy_passes_validation():
    """LoRA with rank_penalty_type=entropy and positive weight passes validation."""
    config = RunConfig(
        base_model_id="EleutherAI/pythia-70m",
        fine_tuning_dataset_id="openai/gsm8k",
        dataset_split_name_train="train",
        dataset_split_name_validation="validation",
        context_length_tokens=512,
        trainable_parameter_policy="mlp_w_down_only_frozen_norms_frozen_biases",
        adaptation_method="lora",
        lora_rank=16,
        lora_alpha=32.0,
        lora_dropout=0.0,
        rank_penalty_type="entropy",
        rank_penalty_weight=0.01,
    )
    config.validate()
    assert config.rank_penalty_type == "entropy"
    assert config.rank_penalty_weight == 0.01


def test_run_config_rank_penalty_schedule_type_invalid_fails():
    """rank_penalty_schedule_type must be linear or cosine."""
    config = RunConfig(
        base_model_id="EleutherAI/pythia-70m",
        fine_tuning_dataset_id="openai/gsm8k",
        dataset_split_name_train="train",
        dataset_split_name_validation="validation",
        context_length_tokens=512,
        trainable_parameter_policy="mlp_w_down_only_frozen_norms_frozen_biases",
        adaptation_method="lora",
        lora_rank=16,
        lora_alpha=32.0,
        lora_dropout=0.0,
        rank_penalty_type="entropy",
        rank_penalty_weight=0.01,
        rank_penalty_schedule_type="exponential",
    )
    with pytest.raises(
        ValueError,
        match="rank_penalty_schedule_type must be one of",
    ):
        config.validate()


def test_run_config_rank_penalty_cosine_schedule_passes_with_entropy_lora():
    """Cosine rank-penalty warmup schedule validates with active entropy penalty."""
    config = RunConfig(
        base_model_id="EleutherAI/pythia-70m",
        fine_tuning_dataset_id="openai/gsm8k",
        dataset_split_name_train="train",
        dataset_split_name_validation="validation",
        context_length_tokens=512,
        trainable_parameter_policy="mlp_w_down_only_frozen_norms_frozen_biases",
        adaptation_method="lora",
        lora_rank=16,
        lora_alpha=32.0,
        lora_dropout=0.0,
        rank_penalty_type="entropy",
        rank_penalty_weight=0.01,
        rank_penalty_warmup_steps=100,
        rank_penalty_schedule_type="cosine",
    )
    config.validate()
    assert config.rank_penalty_schedule_type == "cosine"
    assert config.rank_penalty_warmup_steps == 100


# --- Tests for extended rank-penalty schedule knobs ---


def test_run_config_rank_penalty_start_step_negative_fails():
    config = RunConfig(
        base_model_id="EleutherAI/pythia-70m",
        fine_tuning_dataset_id="openai/gsm8k",
        dataset_split_name_train="train",
        dataset_split_name_validation="validation",
        context_length_tokens=512,
        trainable_parameter_policy="mlp_w_down_only_frozen_norms_frozen_biases",
        adaptation_method="lora",
        lora_rank=16,
        lora_alpha=32.0,
        lora_dropout=0.0,
        rank_penalty_type="entropy",
        rank_penalty_weight=0.01,
        rank_penalty_warmup_steps=10,
        rank_penalty_start_step=-1,
    )
    with pytest.raises(
        ValueError, match="rank_penalty_start_step must be non-negative"
    ):
        config.validate()


def test_run_config_rank_penalty_initial_weight_negative_fails():
    config = RunConfig(
        base_model_id="EleutherAI/pythia-70m",
        fine_tuning_dataset_id="openai/gsm8k",
        dataset_split_name_train="train",
        dataset_split_name_validation="validation",
        context_length_tokens=512,
        trainable_parameter_policy="mlp_w_down_only_frozen_norms_frozen_biases",
        adaptation_method="lora",
        lora_rank=16,
        lora_alpha=32.0,
        lora_dropout=0.0,
        rank_penalty_type="entropy",
        rank_penalty_weight=0.01,
        rank_penalty_warmup_steps=10,
        rank_penalty_initial_weight=-0.1,
    )
    with pytest.raises(
        ValueError, match="rank_penalty_initial_weight must be non-negative"
    ):
        config.validate()


def test_run_config_active_rank_penalty_disallows_schedule_knobs_without_ramp():
    """If warmup_steps==0 (no ramp), start_step and initial_weight must be default when penalty active."""
    config = RunConfig(
        base_model_id="EleutherAI/pythia-70m",
        fine_tuning_dataset_id="openai/gsm8k",
        dataset_split_name_train="train",
        dataset_split_name_validation="validation",
        context_length_tokens=512,
        trainable_parameter_policy="mlp_w_down_only_frozen_norms_frozen_biases",
        adaptation_method="lora",
        lora_rank=16,
        lora_alpha=32.0,
        lora_dropout=0.0,
        rank_penalty_type="entropy",
        rank_penalty_weight=0.01,
        rank_penalty_warmup_steps=0,
        rank_penalty_start_step=5,
    )
    with pytest.raises(ValueError, match="rank_penalty_start_step must be 0"):
        config.validate()

    config2 = RunConfig(
        base_model_id="EleutherAI/pythia-70m",
        fine_tuning_dataset_id="openai/gsm8k",
        dataset_split_name_train="train",
        dataset_split_name_validation="validation",
        context_length_tokens=512,
        trainable_parameter_policy="mlp_w_down_only_frozen_norms_frozen_biases",
        adaptation_method="lora",
        lora_rank=16,
        lora_alpha=32.0,
        lora_dropout=0.0,
        rank_penalty_type="entropy",
        rank_penalty_weight=0.01,
        rank_penalty_warmup_steps=0,
        rank_penalty_initial_weight=0.001,
    )
    with pytest.raises(ValueError, match="rank_penalty_initial_weight must be None"):
        config2.validate()


# --- OOD eval datasets ---


def _minimal_ff() -> RunConfig:
    return RunConfig(
        base_model_id="EleutherAI/pythia-70m",
        fine_tuning_dataset_id="openai/gsm8k",
        dataset_split_name_train="train",
        dataset_split_name_validation="validation",
        context_length_tokens=512,
        trainable_parameter_policy="mlp_w_down_only_frozen_norms_frozen_biases",
        adaptation_method="ff",
        lora_rank=None,
        lora_alpha=None,
        lora_dropout=None,
    )


def test_run_config_ood_eval_datasets_valid_passes():
    """Non-empty ood_eval_datasets with local_jsonl ids passes."""
    config = _minimal_ff()
    config.ood_eval_datasets = {
        "github": "local_jsonl:artifacts/datasets/pile_subset_samples/github_n100_train.jsonl"
    }
    config.ood_max_batches = 5
    config.validate()


def test_run_config_ood_eval_datasets_empty_fails():
    """ood_eval_datasets={} fails validation."""
    config = _minimal_ff()
    config.ood_eval_datasets = {}
    with pytest.raises(ValueError, match="ood_eval_datasets must be non-empty"):
        config.validate()


def test_run_config_ood_category_key_invalid_fails():
    """OOD category keys must be [A-Za-z0-9_]+."""
    config = _minimal_ff()
    config.ood_eval_datasets = {
        "bad-key": "local_jsonl:/tmp/x.jsonl",
    }
    with pytest.raises(ValueError, match="ood_eval_datasets keys"):
        config.validate()


def test_run_config_ood_dataset_id_accepts_builtin_hf_ids():
    """OOD may use built-in Hub dataset ids (same vocabulary as fine_tuning_dataset_id)."""
    config = _minimal_ff()
    config.ood_eval_datasets = {
        "gsm8k": "openai/gsm8k",
        "wmt_cs_en": "wmt/wmt19:cs-en",
        "aya_hausa": "CohereLabs/aya_dataset:Hausa",
    }
    config.validate()


def test_run_config_ood_dataset_id_unknown_builtin_fails():
    config = _minimal_ff()
    config.ood_eval_datasets = {"x": "not_a_registered/dataset_id"}
    with pytest.raises(ValueError, match="ood_eval_datasets values must"):
        config.validate()


def test_run_config_ood_eval_accepts_local_messages_jsonl():
    config = _minimal_ff()
    config.ood_eval_datasets = {"ds": "local_messages_jsonl:/tmp/messages.jsonl"}
    config.validate()


def test_run_config_ood_max_batches_negative_fails():
    config = _minimal_ff()
    config.ood_max_batches = -1
    with pytest.raises(ValueError, match="ood_max_batches"):
        config.validate()


# --- Rank penalty geometry schedule ---


def _minimal_lora_entropy() -> RunConfig:
    return RunConfig(
        base_model_id="EleutherAI/pythia-70m",
        fine_tuning_dataset_id="openai/gsm8k",
        dataset_split_name_train="train",
        dataset_split_name_validation="validation",
        context_length_tokens=512,
        trainable_parameter_policy="mlp_w_down_only",
        adaptation_method="lora",
        lora_rank=16,
        lora_alpha=32.0,
        lora_dropout=0.0,
        rank_penalty_type="entropy",
        rank_penalty_weight=0.01,
        rank_penalty_targets="all_lora_modules",
        rank_penalty_eps=1e-8,
        rank_penalty_reduction="sum",
        rank_penalty_warmup_steps=0,
    )


@pytest.mark.parametrize("weight", [0.1, 0.01, 0.001, 10.0])
@pytest.mark.parametrize("reduction", ["sum", "mean"])
@pytest.mark.parametrize("rank", [64, 256, 512])
def test_run_config_renyi2_ablation_json_roundtrip(weight, reduction, rank):
    config = _minimal_lora_entropy()
    config.base_model_id = "Qwen/Qwen2.5-0.5B"
    config.model_dtype = "float32"
    config.lora_rank = rank
    config.rank_penalty_weight = weight
    config.rank_penalty_reduction = reduction
    config.validate()
    payload = json.loads(json.dumps(config.to_dict()))
    restored = RunConfig(**payload)
    restored.validate()
    assert restored.to_dict() == config.to_dict()
    assert payload["rank_penalty_type"] == "entropy"
    assert payload["rank_penalty_weight"] == weight
    assert payload["rank_penalty_reduction"] == reduction
    assert payload["lora_rank"] == rank
    assert payload["adapter_type"] == "standard_lora"
    assert payload["model_dtype"] == "float32"


def test_run_config_rejects_retired_renyi2_rank_mode():
    config = _minimal_lora_entropy()
    config.rank_penalty_type = "renyi2_rank"
    with pytest.raises(ValueError, match="release does not implement.*renyi2_rank"):
        config.validate()


def test_run_config_entropy_rejects_negative_weight():
    config = _minimal_lora_entropy()
    config.rank_penalty_weight = -0.1
    with pytest.raises(ValueError, match="rank_penalty_weight must be non-negative"):
        config.validate()


def test_run_config_rejects_unknown_renyi2_mode():
    config = _minimal_lora_entropy()
    config.rank_penalty_type = "renyi2"
    with pytest.raises(ValueError, match="rank_penalty_type must be one of"):
        config.validate()


@pytest.mark.parametrize(
    ("field", "setting"),
    [
        ("rank_penalty_geometry_type", "norm_gate"),
        ("rank_penalty_geometry_type", "bogus"),
        ("rank_penalty_geometry_e_on", 0.01),
        ("rank_penalty_geometry_e_full", 0.1),
        ("rank_penalty_geometry_alpha", 3.0),
        ("rank_penalty_geometry_eps", 0.0),
        ("rank_penalty_geometry_aggregate", "min"),
        ("rank_penalty_geometry_detach", False),
    ],
)
def test_run_config_rejects_nondefault_geometry_fields(field, setting):
    cfg = _minimal_lora_entropy()
    setattr(cfg, field, setting)
    with pytest.raises(ValueError, match=field):
        cfg.validate()


def test_run_config_rejects_dpo_objective():
    """Only supervised fine-tuning is implemented; DPO must not validate."""
    config = _minimal_ff()
    config.objective_name = "dpo"
    with pytest.raises(ValueError, match="objective_name must be 'sft'"):
        config.validate()


@pytest.mark.parametrize(
    "adapter_type",
    [
        "norm_bounded_lora",
        "lora_xs",
        "singlora",
        "vera",
        "svf",
        "pissa",
        "tinylora",
        "orthogonal_lora",
    ],
)
def test_run_config_rejects_removed_adapter_types(adapter_type):
    """Only standard LoRA is implemented; removed parameterizations must not validate."""
    config = _minimal_lora_entropy()
    config.adapter_type = adapter_type
    with pytest.raises(ValueError, match="adapter_type must be 'standard_lora'"):
        config.validate()


@pytest.mark.parametrize(
    "penalty_type", ["frobenius", "jensen", "schatten2", "erank", "nrank", "srank"]
)
def test_run_config_rejects_removed_penalty_types(penalty_type):
    """The Frobenius objective and metric-only penalty types are no longer accepted."""
    config = _minimal_lora_entropy()
    config.rank_penalty_type = penalty_type
    with pytest.raises(ValueError, match="rank_penalty_type must be one of"):
        config.validate()


def test_run_config_from_dict_round_trips_serialized_config():
    config = _minimal_lora_entropy()
    restored = RunConfig.from_dict(config.to_dict())
    restored.validate()
    assert restored == config


def test_run_config_from_dict_rejects_unknown_fields():
    """A misspelled setting must fail instead of silently taking its default."""
    data = _minimal_lora_entropy().to_dict()
    data["rank_penalty_wieght"] = 1.0
    with pytest.raises(ValueError, match="rank_penalty_wieght"):
        RunConfig.from_dict(data)


def test_run_config_from_dict_accepts_retired_fields_only_when_inert():
    """Archived configs carry removed DPO and adapter fields at inert values."""
    from training.run_config import RETIRED_FIELD_INERT_VALUES

    archived = {**_minimal_lora_entropy().to_dict(), **RETIRED_FIELD_INERT_VALUES}
    restored = RunConfig.from_dict(archived)
    assert restored == _minimal_lora_entropy()
    assert not set(RETIRED_FIELD_INERT_VALUES) & set(restored.to_dict())

    for field_name, non_inert in (
        ("dpo_beta", 0.2),
        ("dpo_reference_strategy", "disable_adapter"),
        ("preference_dataset_id", "local_preference_messages_jsonl:pairs.jsonl"),
        # A config written for a removed adapter must not load as standard LoRA.
        ("spectral_bound_delta", 1.0),
        ("svf_start_index", 3),
        ("vera_d_init", 0.2),
        ("tinylora_n_tie", 65536),
        ("orthogonal_num_frozen_sv", 4),
        ("singlora_ramp_steps", 10),
    ):
        with pytest.raises(ValueError, match=field_name):
            RunConfig.from_dict({**archived, field_name: non_inert})


def test_supported_fields_from_dict_accepts_partial_templates():
    """Sweep templates omit grid-owned fields but still may not carry unknown keys."""
    template = {"context_length_tokens": 512, "dpo_beta": 0.1}
    assert RunConfig.supported_fields_from_dict(template) == {
        "context_length_tokens": 512
    }
    with pytest.raises(ValueError, match="unknown RunConfig field"):
        RunConfig.supported_fields_from_dict({"not_a_field": 1})


def test_empty_dataset_revisions_normalize_to_none():
    config = RunConfig.from_dict({**_minimal_ff().to_dict(), "dataset_revisions": {}})
    config.validate()
    assert config.dataset_revisions is None
    assert config.to_dict()["dataset_revisions"] is None


@pytest.mark.parametrize("value", [True, "", " leading", "space inside"])
def test_rejects_invalid_base_model_revision(value):
    config = _minimal_ff()
    config.base_model_revision = value
    with pytest.raises(ValueError, match="base_model_revision"):
        config.validate()


def test_local_canonical_snapshot_must_match_model_revision(tmp_path):
    config = _minimal_ff()
    revision = "a" * 40
    snapshot = tmp_path / "models--org--model" / "snapshots" / revision
    snapshot.mkdir(parents=True)
    config.base_model_id = str(snapshot)
    config.base_model_revision = revision
    config.validate()
    config.base_model_revision = "b" * 40
    with pytest.raises(ValueError, match="local Hugging Face snapshot"):
        config.validate()


@pytest.mark.parametrize(
    ("mapping", "error"),
    [
        ([], "must map Hub repository IDs"),
        ({"openai/gsm8k": ""}, "non-empty revision"),
        ({"openai/gsm8k": None}, "non-empty revision"),
        ({"openai/gsm8k:main": "a"}, "unused Hub repository ID"),
        ({"wmt/wmt19": "a"}, "unused Hub repository ID"),
    ],
)
def test_rejects_invalid_or_unused_dataset_revisions(mapping, error):
    config = _minimal_ff()
    config.fine_tuning_dataset_id = "openai/gsm8k"
    config.dataset_revisions = mapping
    with pytest.raises(ValueError, match=error):
        config.validate()


def test_dataset_revisions_admit_mixture_leaves_and_evaluation_sources():
    config = _minimal_ff()
    config.fine_tuning_dataset_id = "mix:openai/gsm8k|local_jsonl:train.jsonl"
    config.control_dataset_id = "wmt/wmt19:cs-en"
    config.ood_eval_datasets = {"aya_hausa": "CohereLabs/aya_dataset:Hausa"}
    config.dataset_revisions = {
        "openai/gsm8k": "a" * 40,
        "wmt/wmt19": "b" * 40,
        "CohereLabs/aya_dataset": "c" * 40,
    }
    config.validate()
