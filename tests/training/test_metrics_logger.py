"""Tests for metrics_logger: NoOp, _safe_exp, resolve_wandb_run_spec."""

from __future__ import annotations

import math
from pathlib import Path

import pytest

from training.metrics_logger import (
    NoOpMetricsLogger,
    _safe_exp,
    resolve_wandb_run_spec,
)
from training.run_config import RunConfig


# --- Tests for _safe_exp ---


def test_safe_exp_normal_value():
    """_safe_exp returns exp(x) for normal values."""
    assert _safe_exp(0.0) == 1.0
    assert abs(_safe_exp(1.0) - math.e) < 1e-9
    assert _safe_exp(-1.0) == pytest.approx(1 / math.e, rel=1e-9)


def test_safe_exp_overflow_returns_inf():
    """_safe_exp returns inf on overflow instead of raising OverflowError."""
    result = _safe_exp(1000.0)
    assert result == float("inf")


# --- Tests for NoOpMetricsLogger ---


def test_noop_metrics_logger_accepts_metrics():
    """NoOpMetricsLogger.log_metrics does not raise."""
    logger = NoOpMetricsLogger()
    logger.log_metrics({"step": 1, "train_loss_raw": 2.5, "train_loss_ema": 2.4})
    logger.log_file(Path("/nonexistent"), name="test")
    logger.finish()


def test_resolve_wandb_run_spec_disabled():
    """When enabled=False, returns disabled spec with placeholder project."""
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
    )
    spec = resolve_wandb_run_spec(
        enabled=False,
        project_root=Path("/proj"),
        run_output_dir=Path("/out/run1"),
        run_id="pythia-70m__wikitext__ctx512__mlp-wdown__ff__seed0",
        config=config,
        wandb_project=None,
        wandb_entity=None,
        wandb_group=None,
        wandb_name=None,
        wandb_tags=None,
        wandb_mode=None,
    )
    assert spec.enabled is False
    assert spec.project == "(disabled)"


def test_resolve_wandb_run_spec_ff_group_uses_policy_slug():
    """FF runs get group with policy slug (mlp-wdown), not full policy id."""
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
        random_seed=0,
    )
    spec = resolve_wandb_run_spec(
        enabled=True,
        project_root=Path("/proj"),
        run_output_dir=Path("/out/run1"),
        run_id="pythia-70m__wikitext_2_raw_v1__ctx512__mlp-wdown__ff__seed0",
        config=config,
        wandb_project="my-project",
        wandb_entity=None,
        wandb_group=None,
        wandb_name=None,
        wandb_tags=None,
        wandb_mode=None,
    )
    assert spec.enabled is True
    assert spec.project == "my-project"
    assert "mlp-wdown" in (spec.group or "")
    assert "mlp_w_down_only" not in (spec.group or "")


def test_resolve_wandb_run_spec_lora_group_includes_rank_alpha():
    """LoRA runs get group with lora_rN_aM."""
    config = RunConfig(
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
        random_seed=1,
    )
    spec = resolve_wandb_run_spec(
        enabled=True,
        project_root=Path("/proj"),
        run_output_dir=Path("/out/run1"),
        run_id="pythia-70m__gsm8k__ctx512__mlp-wdown__lora_r16_a32__seed1",
        config=config,
        wandb_project="sweep-001",
        wandb_entity=None,
        wandb_group=None,
        wandb_name=None,
        wandb_tags=None,
        wandb_mode=None,
    )
    assert spec.enabled is True
    assert "lora_r16_a32" in (spec.group or "")


def test_resolve_wandb_run_spec_rank_penalty_warmup_group_and_tags():
    """Rank penalty warmup adds ramp slug to group and schedule tags."""
    config = RunConfig(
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
        random_seed=0,
        rank_penalty_type="entropy",
        rank_penalty_weight=0.01,
        rank_penalty_warmup_steps=50,
        rank_penalty_schedule_type="cosine",
    )
    spec = resolve_wandb_run_spec(
        enabled=True,
        project_root=Path("/proj"),
        run_output_dir=Path("/out/run1"),
        run_id="dummy",
        config=config,
        wandb_project="p",
        wandb_entity=None,
        wandb_group=None,
        wandb_name=None,
        wandb_tags=None,
        wandb_mode=None,
    )
    assert spec.group is not None
    assert "__rampcosW50__pen-ent_w0p01" in spec.group
    assert "rank-penalty-ramp-cosine" in spec.tags
    assert "rank-penalty-warmup-50" in spec.tags


# --- Tests for resolve_wandb_run_spec layout resolution ---


def test_resolve_wandb_run_spec_new_layout_uses_metrics_train_jsonl(tmp_path: Path):
    """New layout (metrics/ dir) uses metrics/train.jsonl for metrics_path."""
    run_dir = tmp_path / "run1"
    (run_dir / "metrics").mkdir(parents=True)
    (run_dir / "external" / "wandb").mkdir(parents=True)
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
    )
    spec = resolve_wandb_run_spec(
        enabled=True,
        project_root=tmp_path,
        run_output_dir=run_dir,
        run_id="pythia-70m__wikitext__ctx512__mlp-wdown__ff__seed0",
        config=config,
        wandb_project="test-proj",
        wandb_entity=None,
        wandb_group=None,
        wandb_name=None,
        wandb_tags=None,
        wandb_mode=None,
    )
    assert spec.metrics_path == run_dir / "metrics" / "train.jsonl"
    assert spec.dir == run_dir / "external" / "wandb"


def test_resolve_wandb_run_spec_legacy_layout_uses_metrics_jsonl(tmp_path: Path):
    """Legacy layout (no metrics/ dir, has wandb/) uses metrics.jsonl for metrics_path."""
    run_dir = tmp_path / "run2"
    (run_dir / "wandb").mkdir(parents=True)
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
    )
    spec = resolve_wandb_run_spec(
        enabled=True,
        project_root=tmp_path,
        run_output_dir=run_dir,
        run_id="pythia-70m__wikitext__ctx512__mlp-wdown__ff__seed0",
        config=config,
        wandb_project="test-proj",
        wandb_entity=None,
        wandb_group=None,
        wandb_name=None,
        wandb_tags=None,
        wandb_mode=None,
    )
    assert spec.metrics_path == run_dir / "metrics.jsonl"
    assert spec.dir == run_dir / "wandb"
