"""Unit tests for objective composition (build_objective_terms, get_rank_metrics_for_logging)."""

from __future__ import annotations

import math
from unittest.mock import MagicMock

import pytest
import torch

from model.lora_factory import apply_lora_to_w_down
from model.lora_factor_views import LoraFactorView
from training.objective_builder import (
    ObjectiveTerms,
    build_objective_terms,
    effective_rank_penalty_weight,
    get_rank_metrics_for_logging,
    rank_penalty_warmup_multiplier,
)
from training.run_config import RunConfig


def _minimal_lora_config(
    rank_penalty_type: str = "none",
    rank_penalty_weight: float = 0.0,
    record_rank_metrics: bool = False,
    rank_metric_every_optimizer_steps: int | None = None,
    rank_penalty_warmup_steps: int = 0,
    rank_penalty_schedule_type: str = "linear",
) -> RunConfig:
    return RunConfig(
        base_model_id="test",
        fine_tuning_dataset_id="local_jsonl:test",
        dataset_split_name_train="train",
        dataset_split_name_validation="validation",
        context_length_tokens=4,
        trainable_parameter_policy="mlp_w_down_only",
        adaptation_method="lora",
        lora_rank=4,
        lora_alpha=8.0,
        lora_dropout=0.0,
        rank_penalty_type=rank_penalty_type,
        rank_penalty_weight=rank_penalty_weight,
        rank_penalty_targets="all_lora_modules",
        record_rank_metrics=record_rank_metrics,
        rank_metric_every_optimizer_steps=rank_metric_every_optimizer_steps,
        rank_penalty_eps=1e-8,
        rank_penalty_reduction="sum",
        rank_penalty_warmup_steps=rank_penalty_warmup_steps,
        rank_penalty_schedule_type=rank_penalty_schedule_type,
    )


def test_build_objective_terms_no_penalty_returns_lm_loss_only():
    """When rank_penalty_type is 'none', total_loss equals lm_loss."""
    config = _minimal_lora_config(rank_penalty_type="none")
    config.validate()
    model = MagicMock()
    lm_loss = torch.tensor(2.5)
    terms = build_objective_terms(config, model, lm_loss, step=0)
    assert isinstance(terms, ObjectiveTerms)
    assert terms.penalty_term.item() == 0.0
    torch.testing.assert_close(terms.total_loss, lm_loss, atol=0.0, rtol=0.0)
    assert terms.metrics == {}


def test_build_objective_terms_zero_weight_returns_lm_loss_only():
    """When rank_penalty_weight is 0, total_loss equals lm_loss."""
    config = _minimal_lora_config(
        rank_penalty_type="entropy",
        rank_penalty_weight=0.0,
    )
    config.validate()
    model = MagicMock()
    lm_loss = torch.tensor(1.0)
    terms = build_objective_terms(config, model, lm_loss, step=0)
    torch.testing.assert_close(terms.total_loss, lm_loss, atol=0.0, rtol=0.0)
    assert terms.metrics == {}


@pytest.mark.parametrize("weight", [0.1, 0.01, 0.001, 10.0])
@pytest.mark.parametrize("reduction", ["sum", "mean"])
def test_renyi2_objective_dense_weighting_and_backward(monkeypatch, weight, reduction):
    """Apply lambda once, outside module reduction, without rank normalization."""
    config = _minimal_lora_config("entropy", weight)
    config.rank_penalty_reduction = reduction
    config.validate()
    views = [
        LoraFactorView(
            base_weight_name=f"layers.{i}.mlp.down_proj.weight",
            lora_a=torch.eye(len(spectrum)).requires_grad_(),
            lora_b=torch.diag(torch.tensor(spectrum)).requires_grad_(),
            scaling=1.7,
            target_kind="down_proj",
        )
        for i, spectrum in enumerate(([3.0, 1.0], [2.0, 1.0, 0.5]))
    ]
    monkeypatch.setattr(
        "training.objective_builder.iter_lora_factor_views", lambda _model: iter(views)
    )

    def fail_svd(*args, **kwargs):
        raise AssertionError("SVD must not run in objective construction or backward")

    monkeypatch.setattr(
        "training.rank_penalties.singular_values_from_factors", fail_svd
    )
    monkeypatch.setattr(torch.linalg, "svd", fail_svd)
    monkeypatch.setattr(torch.linalg, "svdvals", fail_svd)
    monkeypatch.setattr(torch, "svd", fail_svd)
    lm_loss = torch.tensor(2.5, requires_grad=True)
    terms = build_objective_terms(config, MagicMock(), lm_loss, step=0)

    reference_terms = []
    for view in views:
        update = view.scaling * (view.lora_b.double() @ view.lora_a.double())
        energy = update.square().sum().clamp(min=config.rank_penalty_eps)
        collision = (
            (update.mT @ update).square().sum().clamp(min=config.rank_penalty_eps)
        )
        ratio = collision / energy.square()
        reference_terms.append(ratio.log())
    stacked = torch.stack(reference_terms)
    expected_penalty = stacked.mean() if reduction == "mean" else stacked.sum()
    expected_total = lm_loss.double() + weight * expected_penalty
    torch.testing.assert_close(
        terms.penalty_term.double(), expected_penalty, rtol=2e-6, atol=2e-6
    )
    torch.testing.assert_close(
        terms.total_loss.double(), expected_total, rtol=2e-6, atol=2e-6
    )
    assert terms.metrics == pytest.approx(
        {
            "rank_penalty": (weight * expected_penalty).item(),
            "rank_penalty_weight_time": weight,
            "rank_penalty_weight_effective": weight,
        },
        rel=2e-6,
    )
    inputs = (lm_loss, *(factor for v in views for factor in (v.lora_a, v.lora_b)))
    actual_grads = torch.autograd.grad(terms.total_loss, inputs)
    expected_grads = torch.autograd.grad(expected_total, inputs)
    for actual_grad, expected_grad in zip(actual_grads, expected_grads, strict=True):
        torch.testing.assert_close(actual_grad, expected_grad, atol=2e-6, rtol=2e-5)


@pytest.mark.parametrize(
    ("step", "expected_weight"),
    [(0, 0.0), (3, 0.0), (4, 0.0), (9, 0.25), (14, 0.5), (200, 0.5)],
)
def test_objective_applies_scheduled_weight_to_dense_penalty(
    monkeypatch, step, expected_weight
):
    """The composed loss uses the scheduled coefficient, not the terminal one.

    The expected weights are a linear ramp to 0.5 that starts at step 4 and
    lasts 10 steps, written out by hand.
    """
    config = _minimal_lora_config("entropy", 0.5, rank_penalty_warmup_steps=10)
    config.rank_penalty_start_step = 4
    config.validate()
    view = LoraFactorView(
        base_weight_name="layers.0.mlp.down_proj.weight",
        lora_a=torch.eye(3).requires_grad_(),
        lora_b=torch.diag(torch.tensor([2.0, 1.0, 0.5])).requires_grad_(),
        scaling=1.7,
        target_kind="down_proj",
    )
    monkeypatch.setattr(
        "training.objective_builder.iter_lora_factor_views",
        lambda _model: iter([view]),
    )
    lm_loss = torch.tensor(2.5, requires_grad=True)
    terms = build_objective_terms(config, MagicMock(), lm_loss, step=step)

    # Singular values are proportional to (2, 1, 0.5): energies (4, 1, 0.25).
    expected_penalty = math.log((16.0 + 1.0 + 0.0625) / (4.0 + 1.0 + 0.25) ** 2)
    assert terms.penalty_term.item() == pytest.approx(
        expected_penalty, rel=2e-6, abs=1e-6
    )
    assert terms.metrics["rank_penalty_weight_effective"] == pytest.approx(
        expected_weight
    )
    if expected_weight == 0.0:
        # Before and at the start of the ramp the objective is the LM loss.
        torch.testing.assert_close(terms.total_loss, lm_loss, atol=0.0, rtol=0.0)
    else:
        assert terms.total_loss.item() == pytest.approx(
            2.5 + expected_weight * expected_penalty, rel=2e-6
        )


def test_effective_rank_penalty_weight_inactive_is_zero():
    """No penalty or zero weight yields effective weight 0."""
    cfg = _minimal_lora_config(rank_penalty_type="none")
    cfg.validate()
    assert effective_rank_penalty_weight(cfg, 0) == 0.0
    cfg2 = _minimal_lora_config(
        rank_penalty_type="entropy",
        rank_penalty_weight=0.0,
    )
    cfg2.validate()
    assert effective_rank_penalty_weight(cfg2, 5) == 0.0


def test_rank_penalty_warmup_linear_matches_step_over_w():
    """Linear schedule: multiplier = min(1, step/W); warmup 0 => 1.0."""
    cfg = _minimal_lora_config(
        rank_penalty_type="entropy",
        rank_penalty_weight=0.1,
        rank_penalty_warmup_steps=10,
        rank_penalty_schedule_type="linear",
    )
    cfg.validate()
    assert rank_penalty_warmup_multiplier(cfg, 0) == pytest.approx(0.0)
    assert rank_penalty_warmup_multiplier(cfg, 5) == pytest.approx(0.5)
    assert rank_penalty_warmup_multiplier(cfg, 10) == pytest.approx(1.0)
    assert rank_penalty_warmup_multiplier(cfg, 99) == pytest.approx(1.0)
    assert effective_rank_penalty_weight(cfg, 0) == pytest.approx(0.0)
    assert effective_rank_penalty_weight(cfg, 10) == pytest.approx(0.1)

    cfg_nowarmup = _minimal_lora_config(
        rank_penalty_type="entropy",
        rank_penalty_weight=0.1,
        rank_penalty_warmup_steps=0,
        rank_penalty_schedule_type="cosine",
    )
    cfg_nowarmup.validate()
    assert rank_penalty_warmup_multiplier(cfg_nowarmup, 0) == pytest.approx(1.0)
    assert effective_rank_penalty_weight(cfg_nowarmup, 0) == pytest.approx(0.1)


def test_rank_penalty_warmup_cosine_half_cosine_ramp():
    """Cosine schedule: 0.5*(1-cos(pi*min(step,W)/W)); full weight at step W."""
    w = 8
    cfg = _minimal_lora_config(
        rank_penalty_type="entropy",
        rank_penalty_weight=0.2,
        rank_penalty_warmup_steps=w,
        rank_penalty_schedule_type="cosine",
    )
    cfg.validate()
    assert rank_penalty_warmup_multiplier(cfg, 0) == pytest.approx(0.0)
    for step in range(w + 1):
        s = min(step, w)
        expected = 0.5 * (1.0 - math.cos(math.pi * s / w))
        assert rank_penalty_warmup_multiplier(cfg, step) == pytest.approx(expected)
    assert effective_rank_penalty_weight(cfg, w) == pytest.approx(0.2)
    assert effective_rank_penalty_weight(cfg, w + 100) == pytest.approx(0.2)


def test_effective_rank_penalty_weight_late_start_ramp():
    """Late-start: weight stays at 0 until start_step, then ramps to w1 over warmup_steps."""
    cfg = _minimal_lora_config(
        rank_penalty_type="entropy",
        rank_penalty_weight=0.2,
        rank_penalty_warmup_steps=10,
        rank_penalty_schedule_type="linear",
    )
    cfg.rank_penalty_start_step = 7
    cfg.rank_penalty_initial_weight = None
    cfg.validate()

    assert effective_rank_penalty_weight(cfg, 0) == pytest.approx(0.0)
    assert effective_rank_penalty_weight(cfg, 6) == pytest.approx(0.0)
    assert effective_rank_penalty_weight(cfg, 7) == pytest.approx(0.0)
    # 5 steps into ramp (ramp_step=5): 0.5 of the way from 0 -> 0.2
    assert effective_rank_penalty_weight(cfg, 12) == pytest.approx(0.1)
    assert effective_rank_penalty_weight(cfg, 17) == pytest.approx(0.2)


def test_effective_rank_penalty_weight_endgame_boost_ramp():
    """Endgame boost: hold at w0, then ramp w0->w1 after start_step."""
    cfg = _minimal_lora_config(
        rank_penalty_type="entropy",
        rank_penalty_weight=0.2,
        rank_penalty_warmup_steps=10,
        rank_penalty_schedule_type="linear",
    )
    cfg.rank_penalty_start_step = 7
    cfg.rank_penalty_initial_weight = 0.05
    cfg.validate()

    assert effective_rank_penalty_weight(cfg, 0) == pytest.approx(0.05)
    assert effective_rank_penalty_weight(cfg, 6) == pytest.approx(0.05)
    assert effective_rank_penalty_weight(cfg, 7) == pytest.approx(0.05)
    # 5 steps into ramp: w = w0 + (w1-w0)*0.5
    assert effective_rank_penalty_weight(cfg, 12) == pytest.approx(0.125)
    assert effective_rank_penalty_weight(cfg, 17) == pytest.approx(0.2)


def test_get_rank_metrics_for_logging_inactive_when_record_disabled():
    """When record_rank_metrics is False, returns empty dict."""
    config = _minimal_lora_config(
        rank_penalty_type="entropy",
        rank_penalty_weight=0.1,
        record_rank_metrics=False,
    )
    config.validate()
    model = MagicMock()
    assert get_rank_metrics_for_logging(config, model, step=1) == {}


def _fake_lora_view() -> LoraFactorView:
    r, d_in, d_out = 2, 3, 4
    return LoraFactorView(
        base_weight_name="model.gpt_neox.layers.0.mlp.dense_4h_to_h.weight",
        lora_a=torch.randn(r, d_in),
        lora_b=torch.randn(d_out, r),
        scaling=1.0,
        target_kind="dense_4h_to_h",
    )


def test_get_rank_metrics_for_logging_baseline_lora_no_penalty_still_logs(
    monkeypatch: pytest.MonkeyPatch,
):
    """With record_rank_metrics=True, baseline LoRA (type none, weight 0) still logs ranks."""
    config = _minimal_lora_config(
        rank_penalty_type="none",
        rank_penalty_weight=0.0,
        record_rank_metrics=True,
        rank_metric_every_optimizer_steps=1,
    )
    config.validate()
    view = _fake_lora_view()
    monkeypatch.setattr(
        "training.objective_builder.iter_lora_factor_views",
        lambda _m: iter([view]),
    )
    out = get_rank_metrics_for_logging(config, MagicMock(), step=1)
    assert any(k.startswith("erank_") for k in out)
    assert "erank_mean" in out
    assert "nrank_mean" in out
    assert "srank_mean" in out


def test_get_rank_metrics_for_logging_llama_down_proj_lora_non_empty(
    tiny_llama_model,
):
    """Rank logging sees ``down_proj`` LoRA factors the same way as NeoX ``dense_4h_to_h``."""
    config = _minimal_lora_config(
        rank_penalty_type="none",
        rank_penalty_weight=0.0,
        record_rank_metrics=True,
        rank_metric_every_optimizer_steps=1,
    )
    config.validate()
    model = apply_lora_to_w_down(
        tiny_llama_model,
        lora_rank=4,
        lora_alpha=8.0,
        lora_dropout=0.0,
    )
    out = get_rank_metrics_for_logging(config, model, step=1)
    assert any(k.startswith("erank_") for k in out)
    assert "erank_mean" in out


def test_get_rank_metrics_for_logging_ff_returns_empty():
    """FF runs use FfDeltaWeightRankLogger; this helper returns empty for adaptation_method ff."""
    config = RunConfig(
        base_model_id="test",
        fine_tuning_dataset_id="local_jsonl:test",
        dataset_split_name_train="train",
        dataset_split_name_validation="validation",
        context_length_tokens=4,
        trainable_parameter_policy="mlp_w_down_only",
        adaptation_method="ff",
        lora_rank=None,
        lora_alpha=None,
        lora_dropout=None,
        record_rank_metrics=True,
        rank_metric_every_optimizer_steps=1,
    )
    config.validate()
    assert get_rank_metrics_for_logging(config, MagicMock(), step=1) == {}
