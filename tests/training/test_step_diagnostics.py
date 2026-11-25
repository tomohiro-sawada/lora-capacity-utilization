"""Unit tests for training step diagnostics (pure helpers)."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.optim as optim

from model.lora_factory import apply_lora_to_w_down
from training.adapter_diagnostics import compute_lora_norm_metrics
from training.step_diagnostics import (
    TokenAudit,
    UpdateRatioTracker,
    compute_grad_diagnostics,
    count_parameters,
    with_metric_suffix,
)


def test_count_parameters() -> None:
    m = nn.Sequential(nn.Linear(4, 2, bias=False), nn.Linear(2, 1, bias=True))
    for p in m.parameters():
        p.requires_grad = False
    m[0].weight.requires_grad = True
    total, trainable = count_parameters(m)
    assert total == 4 * 2 + 2 + 1
    assert trainable == 4 * 2


def test_compute_grad_diagnostics_nonfinite() -> None:
    m = nn.Linear(3, 1, bias=False)
    x = torch.randn(2, 3)
    y = m(x).sum()
    y.backward()
    assert m.weight.grad is not None
    m.weight.grad.fill_(float("nan"))
    out = compute_grad_diagnostics(m)
    assert out["grad/nonfinite_tensors"] >= 1.0


def test_compute_grad_diagnostics_norm_positive_after_step() -> None:
    m = nn.Linear(2, 1, bias=True)
    opt = optim.SGD(m.parameters(), lr=0.1)
    x = torch.tensor([[1.0, 0.0]])
    y = m(x).sum()
    y.backward()
    out = compute_grad_diagnostics(m)
    assert out["grad/global_norm_l2"] > 0.0
    assert out["grad/num_tensors_with_grad"] >= 1.0
    opt.step()
    opt.zero_grad()
    out2 = compute_grad_diagnostics(m)
    assert out2["grad/global_norm_l2"] == 0.0


def test_token_audit_to_metrics() -> None:
    audit = TokenAudit()
    batch = {
        "input_ids": torch.zeros(2, 4, dtype=torch.long),
        "attention_mask": torch.tensor([[1, 1, 1, 0], [1, 1, 0, 0]]),
    }
    audit.update(batch, tokens_supervised=10)
    m = audit.to_metrics()
    assert m["tokens/processed"] == 8.0
    assert m["tokens/nonpad"] == 5.0
    assert m["tokens/supervised"] == 10.0
    assert m["tokens/nonpad_fraction"] == 5.0 / 8.0
    assert 0.0 <= m["tokens/pad_fraction"] <= 1.0


def test_update_ratio_tracker_positive_after_optimizer_step() -> None:
    m = nn.Linear(2, 1, bias=False)
    patterns = ["weight"]
    tr = UpdateRatioTracker(m, patterns)
    assert tr.num_tracked == 1
    opt = optim.SGD(m.parameters(), lr=0.5)
    tr.snapshot_before_step()
    x = torch.randn(1, 2)
    (m(x).sum()).backward()
    opt.step()
    metrics = tr.compute_after_step()
    assert "update_ratio/global" in metrics
    assert "update/ratio_mean" in metrics
    assert metrics["update/ratio_mean"] > 0.0


def test_update_ratio_tracker_tracks_all_trainable_params_by_default() -> None:
    m = nn.Sequential(nn.Linear(2, 3, bias=False), nn.Linear(3, 1, bias=False))
    tracker = UpdateRatioTracker(m)
    assert tracker.num_tracked == 2


def test_with_metric_suffix_and_manual_clipping_reduce_grad_norm() -> None:
    m = nn.Linear(2, 1, bias=False)
    x = torch.tensor([[100.0, 0.0]])
    y = m(x).sum()
    y.backward()

    grad_before = compute_grad_diagnostics(m)
    clipped = with_metric_suffix(
        grad_before,
        suffix="preclip",
        keys=("grad/global_norm_l2", "grad/max_abs"),
    )
    assert "grad/global_norm_l2_preclip" in clipped
    assert "grad/max_abs_preclip" in clipped

    clip_threshold = 0.1
    clip_applied = 1.0 if grad_before["grad/global_norm_l2"] > clip_threshold else 0.0
    assert clip_applied == 1.0

    torch.nn.utils.clip_grad_norm_(m.parameters(), max_norm=clip_threshold)
    grad_after = compute_grad_diagnostics(m)
    assert grad_after["grad/global_norm_l2"] <= clip_threshold * 1.001
    assert grad_after["grad/global_norm_l2"] < grad_before["grad/global_norm_l2"]


def test_compute_lora_norm_metrics_returns_finite_scalars(tiny_neox_model) -> None:
    peft_model = apply_lora_to_w_down(
        tiny_neox_model,
        lora_rank=4,
        lora_alpha=8.0,
        lora_dropout=0.0,
    ).to("cpu")

    metrics = compute_lora_norm_metrics(peft_model)
    assert metrics
    fro_keys = [key for key in metrics if key.startswith("lora_norm/")]
    assert fro_keys
    for key in fro_keys:
        value = metrics[key]
        assert isinstance(value, float)
        assert torch.isfinite(torch.tensor(value))
