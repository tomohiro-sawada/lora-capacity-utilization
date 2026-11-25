"""Tests for full-finetuning delta-weight rank logger."""

from __future__ import annotations

import math

import torch
import torch.nn as nn

from training.ff_rank_metrics import FfDeltaWeightRankLogger


def test_ff_delta_weight_rank_logger_metrics_finite():
    class Tiny(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.lin = nn.Linear(4, 3, bias=False)

    m = Tiny()
    m.lin.weight.requires_grad = True
    logger = FfDeltaWeightRankLogger(m, rank_penalty_eps=1e-8)
    with torch.no_grad():
        m.lin.weight.add_(0.05 * torch.randn_like(m.lin.weight))
    out = logger.compute_metrics()
    assert "erank_mean" in out
    assert "nrank_mean" in out
    assert "srank_mean" in out
    assert all(math.isfinite(v) for v in out.values())
