"""Full finetuning: rank metrics on weight deltas ΔW = W_t − W_0 for trainable 2D weights."""

from __future__ import annotations

import torch

from training.rank_metric_summary import append_rank_metric_summaries
from training.rank_penalties import erank_metric, nrank_metric, srank_metric


def _metric_key_from_param_name(param_name: str) -> str:
    """Match LoRA logging: dots to underscores, truncate for stable column names."""
    return param_name.replace(".", "_")[:40]


class FfDeltaWeightRankLogger:
    """Snapshot initial trainable matrix weights and log erank/nrank/srank of ΔW.

    Only **2-D** parameters with ``requires_grad=True`` are tracked (typical
    ``Linear.weight`` tensors). LayerNorm vectors and biases are skipped.

    SVD runs in float32 for numerical stability. Use ``svd_device`` to force CPU
    if GPU SVD would contend with training.
    """

    def __init__(
        self,
        model: torch.nn.Module,
        *,
        svd_device: torch.device | str | None = None,
        rank_penalty_eps: float = 1e-8,
    ) -> None:
        """Capture W_0 for each tracked parameter.

        Args:
            model: Model after policy applied (trainable weights marked).
            svd_device: If set, move ΔW to this device before ``svdvals``.
                If ``None``, use each parameter's device.
            rank_penalty_eps: Clamp for singular values (aligned with LoRA metrics).
        """
        self._eps = float(rank_penalty_eps)
        self._svd_device: torch.device | str | None = svd_device
        self._rows: list[tuple[str, torch.nn.Parameter, torch.Tensor]] = []
        for name, p in model.named_parameters():
            if not p.requires_grad or p.ndim != 2:
                continue
            self._rows.append((name, p, p.detach().clone()))

    def compute_metrics(self) -> dict[str, float]:
        """Compute per-module and summary rank metrics for current ΔW (no grad)."""
        metrics: dict[str, float] = {}
        for param_name, param, w0 in self._rows:
            delta = param.detach() - w0
            delta_f = delta.float()
            target_dev: torch.device
            if self._svd_device is not None:
                dev = torch.device(self._svd_device)
                target_dev = dev
                delta_f = delta_f.to(dev)
            else:
                target_dev = delta_f.device
            if not torch.isfinite(delta_f).all():
                r = min(delta_f.shape[0], delta_f.shape[1])
                svals = torch.full(
                    (r,), self._eps, device=target_dev, dtype=delta_f.dtype
                )
            else:
                svals = torch.linalg.svdvals(delta_f)
                svals = svals.clamp(min=self._eps)
            key = _metric_key_from_param_name(param_name)
            metrics[f"erank_{key}"] = erank_metric(svals, eps=self._eps)
            metrics[f"nrank_{key}"] = nrank_metric(svals)
            metrics[f"srank_{key}"] = srank_metric(svals)
        return append_rank_metric_summaries(metrics)
