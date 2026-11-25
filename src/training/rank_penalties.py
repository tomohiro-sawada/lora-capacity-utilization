"""Pure rank-penalty math for LoRA.

Architecture
------------
- **Training penalty**: `entropy_penalty_from_factors` uses small Gram
  matrices and trace identities to compute the SVD-free objective.
- **SVD-based helpers**: `shannon_entropy_from_singular_values` operates on
  singular values. It is for metrics, reference, and tests only; NOT used in the
  training objective.
- **Diagnostics**: `singular_values_from_factors` plus `erank_metric`, `nrank_metric`,
  `srank_metric` provide per-module rank metrics for logging when
  `record_rank_metrics=True`.

Sign convention
---------------
All penalty functions return a scalar we *minimize*. Minimizing the penalty
(maximizing Rényi-2 entropy) increases effective rank.
"""

from __future__ import annotations

import math
from typing import Iterator

import torch

from model.lora_factor_views import LoraFactorView
from training.adapter_diagnostics import adapter_metric_key


def _reduced_factor_grams(
    lora_a: torch.Tensor,
    lora_b: torch.Tensor,
    scaling: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return reduced r x r Gram factors for W = scaling * (B @ A).

    If A has shape (r, d_in) and B has shape (d_out, r), then:
    - A A^T and B^T B are both r x r
    - ||W||_F^2 = scaling^2 * Tr((B^T B) (A A^T))
    - Tr((W^T W)^2) = scaling^4 * Tr(((B^T B) (A A^T))^2)

    These identities let the training objective stay SVD-free and avoid
    materializing the dense d_out x d_in update matrix.
    """
    a = lora_a.float()
    b = lora_b.float()
    scale_sq = torch.tensor(
        float(scaling) * float(scaling),
        device=a.device,
        dtype=a.dtype,
    )
    a_a_t = a @ a.mT
    b_t_b = b.mT @ b
    return scale_sq * a_a_t, b_t_b


def _frobenius_sq_from_factor_grams(
    scaled_a_a_t: torch.Tensor,
    b_t_b: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    """Return ||W||_F^2 from reduced Gram factors, clamped for logs/divisions."""
    frob_sq = torch.trace(b_t_b @ scaled_a_a_t)
    return frob_sq.clamp(min=eps)


def entropy_penalty_from_factors(
    lora_a: torch.Tensor,
    lora_b: torch.Tensor,
    scaling: float,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Return -H_2(q) for the energy distribution q_i = sigma_i^2 / ||W||_F^2.

    With W = scaling * (B @ A), the Renyi-2 entropy is:
        H_2(q) = -log( Tr((W^T W)^2) / ||W||_F^4 )

    We minimize -H_2(q) so the optimizer maximizes entropy. The computation uses
    only r x r products and traces, keeping the training loss SVD-free.
    """
    scaled_a_a_t, b_t_b = _reduced_factor_grams(lora_a, lora_b, scaling)
    gram_product = b_t_b @ scaled_a_a_t
    frob_sq = _frobenius_sq_from_factor_grams(scaled_a_a_t, b_t_b, eps)
    collision = torch.trace(gram_product @ gram_product).clamp(min=eps)
    return collision.log() - 2.0 * frob_sq.log()


def singular_values_from_factors(
    lora_a: torch.Tensor,
    lora_b: torch.Tensor,
    scaling: float,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Singular values of (scaling * B @ A) without forming the dense matrix.

    Uses QR on scaled B then SVD of the small (r x r) matrix R @ A.
    If inputs contain non-finite values (e.g. NaNs from training instability),
    returns a single value clamped to eps so callers do not crash.
    """
    a = lora_a.float()
    b = lora_b.float()
    if not (torch.isfinite(a).all() and torch.isfinite(b).all()):
        r = a.shape[0]
        return torch.full((r,), eps, device=a.device, dtype=a.dtype)
    b_scaled = scaling * b
    _, r_mat = torch.linalg.qr(b_scaled, mode="reduced")
    reduced = r_mat @ a
    svals = torch.linalg.svdvals(reduced)
    return svals.clamp(min=eps)


def _normalized_singular_values(svals: torch.Tensor, eps: float) -> torch.Tensor:
    """p_i = s_i / sum(s); clamp for stability."""
    s_sum = svals.sum()
    if s_sum <= 0:
        return svals * 0.0
    p = svals / (s_sum + eps)
    return p


def shannon_entropy_from_singular_values(
    svals: torch.Tensor, eps: float = 1e-8
) -> torch.Tensor:
    """Shannon entropy H(p) of p_i = s_i / sum(s). Returns -H so minimizing it maximizes rank.

    SVD-based; for metrics/reference only. NOT used in training. Use
    entropy_penalty_from_factors for the training objective (Approach 1).
    """
    if svals.numel() == 0:
        return torch.tensor(0.0, device=svals.device, dtype=svals.dtype)
    p = _normalized_singular_values(svals, eps)
    p = p[p > 0]
    if p.numel() == 0:
        return torch.tensor(0.0, device=svals.device, dtype=svals.dtype)
    h = -(p * (p + eps).log()).sum()
    return -h


def erank_metric(svals: torch.Tensor, eps: float = 1e-12) -> float:
    """Roy-Vetterli effective rank exp(H(p)) for logging. Detached scalar."""
    if svals.numel() == 0:
        return 0.0
    p = _normalized_singular_values(svals.detach(), eps)
    p = p[p > 0]
    if p.numel() == 0:
        return 0.0
    h = -(p * (p + eps).log()).sum().item()
    return float(math.exp(h))


def nrank_metric(svals: torch.Tensor) -> float:
    """Nuclear-norm rank ||s||_1 / ||s||_inf for logging. Detached scalar."""
    if svals.numel() == 0:
        return 0.0
    s = svals.detach()
    s_max = s.max().item()
    if s_max <= 0:
        return 0.0
    return float((s.sum() / s_max).item())


def srank_metric(svals: torch.Tensor) -> float:
    """Stable rank ||s||_F^2 / ||s||_inf^2 for logging. Detached scalar."""
    if svals.numel() == 0:
        return 0.0
    s = svals.detach()
    s_max = s.max().item()
    if s_max <= 0:
        return 0.0
    return float((s.square().sum() / (s_max * s_max)).item())


def penalty_term_for_views(
    views: Iterator[LoraFactorView],
    penalty_type: str,
    reduction: str,
    eps: float,
    *,
    skip_metrics: bool = False,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute a single scalar penalty term and optional metrics from factor views.

    Args:
        views: Iterator of LoraFactorView (e.g. from iter_lora_factor_views).
        penalty_type: "entropy" for the logarithmic Rényi-2 objective, or
            "none" for a zero penalty when only the rank metrics are wanted.
        reduction: "sum" (sum over modules) or "mean".
        eps: Epsilon for stability.
        skip_metrics: If True, do not compute per-module erank/nrank/srank (for micro-step backward only).

    Returns:
        (penalty_tensor, metrics_dict). penalty_tensor is a scalar to add to loss; metrics_dict has
        per-module and optionally aggregated metric scalars for logging when skip_metrics is False.

    Raises:
        ValueError: if ``penalty_type`` is unsupported.
    """
    if penalty_type not in ("none", "entropy"):
        raise ValueError(
            "penalty_type must be 'none' or 'entropy'. "
            f"The public release does not implement {penalty_type!r}."
        )
    penalties: list[torch.Tensor] = []
    metrics: dict[str, float] = {}

    for v in views:
        key = adapter_metric_key(v.base_weight_name)

        if penalty_type == "entropy":
            term = entropy_penalty_from_factors(v.lora_a, v.lora_b, v.scaling, eps)
        else:
            term = torch.tensor(0.0, device=v.lora_a.device, dtype=v.lora_a.dtype)
        penalties.append(term)

        if not skip_metrics:
            svals = singular_values_from_factors(v.lora_a, v.lora_b, v.scaling, eps=eps)
            metrics[f"erank_{key}"] = erank_metric(svals, eps)
            metrics[f"nrank_{key}"] = nrank_metric(svals)
            metrics[f"srank_{key}"] = srank_metric(svals)

    if not penalties:
        return torch.tensor(0.0, device=torch.device("cpu")), metrics

    stack = torch.stack(penalties)
    if reduction == "mean":
        penalty = stack.mean()
    else:
        penalty = stack.sum()

    return penalty, metrics
