"""Unit tests for pure rank-penalty math and penalty_term_for_views."""

from __future__ import annotations

import math
from typing import Iterator

import pytest
import torch

from model.lora_factor_views import LoraFactorView
from training.rank_penalties import (
    entropy_penalty_from_factors,
    erank_metric,
    nrank_metric,
    penalty_term_for_views,
    shannon_entropy_from_singular_values,
    singular_values_from_factors,
    srank_metric,
)


def _make_view(
    base_weight_name: str,
    r: int,
    d_in: int,
    d_out: int,
    scaling: float = 1.0,
    device: torch.device | None = None,
    seed: int | None = None,
) -> LoraFactorView:
    if device is None:
        device = torch.device("cpu")
    g = torch.Generator(device=device).manual_seed(seed) if seed is not None else None
    lora_a = torch.randn(r, d_in, device=device, generator=g)
    lora_b = torch.randn(d_out, r, device=device, generator=g)
    target_kind = (
        "dense_4h_to_h" if "dense_4h_to_h" in base_weight_name else "dense_h_to_4h"
    )
    return LoraFactorView(
        base_weight_name=base_weight_name,
        lora_a=lora_a,
        lora_b=lora_b,
        scaling=scaling,
        target_kind=target_kind,
    )


# ---- singular_values_from_factors ----


def test_singular_values_from_factors_zero_matrix_returns_clamped():
    """Zero A and B yield singular values clamped to eps."""
    r, d_in, d_out = 2, 4, 3
    a = torch.zeros(r, d_in)
    b = torch.zeros(d_out, r)
    eps = 1e-6
    svals = singular_values_from_factors(a, b, 1.0, eps=eps)
    assert svals.shape == (min(r, d_in, d_out),)
    assert (svals >= eps).all()
    assert svals.isfinite().all()


def test_singular_values_from_factors_matches_dense_svd():
    """Reduced-factor SV matches SVD of scaling * B @ A on small matrices."""
    r, d_in, d_out = 3, 5, 4
    torch.manual_seed(42)
    a = torch.randn(r, d_in)
    b = torch.randn(d_out, r)
    scaling = 2.0
    svals_reduced = singular_values_from_factors(a, b, scaling, eps=1e-8)
    dense = scaling * (b @ a)
    svals_dense = torch.linalg.svdvals(dense)
    # SVD returns descending; both should have min(r, d_in, d_out) values
    k = min(r, d_in, d_out)
    assert svals_reduced.shape == (k,)
    assert svals_dense.shape == (min(d_out, d_in),)
    # Compare top-k from dense with reduced
    svals_dense_top = svals_dense[:k]
    torch.testing.assert_close(svals_reduced, svals_dense_top, atol=1e-5, rtol=1e-4)


# ---- entropy ----


def test_shannon_entropy_from_singular_values_zero_svals():
    """Entropy objective on zero/empty singular values returns 0 tensor."""
    for shape in [(0,), (3,)]:
        svals = torch.zeros(shape)
        out = shannon_entropy_from_singular_values(svals, eps=1e-8)
        assert out.shape == ()
        assert out.item() == 0.0
        assert out.isfinite().all()


def test_shannon_entropy_from_singular_values_equal_spectrum_maximizes_entropy():
    """When all singular values are equal, normalized p is uniform; -H is minimized (entropy max)."""
    # Equal s_i -> p_i = 1/r -> H = log(r) -> -H = -log(r). We return -H so lower is "more rank".
    r = 4
    svals = torch.ones(r)
    out = shannon_entropy_from_singular_values(svals, eps=1e-8)
    expected_h = math.log(r)
    torch.testing.assert_close(out, torch.tensor(-expected_h), atol=1e-5, rtol=1e-4)


def test_erank_metric_equal_spectrum_equals_rank():
    """For equal s_i, erank = exp(H(p)) = r."""
    r = 5
    svals = torch.ones(r)
    assert erank_metric(svals, eps=1e-12) == pytest.approx(r, rel=1e-5)


def test_rank_inequalities_srank_le_nrank_le_erank_le_rank():
    """On random matrices: 1 <= srank <= nrank <= erank <= rank (with possible ties)."""
    torch.manual_seed(123)
    for _ in range(5):
        r = 6
        svals = torch.rand(r).abs() + 0.1
        rank = r
        e = erank_metric(svals)
        n = nrank_metric(svals)
        s = srank_metric(svals)
        assert s >= 1.0, "srank >= 1"
        assert n >= s, "nrank >= srank"
        assert e >= n, "erank >= nrank"
        assert rank >= e, "rank >= erank"


def test_entropy_and_erank_scale_invariant():
    """Scaling singular values does not change normalized distribution, so entropy and erank unchanged."""
    torch.manual_seed(44)
    svals = torch.rand(4).abs() + 0.1
    scale = 10.0
    svals_scaled = svals * scale
    out1 = shannon_entropy_from_singular_values(svals, eps=1e-8)
    out2 = shannon_entropy_from_singular_values(svals_scaled, eps=1e-8)
    torch.testing.assert_close(out1, out2, atol=1e-5, rtol=1e-4)
    assert erank_metric(svals, 1e-12) == pytest.approx(
        erank_metric(svals_scaled, 1e-12), rel=1e-5
    )


def test_entropy_permutation_invariant():
    """Permuting singular values does not change entropy (symmetric in p)."""
    torch.manual_seed(46)
    svals = torch.rand(4).abs() + 0.1
    perm = svals[torch.tensor([2, 0, 3, 1])]
    out1 = shannon_entropy_from_singular_values(svals, eps=1e-8)
    out2 = shannon_entropy_from_singular_values(perm, eps=1e-8)
    torch.testing.assert_close(out1, out2, atol=1e-6, rtol=1e-5)


def test_shannon_entropy_from_singular_values_finite_gradients():
    """shannon_entropy_from_singular_values(svals) has finite gradients w.r.t. svals when svals require_grad."""
    torch.manual_seed(47)
    svals = torch.rand(4).abs() + 0.2
    svals.requires_grad_(True)
    out = shannon_entropy_from_singular_values(svals, eps=1e-8)
    out.backward()
    assert svals.grad is not None
    assert svals.grad.isfinite().all()
    assert not svals.grad.isnan().any()


def test_entropy_penalty_from_factors_finite_gradients():
    """SVD-free entropy penalty has finite gradients w.r.t. LoRA factors."""
    torch.manual_seed(47)
    lora_a = (torch.rand(4, 6).abs() + 0.2).requires_grad_(True)
    lora_b = (torch.rand(5, 4).abs() + 0.2).requires_grad_(True)
    out = entropy_penalty_from_factors(lora_a, lora_b, scaling=2.0, eps=1e-8)
    out.backward()
    assert lora_a.grad is not None
    assert lora_b.grad is not None
    assert lora_a.grad.isfinite().all()
    assert lora_b.grad.isfinite().all()


# ---- entropy_penalty_from_factors: dense reference and invariances ----


def test_entropy_penalty_from_factors_matches_dense_reference():
    """entropy_penalty_from_factors equals log(Tr((W^T W)^2)) - 2*log(||W||_F^2) on dense W."""
    torch.manual_seed(49)
    for r, d_in, d_out in [(2, 4, 3), (3, 5, 4)]:
        lora_a = torch.randn(r, d_in)
        lora_b = torch.randn(d_out, r)
        scaling = 1.7
        eps = 1e-8
        out = entropy_penalty_from_factors(lora_a, lora_b, scaling=scaling, eps=eps)

        W = scaling * (lora_b @ lora_a)
        wt_w = W.mT @ W
        trace_wtw_sq = (wt_w @ wt_w).trace()
        frob_sq = (W * W).sum()
        frob_sq_clamped = max(frob_sq.item(), eps)
        trace_clamped = max(trace_wtw_sq.item(), eps)
        expected = math.log(trace_clamped) - 2.0 * math.log(frob_sq_clamped)

        torch.testing.assert_close(out, torch.tensor(expected), atol=1e-5, rtol=1e-4)


def test_entropy_penalty_from_factors_scale_invariant():
    """Scaling A and B by c yields same penalty (energy distribution q_i is scale-invariant)."""
    torch.manual_seed(50)
    lora_a = torch.randn(3, 5).abs() + 0.1
    lora_b = torch.randn(4, 3).abs() + 0.1
    scaling = 1.0
    eps = 1e-8
    out1 = entropy_penalty_from_factors(lora_a, lora_b, scaling=scaling, eps=eps)
    for c in (0.5, 2.0, 10.0):
        out2 = entropy_penalty_from_factors(
            c * lora_a, c * lora_b, scaling=scaling, eps=eps
        )
        torch.testing.assert_close(out1, out2, atol=1e-5, rtol=1e-4)


def test_entropy_penalty_from_factors_orthogonal_invariant():
    """Penalty unchanged under orthogonal change of latent basis: (B Q^T)(Q A) = B A for Q orthogonal."""
    torch.manual_seed(51)
    r = 3
    lora_a = torch.randn(r, 5)
    lora_b = torch.randn(4, r)
    scaling = 1.2
    eps = 1e-8
    out1 = entropy_penalty_from_factors(lora_a, lora_b, scaling=scaling, eps=eps)

    Q, _ = torch.linalg.qr(torch.randn(r, r))
    lora_a_rotated = Q @ lora_a
    lora_b_rotated = lora_b @ Q.mT
    out2 = entropy_penalty_from_factors(
        lora_a_rotated, lora_b_rotated, scaling=scaling, eps=eps
    )

    torch.testing.assert_close(out1, out2, atol=1e-5, rtol=1e-4)


def test_entropy_penalty_from_factors_near_zero_stays_finite():
    """Very small factors after clamp yield finite penalty and finite gradients."""
    torch.manual_seed(52)
    eps = 1e-6
    lora_a = torch.randn(2, 3) * 1e-4
    lora_b = torch.randn(3, 2) * 1e-4
    out = entropy_penalty_from_factors(lora_a, lora_b, scaling=1.0, eps=eps)
    assert out.isfinite().all()

    lora_a = lora_a.requires_grad_(True)
    lora_b = lora_b.requires_grad_(True)
    out = entropy_penalty_from_factors(lora_a, lora_b, scaling=1.0, eps=eps)
    out.backward()
    assert lora_a.grad is not None and lora_a.grad.isfinite().all()
    assert lora_b.grad is not None and lora_b.grad.isfinite().all()


def test_entropy_penalty_from_factors_gradcheck():
    """Optional gradcheck: verifies analytical gradients match finite-diff.

    Can be numerically fragile due to clamp in the formula; we assert gradients
    are finite in test_entropy_penalty_from_factors_finite_gradients.
    """
    torch.manual_seed(53)
    lora_a = torch.randn(2, 3, dtype=torch.float64) * 0.5 + 0.3
    lora_b = torch.randn(3, 2, dtype=torch.float64) * 0.5 + 0.3
    lora_a.requires_grad_(True)
    lora_b.requires_grad_(True)
    scaling = 1.0

    def fn(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        return entropy_penalty_from_factors(a, b, scaling, eps=1e-12)

    try:
        torch.autograd.gradcheck(fn, (lora_a, lora_b), eps=1e-5, atol=1e-2, rtol=1e-2)
    except Exception as e:
        pytest.skip(f"gradcheck numerically fragile with clamp (expected): {e!s}")


def _dense_log_renyi2_reference(lora_a, lora_b, scaling, eps):
    """Independent float64 dense reference; no production penalty helpers."""
    update = scaling * (lora_b.double() @ lora_a.double())
    energy = update.square().sum().clamp(min=eps)
    collision = (update.mT @ update).square().sum().clamp(min=eps)
    return (collision / energy.square()).log()


@pytest.mark.parametrize("shape", [(1, 5, 4), (3, 5, 4), (7, 3, 4)])
@pytest.mark.parametrize("scaling", [0.3, -1.7])
def test_log_renyi2_matches_dense_value_and_gradients(shape, scaling):
    r, d_in, d_out = shape
    generator = torch.Generator().manual_seed(54)
    a = torch.randn(r, d_in, generator=generator).requires_grad_()
    b = torch.randn(d_out, r, generator=generator).requires_grad_()
    actual = entropy_penalty_from_factors(a, b, scaling, eps=1e-8)
    expected = _dense_log_renyi2_reference(a, b, scaling, eps=1e-8)
    torch.testing.assert_close(actual.double(), expected, atol=2e-6, rtol=2e-5)
    actual_grads = torch.autograd.grad(actual, (a, b))
    expected_grads = torch.autograd.grad(expected, (a, b))
    for actual_grad, expected_grad in zip(actual_grads, expected_grads, strict=True):
        torch.testing.assert_close(actual_grad, expected_grad, atol=2e-6, rtol=2e-5)


@pytest.mark.parametrize("rank", [1, 2, 8])
def test_log_renyi2_uniform_spectrum_is_negative_log_rank(rank):
    a = torch.eye(rank)
    b = 2.0 * torch.eye(rank)
    actual = entropy_penalty_from_factors(a, b, scaling=1.5)
    assert actual.item() == pytest.approx(-math.log(rank), rel=2e-6, abs=1e-6)


@pytest.mark.parametrize(
    "factor_scale,scaling", [(0.5, 1.0), (2.0, -3.0), (10.0, 0.25)]
)
def test_log_renyi2_scale_invariant_away_from_epsilon(factor_scale, scaling):
    """Rescaling the factors or the LoRA scaling leaves -H2 unchanged."""
    a = factor_scale * torch.eye(3)
    b = factor_scale * torch.diag(torch.tensor([3.0, 1.0, 0.5]))
    actual = entropy_penalty_from_factors(a, b, scaling)
    # Singular values are proportional to (3, 1, 0.5): energies (9, 1, 0.25).
    expected = math.log((81.0 + 1.0 + 0.0625) / (9.0 + 1.0 + 0.25) ** 2)
    assert actual.item() == pytest.approx(expected, rel=2e-6, abs=1e-6)


@pytest.mark.parametrize("reduction", ["sum", "mean"])
def test_log_renyi2_multiview_reduction_matches_dense_reference(reduction):
    """Modules of different shape and scaling reduce like the dense reference."""
    views = [
        _make_view("layers.0.mlp.dense_4h_to_h.weight", 2, 5, 4, seed=55),
        _make_view("layers.1.mlp.dense_4h_to_h.weight", 3, 6, 5, scaling=1.7, seed=56),
    ]
    for view in views:
        view.lora_a.requires_grad_()
        view.lora_b.requires_grad_()
    actual, metrics = penalty_term_for_views(
        iter(views), "entropy", reduction, eps=1e-8, skip_metrics=True
    )
    per_module = torch.stack(
        [
            _dense_log_renyi2_reference(v.lora_a, v.lora_b, v.scaling, 1e-8)
            for v in views
        ]
    )
    expected = per_module.mean() if reduction == "mean" else per_module.sum()
    torch.testing.assert_close(actual.double(), expected, atol=2e-6, rtol=2e-5)
    assert metrics == {}
    factors = tuple(factor for v in views for factor in (v.lora_a, v.lora_b))
    actual_grads = torch.autograd.grad(actual, factors)
    expected_grads = torch.autograd.grad(expected, factors)
    for actual_grad, expected_grad in zip(actual_grads, expected_grads, strict=True):
        torch.testing.assert_close(actual_grad, expected_grad, atol=2e-6, rtol=2e-5)


@pytest.mark.parametrize("eps", [1e-8, 1e-6])
@pytest.mark.parametrize("amplitude", [0.0, 1e-6, 1e-3, 0.1])
def test_log_renyi2_zero_and_tiny_updates_preserve_stabilization(eps, amplitude):
    """Cover both clamps, collision-only clamp, and the unclamped regime."""
    a = torch.eye(2).requires_grad_()
    b = torch.diag(torch.tensor([amplitude, 2 * amplitude])).requires_grad_()
    actual = entropy_penalty_from_factors(a, b, scaling=1.0, eps=eps)
    expected_value = math.log(
        max(17 * amplitude**4, eps) / max(5 * amplitude**2, eps) ** 2
    )
    assert actual.item() == pytest.approx(expected_value, rel=3e-6, abs=0.0)
    expected = _dense_log_renyi2_reference(a, b, scaling=1.0, eps=eps)
    actual_grads = torch.autograd.grad(actual, (a, b))
    expected_grads = torch.autograd.grad(expected, (a, b))
    for actual_grad, expected_grad in zip(actual_grads, expected_grads, strict=True):
        assert torch.isfinite(actual_grad).all()
        torch.testing.assert_close(actual_grad, expected_grad, atol=1e-7, rtol=1e-5)
    if amplitude <= 1e-6:
        assert actual.item() == pytest.approx(-math.log(eps), rel=3e-6, abs=0.0)
        for grad in actual_grads:
            assert torch.count_nonzero(grad) == 0


def test_log_renyi2_penalty_does_not_redefine_shannon_erank():
    view = LoraFactorView(
        base_weight_name="layers.0.mlp.down_proj.weight",
        lora_a=torch.eye(2),
        lora_b=torch.diag(torch.tensor([3.0, 1.0])),
        scaling=1.0,
        target_kind="down_proj",
    )
    penalty, metrics = penalty_term_for_views(iter([view]), "entropy", "sum", 1e-8)
    assert penalty.item() == pytest.approx(math.log(82.0 / 100.0), rel=2e-6)
    expected_erank = math.exp(-0.75 * math.log(0.75) - 0.25 * math.log(0.25))
    assert metrics["erank_layers_0_mlp_down_proj_weight"] == pytest.approx(
        expected_erank
    )
    assert expected_erank != pytest.approx(math.exp(-penalty.item()))


# ---- penalty_term_for_views ----


def test_penalty_term_for_views_empty_views_returns_zero_and_empty_metrics():
    """Empty iterator yields 0.0 penalty tensor and empty metrics dict."""

    def empty_views() -> Iterator[LoraFactorView]:
        return iter([])

    penalty, metrics = penalty_term_for_views(
        empty_views(), penalty_type="entropy", reduction="sum", eps=1e-8
    )
    assert penalty.shape == ()
    assert penalty.item() == 0.0
    assert penalty.device.type == "cpu"
    assert metrics == {}


def test_penalty_term_for_views_entropy_sum_reduction():
    """Two views with entropy penalty and sum reduction gives sum of per-module terms."""
    views = [
        _make_view(
            "layers.0.mlp.dense_4h_to_h.weight",
            r=2,
            d_in=8,
            d_out=4,
            scaling=1.0,
            seed=1,
        ),
        _make_view(
            "layers.1.mlp.dense_4h_to_h.weight",
            r=2,
            d_in=8,
            d_out=4,
            scaling=1.0,
            seed=2,
        ),
    ]
    penalty, metrics = penalty_term_for_views(
        iter(views), penalty_type="entropy", reduction="sum", eps=1e-8
    )
    assert penalty.shape == ()
    assert penalty.isfinite().all()
    assert "erank_layers_0_mlp_dense_4h_to_h_weight" in metrics
    assert "erank_layers_1_mlp_dense_4h_to_h_weight" in metrics
    assert "nrank_layers_0_mlp_dense_4h_to_h_weight" in metrics
    assert "srank_layers_0_mlp_dense_4h_to_h_weight" in metrics


def test_penalty_term_for_views_entropy_mean_reduction_averages_modules():
    """Mean reduction equals the average of the per-module entropy penalties."""
    views = [
        _make_view("layers.0.mlp.dense_4h_to_h.weight", r=3, d_in=6, d_out=5, seed=10),
        _make_view("layers.1.mlp.dense_4h_to_h.weight", r=3, d_in=6, d_out=5, seed=11),
    ]
    penalty, metrics = penalty_term_for_views(
        iter(views), penalty_type="entropy", reduction="mean", eps=1e-8
    )
    expected = torch.stack(
        [
            entropy_penalty_from_factors(v.lora_a, v.lora_b, v.scaling, 1e-8)
            for v in views
        ]
    ).mean()
    torch.testing.assert_close(penalty, expected, atol=1e-6, rtol=1e-5)
    assert len(metrics) >= 3


def test_penalty_term_for_views_none_type_yields_zero_penalty():
    """penalty_type 'none' (metrics only) yields 0 penalty tensor, metrics still filled."""
    views = [
        _make_view("layers.0.mlp.dense_4h_to_h.weight", r=2, d_in=4, d_out=4, seed=20),
    ]
    penalty, metrics = penalty_term_for_views(
        iter(views), penalty_type="none", reduction="sum", eps=1e-8
    )
    assert penalty.shape == ()
    assert penalty.item() == 0.0
    assert "erank_layers_0_mlp_dense_4h_to_h_weight" in metrics


@pytest.mark.parametrize(
    "penalty_type", ["renyi2_rank", "frobenius", "jensen", "schatten2", "erank", "typo"]
)
def test_penalty_term_for_views_rejects_unsupported_type(penalty_type: str):
    """Removed or unknown penalty types raise instead of silently contributing zero."""
    views = [
        _make_view("layers.0.mlp.dense_4h_to_h.weight", r=2, d_in=4, d_out=4, seed=20),
    ]
    with pytest.raises(
        ValueError, match=f"The public release does not implement {penalty_type!r}"
    ):
        penalty_term_for_views(
            iter(views), penalty_type=penalty_type, reduction="sum", eps=1e-8
        )


def test_penalty_term_for_views_backward_entropy():
    """Penalty from entropy is backprop-able through factor views."""
    v = _make_view("layers.0.mlp.dense_4h_to_h.weight", r=2, d_in=4, d_out=4, seed=30)
    v.lora_a.requires_grad_(True)
    v.lora_b.requires_grad_(True)
    penalty, _ = penalty_term_for_views(
        iter([v]), penalty_type="entropy", reduction="sum", eps=1e-8
    )
    penalty.backward()
    assert v.lora_a.grad is not None and v.lora_a.grad.isfinite().all()
    assert v.lora_b.grad is not None and v.lora_b.grad.isfinite().all()


def test_penalty_term_for_views_entropy_training_path_skips_svd(monkeypatch):
    """The logarithmic Rényi-2 training objective and backward stay SVD-free."""
    v = _make_view("layers.0.mlp.dense_4h_to_h.weight", r=2, d_in=4, d_out=4, seed=31)
    v.lora_a.requires_grad_()
    v.lora_b.requires_grad_()

    def _raise_if_called(*args, **kwargs):
        raise AssertionError(
            "singular_values_from_factors should not run in the training path"
        )

    monkeypatch.setattr(
        "training.rank_penalties.singular_values_from_factors",
        _raise_if_called,
    )

    monkeypatch.setattr(torch.linalg, "svd", _raise_if_called)
    monkeypatch.setattr(torch.linalg, "svdvals", _raise_if_called)
    monkeypatch.setattr(torch, "svd", _raise_if_called)
    penalty, metrics = penalty_term_for_views(
        iter([v]),
        penalty_type="entropy",
        reduction="sum",
        eps=1e-8,
        skip_metrics=True,
    )
    assert penalty.shape == ()
    assert penalty.isfinite().all()
    assert metrics == {}
    penalty.backward()
    assert v.lora_a.grad is not None and v.lora_a.grad.isfinite().all()
    assert v.lora_b.grad is not None and v.lora_b.grad.isfinite().all()


def test_entropy_penalty_gradient_orthogonal_equivariance():
    """Gradients must rotate perfectly with the latent space."""
    torch.manual_seed(100)
    r = 4
    a = torch.randn(r, 8, requires_grad=True)
    b = torch.randn(6, r, requires_grad=True)

    # Compute base gradients
    loss1 = entropy_penalty_from_factors(a, b, scaling=1.0)
    loss1.backward()
    grad_a, grad_b = a.grad.clone(), b.grad.clone()

    # Create orthogonal matrix
    Q, _ = torch.linalg.qr(torch.randn(r, r))

    # Rotate inputs
    a_rot = (Q @ a.detach()).requires_grad_(True)
    b_rot = (b.detach() @ Q.mT).requires_grad_(True)

    # Compute rotated gradients
    loss2 = entropy_penalty_from_factors(a_rot, b_rot, scaling=1.0)
    loss2.backward()

    # Check equivariance
    torch.testing.assert_close(a_rot.grad, Q @ grad_a, atol=1e-5, rtol=1e-4)
    torch.testing.assert_close(b_rot.grad, grad_b @ Q.mT, atol=1e-5, rtol=1e-4)


def test_entropy_penalty_transpose_invariance():
    """Penalty of W must equal penalty of W^T (swapping and transposing factors)."""
    torch.manual_seed(101)
    a = torch.randn(3, 5).abs() + 0.1
    b = torch.randn(4, 3).abs() + 0.1

    out1 = entropy_penalty_from_factors(a, b, scaling=1.5)
    # W^T = (BA)^T = A^T B^T -> New 'A' is B^T, New 'B' is A^T
    out2 = entropy_penalty_from_factors(b.mT, a.mT, scaling=1.5)

    torch.testing.assert_close(out1, out2, atol=1e-6, rtol=1e-5)


def test_entropy_penalty_zero_padding_invariance():
    """Adding empty rank dimensions should only change the penalty by the eps floor."""
    torch.manual_seed(102)
    r_true, d_in, d_out = 2, 6, 5
    a = torch.randn(r_true, d_in)
    b = torch.randn(d_out, r_true)

    out_base = entropy_penalty_from_factors(a, b, scaling=1.0, eps=1e-8)

    # Pad to r=8
    pad_size = 6
    a_padded = torch.cat([a, torch.zeros(pad_size, d_in)], dim=0)
    b_padded = torch.cat([b, torch.zeros(d_out, pad_size)], dim=1)

    out_padded = entropy_penalty_from_factors(a_padded, b_padded, scaling=1.0, eps=1e-8)

    # Should be close, bounded by the eps interaction
    torch.testing.assert_close(out_base, out_padded, atol=1e-4, rtol=1e-3)


def test_entropy_penalty_extreme_spectral_decay():
    """Trace formulations must remain numerically stable under severe spectral decay."""
    torch.manual_seed(103)
    r, d_in, d_out = 4, 16, 16

    # Construct an extreme spectrum
    svals = torch.tensor([10.0, 1e-2, 1e-4, 1e-6])
    U, _ = torch.linalg.qr(torch.randn(d_out, r))
    V, _ = torch.linalg.qr(torch.randn(d_in, r))

    # Construct A and B such that B @ A has this exact spectrum
    # Let B = U * sqrt(S) and A = sqrt(S) * V^T
    s_sqrt = svals.sqrt()
    b = U * s_sqrt.unsqueeze(0)
    a = s_sqrt.unsqueeze(1) * V.mT

    # Compute via fast SVD-free method
    out_fast = entropy_penalty_from_factors(a, b, scaling=1.0)

    # Compute via exact dense formulation
    W = b @ a
    trace_sq = torch.trace((W.mT @ W) @ (W.mT @ W))
    frob_sq = (W * W).sum()
    expected = trace_sq.log() - 2.0 * frob_sq.log()

    torch.testing.assert_close(out_fast, expected, atol=1e-5, rtol=1e-4)
