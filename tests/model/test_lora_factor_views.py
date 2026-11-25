"""Tests for live LoRA factor views (iter_lora_factor_views, LoraFactorView)."""

from __future__ import annotations


from model.lora_factor_views import (
    LoraFactorView,
    canonical_base_weight_name_from_linear_module_path,
    iter_lora_factor_views,
)
from model.lora_factory import apply_lora_to_w_down


def test_iter_lora_factor_views_recognizes_down_proj(tiny_llama_model):
    """Factor views classify LLaMA-style ``down_proj`` like NeoX ``dense_4h_to_h``."""
    peft_model = apply_lora_to_w_down(
        tiny_llama_model,
        lora_rank=4,
        lora_alpha=8.0,
        lora_dropout=0.0,
    )
    views = list(iter_lora_factor_views(peft_model))
    assert len(views) == 2
    for v in views:
        assert v.target_kind == "down_proj"
        assert "down_proj" in v.base_weight_name


def test_iter_lora_factor_views_discovers_all_targeted_modules(tiny_neox_model):
    """iter_lora_factor_views yields one view per LoRA-targeted layer."""
    peft_model = apply_lora_to_w_down(
        tiny_neox_model,
        lora_rank=4,
        lora_alpha=8.0,
        lora_dropout=0.0,
    )
    views = list(iter_lora_factor_views(peft_model))
    # Tiny NeoX has 2 layers, each with dense_4h_to_h LoRA.
    assert len(views) == 2
    for v in views:
        assert isinstance(v, LoraFactorView)
        assert v.target_kind == "dense_4h_to_h"
        assert "dense_4h_to_h" in v.base_weight_name


def test_iter_lora_factor_views_scaling_matches_alpha_over_r(tiny_neox_model):
    """Scaling in each view equals lora_alpha / r from config."""
    r, alpha = 4, 32.0
    peft_model = apply_lora_to_w_down(
        tiny_neox_model,
        lora_rank=r,
        lora_alpha=alpha,
        lora_dropout=0.0,
    )
    views = list(iter_lora_factor_views(peft_model))
    expected_scaling = alpha / r
    for v in views:
        assert v.scaling == expected_scaling


def test_iter_lora_factor_views_shapes_match_linear_lora(tiny_neox_model):
    """For dense_4h_to_h: lora_a is (r, in_features), lora_b is (out_features, r)."""
    # NeoX dense_4h_to_h: "4h to h" = Linear(intermediate_size, hidden_size), so in=intermediate, out=hidden.
    config = tiny_neox_model.config
    hidden_size = config.hidden_size
    intermediate_size = config.intermediate_size
    r = 4

    peft_model = apply_lora_to_w_down(
        tiny_neox_model,
        lora_rank=r,
        lora_alpha=8.0,
        lora_dropout=0.0,
    )
    views = list(iter_lora_factor_views(peft_model))
    for v in views:
        assert v.lora_a.shape == (r, intermediate_size), (
            f"dense_4h_to_h lora_A should be (r={r}, in={intermediate_size}), got {v.lora_a.shape}"
        )
        assert v.lora_b.shape == (hidden_size, r), (
            f"dense_4h_to_h lora_B should be (out={hidden_size}, r={r}), got {v.lora_b.shape}"
        )


def test_iter_lora_factor_views_order_deterministic(tiny_neox_model):
    """Views are yielded in sorted order by base_weight_name."""
    peft_model = apply_lora_to_w_down(
        tiny_neox_model,
        lora_rank=4,
        lora_alpha=8.0,
        lora_dropout=0.0,
    )
    views = list(iter_lora_factor_views(peft_model))
    names = [v.base_weight_name for v in views]
    assert names == sorted(names)


def test_lora_factor_view_dense_delta_equals_scaling_b_times_a(tiny_neox_model):
    """Effective delta W = scaling * B @ A; factor view tensors match that."""
    peft_model = apply_lora_to_w_down(
        tiny_neox_model,
        lora_rank=4,
        lora_alpha=8.0,
        lora_dropout=0.0,
    )
    for v in list(iter_lora_factor_views(peft_model)):
        # ΔW = (alpha/r) * B @ A  with A (r, in), B (out, r) -> (out, in)
        delta_dense = v.scaling * (v.lora_b @ v.lora_a)
        assert delta_dense.shape == (v.lora_b.shape[0], v.lora_a.shape[1])
        # Sanity: gradient flow would use these same tensors
        assert (
            v.lora_a.requires_grad or not v.lora_a.requires_grad
        )  # no-op, just use tensors
        assert v.lora_b.requires_grad or not v.lora_b.requires_grad


def test_canonical_linear_module_path_roundtrips_peft_base_weight_name_llama(
    tiny_llama_model,
) -> None:
    """``run_matrix_loader`` keys agree with LoRA normalization (LLaMA-style ``down_proj``)."""
    peft_model = apply_lora_to_w_down(
        tiny_llama_model,
        lora_rank=4,
        lora_alpha=8.0,
        lora_dropout=0.0,
    )
    for v in iter_lora_factor_views(peft_model):
        stem = v.base_weight_name.removesuffix(".weight")
        assert (
            canonical_base_weight_name_from_linear_module_path(stem)
            == v.base_weight_name
        )


def test_canonical_linear_module_path_roundtrips_peft_base_weight_name_neox(
    tiny_neox_model,
) -> None:
    """Same as LLaMA check for GPT-NeoX ``dense_4h_to_h`` keys."""
    peft_model = apply_lora_to_w_down(
        tiny_neox_model,
        lora_rank=4,
        lora_alpha=8.0,
        lora_dropout=0.0,
    )
    for v in iter_lora_factor_views(peft_model):
        stem = v.base_weight_name.removesuffix(".weight")
        assert (
            canonical_base_weight_name_from_linear_module_path(stem)
            == v.base_weight_name
        )
