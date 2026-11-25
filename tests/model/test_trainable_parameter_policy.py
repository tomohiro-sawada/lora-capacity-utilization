"""Tests for trainable parameter policy (W_down only, frozen norms/biases)."""

from __future__ import annotations

import pytest
import torch

from model.architecture_spec import get_architecture_spec_for_model
from model.trainable_parameter_policy import (
    W_DOWN_MODULE_SUFFIX,
    MlpWDownAndNormsFrozenBiasesPolicy,
    MlpWDownOnlyFrozenNormsFrozenBiasesPolicy,
    assert_only_expected_trainables,
    collect_trainable_parameter_names,
    get_trainable_parameter_policy,
    lora_target_modules_for_policy,
)


# --- Tests for collect_trainable_parameter_names ---


def test_collect_trainable_parameter_names_returns_only_requires_grad(
    tiny_neox_model,
):
    """Before policy: no params trainable if we freeze manually."""
    for p in tiny_neox_model.parameters():
        p.requires_grad = False
    names = collect_trainable_parameter_names(tiny_neox_model)
    assert names == []


def test_collect_trainable_parameter_names_returns_all_when_all_trainable(
    tiny_neox_model,
):
    """When all params have requires_grad=True, all names returned."""
    names = collect_trainable_parameter_names(tiny_neox_model)
    assert len(names) > 0
    for name, p in tiny_neox_model.named_parameters():
        assert p.requires_grad
        assert name in names


# --- Tests for assert_only_expected_trainables ---


def test_assert_only_expected_trainables_passes_when_all_match():
    """No raise when every name contains an allowed substring."""
    assert_only_expected_trainables(
        ["gpt_neox.layers.0.mlp.dense_4h_to_h.weight"],
        allowed_substrings=(W_DOWN_MODULE_SUFFIX,),
    )


def test_assert_only_expected_trainables_raises_on_unexpected():
    """Raises AssertionError when a name has no allowed substring."""
    with pytest.raises(AssertionError, match="does not match"):
        assert_only_expected_trainables(
            ["gpt_neox.layers.0.attention.query.weight"],
            allowed_substrings=(W_DOWN_MODULE_SUFFIX,),
        )


# --- Tests for MlpWDownOnlyFrozenNormsFrozenBiasesPolicy ---


def test_mlp_w_down_only_policy_unfreezes_only_dense_4h_to_h_weight(
    tiny_neox_model,
):
    """After policy: only .mlp.dense_4h_to_h.weight is trainable per layer."""
    policy = MlpWDownOnlyFrozenNormsFrozenBiasesPolicy()
    summary = policy.apply_to_model(tiny_neox_model)

    trainable = summary.trainable_parameter_names
    assert len(trainable) == 2  # 2 layers
    for name in trainable:
        assert name.endswith(".dense_4h_to_h.weight")
        assert "mlp" in name
    # Biases and all other params frozen
    for name, p in tiny_neox_model.named_parameters():
        if name in trainable:
            assert p.requires_grad
        else:
            assert not p.requires_grad


def test_mlp_w_down_only_policy_trainable_count_matches_w_down_weights(
    tiny_neox_model,
):
    """Trainable count = num_layers * (hidden * intermediate) for W_down."""
    policy = MlpWDownOnlyFrozenNormsFrozenBiasesPolicy()
    summary = policy.apply_to_model(tiny_neox_model)

    # dense_4h_to_h: (hidden_size, intermediate_size) per layer
    expected_per_layer = 32 * 128  # hidden_size=32, intermediate_size=128
    expected_total = 2 * expected_per_layer  # 2 layers
    assert summary.trainable_num_parameters == expected_total
    assert summary.total_num_parameters > summary.trainable_num_parameters
    assert summary.policy_name == "mlp_w_down_only_frozen_norms_frozen_biases"


# --- Tests for get_trainable_parameter_policy ---


def test_get_trainable_parameter_policy_accepts_mlp_w_down_only():
    """Alias mlp_w_down_only returns W_down-only policy."""
    policy = get_trainable_parameter_policy("mlp_w_down_only")
    assert policy.policy_name == "mlp_w_down_only_frozen_norms_frozen_biases"


def test_get_trainable_parameter_policy_accepts_canonical_id():
    """Canonical id returns same policy."""
    policy = get_trainable_parameter_policy(
        "mlp_w_down_only_frozen_norms_frozen_biases"
    )
    assert policy.policy_name == "mlp_w_down_only_frozen_norms_frozen_biases"


def test_get_trainable_parameter_policy_raises_for_unknown():
    """Unknown policy id raises ValueError."""
    with pytest.raises(ValueError, match="Unknown trainable_parameter_policy"):
        get_trainable_parameter_policy("unknown_policy")


@pytest.mark.parametrize(
    "model_fixture,expected_w_down,expected_pair",
    [
        ("tiny_neox_model", "dense_4h_to_h", ["dense_4h_to_h", "dense_h_to_4h"]),
        ("tiny_llama_model", "down_proj", ["down_proj", "up_proj"]),
        ("tiny_qwen2_model", "down_proj", ["down_proj", "up_proj"]),
        ("tiny_olmo2_model", "down_proj", ["down_proj", "up_proj"]),
    ],
)
def test_lora_target_modules_reflect_architecture(
    request: pytest.FixtureRequest,
    model_fixture: str,
    expected_w_down: str,
    expected_pair: list[str],
) -> None:
    """LoRA target module lists follow ``architecture_spec`` for each model family."""
    model = request.getfixturevalue(model_fixture)
    spec = get_architecture_spec_for_model(model)
    assert lora_target_modules_for_policy("mlp_w_down_only", spec) == [expected_w_down]
    assert lora_target_modules_for_policy("mlp_w_up_and_w_down", spec) == expected_pair


@pytest.mark.parametrize(
    "model_fixture,expected_suffix",
    [
        ("tiny_neox_model", ".dense_4h_to_h.weight"),
        ("tiny_llama_model", ".down_proj.weight"),
        ("tiny_qwen2_model", ".down_proj.weight"),
        ("tiny_olmo2_model", ".down_proj.weight"),
    ],
)
def test_mlp_w_down_only_policy_unfreezes_architecture_w_down(
    request: pytest.FixtureRequest,
    model_fixture: str,
    expected_suffix: str,
) -> None:
    """W_down-only policy unfreezes the architecture-specific MLP down projection."""
    model = request.getfixturevalue(model_fixture)
    policy = MlpWDownOnlyFrozenNormsFrozenBiasesPolicy()
    summary = policy.apply_to_model(model)
    trainable = summary.trainable_parameter_names
    assert len(trainable) >= 2
    for name in trainable:
        assert name.endswith(expected_suffix)


def test_mlp_w_down_and_norms_llama_unfreezes_rmsnorm_weights_by_suffix(
    tiny_llama_model,
) -> None:
    """Norms policy matches RMSNorm modules by configured suffixes (not LayerNorm class)."""
    policy = MlpWDownAndNormsFrozenBiasesPolicy()
    summary = policy.apply_to_model(tiny_llama_model)
    names = summary.trainable_parameter_names
    assert any(n.endswith(".mlp.down_proj.weight") for n in names)
    assert any("input_layernorm" in n for n in names)
    assert any("post_attention_layernorm" in n for n in names)


def test_mlp_w_down_and_norms_olmo2_uses_spec_norm_suffixes(tiny_olmo2_model) -> None:
    """OLMo-2 uses post_attention / post_feedforward layernorms per architecture_spec."""
    policy = MlpWDownAndNormsFrozenBiasesPolicy()
    summary = policy.apply_to_model(tiny_olmo2_model)
    names = summary.trainable_parameter_names
    assert any("down_proj" in n for n in names)
    assert any("post_attention_layernorm" in n for n in names)
    assert any("post_feedforward_layernorm" in n for n in names)
    assert not any("q_norm" in n for n in names)


# --- Gradient sanity (integration) ---


def test_gradient_sanity_ff_only_w_down_receives_grads(tiny_neox_model):
    """One forward+backward: grads only on W_down; zero/None elsewhere."""
    policy = MlpWDownOnlyFrozenNormsFrozenBiasesPolicy()
    policy.apply_to_model(tiny_neox_model)

    batch_size, seq_len = 2, 4
    torch.manual_seed(42)
    input_ids = torch.randint(0, 1000, (batch_size, seq_len))
    attention_mask = torch.ones_like(input_ids)
    labels = input_ids.clone()
    labels[labels == 0] = -100  # ignore index

    out = tiny_neox_model(
        input_ids=input_ids,
        attention_mask=attention_mask,
        labels=labels,
    )
    out.loss.backward()

    for name, p in tiny_neox_model.named_parameters():
        if p.requires_grad:
            assert p.grad is not None, f"{name} should have grad"
            assert p.grad.abs().sum() != 0, f"{name} grad should be non-zero"
        else:
            assert p.grad is None or p.grad.abs().sum() == 0, (
                f"{name} should have no grad"
            )
