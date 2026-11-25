"""Tests for LoRA factory (W_down only, base frozen)."""

from __future__ import annotations

import copy
import torch

from model.lora_factory import apply_lora_to_w_down
from model.trainable_parameter_policy import collect_trainable_parameter_names


def test_apply_lora_to_w_down_only_lora_params_trainable(tiny_neox_model):
    """After LoRA: trainables are only LoRA adapter params, not base weights."""
    peft_model = apply_lora_to_w_down(
        tiny_neox_model,
        lora_rank=4,
        lora_alpha=8.0,
        lora_dropout=0.0,
    )
    trainable = collect_trainable_parameter_names(peft_model)

    for name in trainable:
        assert "lora_" in name, f"Expected only LoRA params trainable, got {name!r}"
        assert "dense_4h_to_h" in name, (
            f"LoRA param {name!r} should be for dense_4h_to_h"
        )


def test_apply_lora_to_w_down_no_attention_or_embeddings_trainable(
    tiny_neox_model,
):
    """No trainables in attention or embeddings; only dense_4h_to_h LoRA."""
    peft_model = apply_lora_to_w_down(
        tiny_neox_model,
        lora_rank=4,
        lora_alpha=8.0,
        lora_dropout=0.0,
    )
    trainable = collect_trainable_parameter_names(peft_model)

    assert len(trainable) > 0
    for name in trainable:
        assert "dense_4h_to_h" in name and "lora_" in name
        # No attention or embedding params (only MLP W_down LoRA)
        assert "query" not in name and "key" not in name and "value" not in name
        assert "embed" not in name.lower()


def test_gradient_sanity_lora_only_adapter_receives_grads(tiny_neox_model):
    """One forward+backward: grads only on LoRA params; base grads None/zero."""
    peft_model = apply_lora_to_w_down(
        tiny_neox_model,
        lora_rank=4,
        lora_alpha=8.0,
        lora_dropout=0.0,
    )

    batch_size, seq_len = 2, 4
    torch.manual_seed(42)
    input_ids = torch.randint(0, 1000, (batch_size, seq_len))
    attention_mask = torch.ones_like(input_ids)
    labels = input_ids.clone()
    labels[labels == 0] = -100

    out = peft_model(
        input_ids=input_ids,
        attention_mask=attention_mask,
        labels=labels,
    )
    out.loss.backward()

    for name, p in peft_model.named_parameters():
        if p.requires_grad:
            assert p.grad is not None, f"{name} should have grad"
        else:
            assert p.grad is None or p.grad.abs().sum() == 0, (
                f"{name} should have no grad"
            )


# --- Tests: forward effect and init equivalence (catch LoRA not in forward path) ---


def test_lora_forward_output_changes_when_adapter_weights_change(tiny_neox_model):
    """Changing a LoRA parameter must change forward output (LoRA is in the path)."""
    peft_model = apply_lora_to_w_down(
        tiny_neox_model,
        lora_rank=4,
        lora_alpha=8.0,
        lora_dropout=0.0,
    )
    peft_model.eval()

    torch.manual_seed(123)
    input_ids = torch.randint(1, 100, (1, 4))
    attention_mask = torch.ones_like(input_ids)
    labels = input_ids.clone()

    with torch.no_grad():
        out_before = peft_model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels,
        )

    # Perturb all LoRA B weights so the forward output changes (PEFT: lora_B.default.weight).
    found = False
    for name, p in peft_model.named_parameters():
        if "lora_B" in name and "dense_4h_to_h" in name:
            with torch.no_grad():
                p.add_(5.0)
            found = True
    assert found, "No lora_B parameter found for dense_4h_to_h"

    with torch.no_grad():
        out_after = peft_model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels,
        )

    assert not torch.equal(out_before.logits, out_after.logits), (
        "LoRA adapter must affect forward: perturbing lora_B should change logits"
    )


def test_lora_init_b_zero_matches_base_output(tiny_neox_model):
    """With B=0 at init, PeftModel output should match base model (ΔW=0)."""
    base_model = copy.deepcopy(tiny_neox_model)
    base_model.eval()

    peft_model = apply_lora_to_w_down(
        tiny_neox_model,
        lora_rank=4,
        lora_alpha=8.0,
        lora_dropout=0.0,
    )
    peft_model.eval()

    torch.manual_seed(456)
    input_ids = torch.randint(1, 100, (1, 4))
    attention_mask = torch.ones_like(input_ids)

    with torch.no_grad():
        base_out = base_model(
            input_ids=input_ids,
            attention_mask=attention_mask,
        )
        peft_out = peft_model(
            input_ids=input_ids,
            attention_mask=attention_mask,
        )

    assert base_out.logits.shape == peft_out.logits.shape
    torch.testing.assert_close(
        base_out.logits,
        peft_out.logits,
        msg="With B=0, LoRA output should match base",
    )


# --- Tests: optimizer actually updates LoRA params ---


def test_lora_one_optimizer_step_changes_adapter_params(tiny_neox_model):
    """One forward + backward + optimizer.step() must change at least one LoRA param."""
    peft_model = apply_lora_to_w_down(
        tiny_neox_model,
        lora_rank=4,
        lora_alpha=8.0,
        lora_dropout=0.0,
    )
    trainable = [p for p in peft_model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=1e-3)

    batch_size, seq_len = 2, 4
    torch.manual_seed(789)
    input_ids = torch.randint(1, 100, (batch_size, seq_len))
    attention_mask = torch.ones_like(input_ids)
    labels = input_ids.clone()
    labels[labels == 0] = -100

    param_copies = {id(p): p.data.clone() for p in trainable}

    out = peft_model(
        input_ids=input_ids,
        attention_mask=attention_mask,
        labels=labels,
    )
    out.loss.backward()
    optimizer.step()

    changed = [
        name
        for name, p in peft_model.named_parameters()
        if p.requires_grad and not torch.equal(p.data, param_copies[id(p)])
    ]
    assert len(changed) >= 1, (
        "At least one LoRA parameter must change after one optimizer step"
    )


def test_all_trainable_params_in_optimizer_param_groups(tiny_neox_model):
    """Every parameter with requires_grad must be in exactly one optimizer param group."""
    peft_model = apply_lora_to_w_down(
        tiny_neox_model,
        lora_rank=4,
        lora_alpha=8.0,
        lora_dropout=0.0,
    )
    trainable = [p for p in peft_model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=1e-4)

    param_ids_in_optimizer = {
        id(p) for group in optimizer.param_groups for p in group["params"]
    }
    trainable_ids = {id(p) for p in trainable}

    assert param_ids_in_optimizer == trainable_ids, (
        "Optimizer must contain exactly the trainable parameters (no missing, no extra)"
    )


# --- Tests: scaling convention (alpha/r) ---


def test_lora_different_alpha_produces_different_output(tiny_neox_model):
    """Different alpha (same rank) must change effective scale and thus output."""
    torch.manual_seed(111)
    base1 = copy.deepcopy(tiny_neox_model)
    base2 = copy.deepcopy(tiny_neox_model)

    peft_alpha8 = apply_lora_to_w_down(
        base1,
        lora_rank=4,
        lora_alpha=8.0,
        lora_dropout=0.0,
    )
    peft_alpha16 = apply_lora_to_w_down(
        base2,
        lora_rank=4,
        lora_alpha=16.0,
        lora_dropout=0.0,
    )
    peft_alpha8.eval()
    peft_alpha16.eval()

    # Same non-zero perturbation to lora_B in each model so ΔW differs only by scale (alpha/r).
    for name, p in peft_alpha8.named_parameters():
        if "lora_B" in name and "dense_4h_to_h" in name:
            with torch.no_grad():
                p.add_(0.5)
    for name, p in peft_alpha16.named_parameters():
        if "lora_B" in name and "dense_4h_to_h" in name:
            with torch.no_grad():
                p.add_(0.5)

    torch.manual_seed(222)
    input_ids = torch.randint(1, 100, (1, 4))
    attention_mask = torch.ones_like(input_ids)

    with torch.no_grad():
        out8 = peft_alpha8(input_ids=input_ids, attention_mask=attention_mask)
        out16 = peft_alpha16(input_ids=input_ids, attention_mask=attention_mask)

    assert not torch.allclose(out8.logits, out16.logits), (
        "Different alpha must produce different outputs (effective scale alpha/r)"
    )
