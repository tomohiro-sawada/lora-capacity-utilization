"""Tests for model factory (create_causal_lm, build_model_for_run)."""

from __future__ import annotations

from unittest.mock import patch

import pytest

from model.model_factory import build_model_for_run, create_causal_lm
from model.trainable_parameter_policy import (
    W_DOWN_MODULE_SUFFIX,
    W_UP_MODULE_SUFFIX,
    collect_trainable_parameter_names,
)
from training.run_config import RunConfig


# --- Tests for build_model_for_run (offline via patched create_causal_lm) ---


def test_build_model_for_run_ff_returns_model_with_only_w_down_trainable(
    tiny_neox_model,
):
    """build_model_for_run(adaptation_method=ff) yields only dense_4h_to_h.weight trainable."""
    config = RunConfig(
        base_model_id="EleutherAI/pythia-70m",
        fine_tuning_dataset_id="openai/gsm8k",
        dataset_split_name_train="train",
        dataset_split_name_validation="validation",
        context_length_tokens=64,
        trainable_parameter_policy="mlp_w_down_only",
        adaptation_method="ff",
    )
    with patch(
        "model.model_factory.create_causal_lm",
        return_value=tiny_neox_model,
    ):
        model = build_model_for_run(config)

    trainable = collect_trainable_parameter_names(model)
    assert len(trainable) == 2  # 2 layers
    for name in trainable:
        assert name.endswith(".dense_4h_to_h.weight")
        assert W_DOWN_MODULE_SUFFIX in name


@pytest.mark.parametrize("revision", ["a" * 40, None])
def test_build_model_for_run_forwards_configured_model_revision(
    tiny_neox_model, revision
):
    """The pin set in RunConfig reaches the Hub loader; no pin adds no argument."""
    config = RunConfig(
        base_model_id="EleutherAI/pythia-70m",
        fine_tuning_dataset_id="openai/gsm8k",
        dataset_split_name_train="train",
        dataset_split_name_validation="validation",
        context_length_tokens=64,
        trainable_parameter_policy="mlp_w_down_only",
        adaptation_method="ff",
        base_model_revision=revision,
    )
    with patch(
        "model.model_factory.AutoModelForCausalLM.from_pretrained",
        return_value=tiny_neox_model,
    ) as load:
        build_model_for_run(config)

    assert load.call_args.args == ("EleutherAI/pythia-70m",)
    if revision is None:
        assert "revision" not in load.call_args.kwargs
    else:
        assert load.call_args.kwargs["revision"] == revision


def test_build_model_for_run_lora_returns_peft_with_only_lora_trainable(
    tiny_neox_model,
):
    """build_model_for_run(adaptation_method=lora) yields only LoRA adapter params trainable."""
    config = RunConfig(
        base_model_id="EleutherAI/pythia-70m",
        fine_tuning_dataset_id="openai/gsm8k",
        dataset_split_name_train="train",
        dataset_split_name_validation="validation",
        context_length_tokens=64,
        trainable_parameter_policy="mlp_w_down_only",
        adaptation_method="lora",
        lora_rank=4,
        lora_alpha=8.0,
        lora_dropout=0.0,
    )
    with patch(
        "model.model_factory.create_causal_lm",
        return_value=tiny_neox_model,
    ):
        model = build_model_for_run(config)

    trainable = collect_trainable_parameter_names(model)
    assert len(trainable) > 0
    for name in trainable:
        assert "lora_" in name and "dense_4h_to_h" in name


def test_build_model_for_run_rejects_lora_rank_above_feasible_cap(tiny_neox_model):
    """lora_rank above min(in,out) for targeted linears raises before adapter apply."""
    config = RunConfig(
        base_model_id="EleutherAI/pythia-70m",
        fine_tuning_dataset_id="openai/gsm8k",
        dataset_split_name_train="train",
        dataset_split_name_validation="validation",
        context_length_tokens=64,
        trainable_parameter_policy="mlp_w_down_only",
        adaptation_method="lora",
        lora_rank=999,
        lora_alpha=8.0,
        lora_dropout=0.0,
    )
    with patch(
        "model.model_factory.create_causal_lm",
        return_value=tiny_neox_model,
    ):
        with pytest.raises(ValueError, match="exceeds maximum feasible LoRA rank"):
            build_model_for_run(config)


def test_build_model_for_run_ff_mlp_w_up_and_w_down_trainable(tiny_neox_model):
    """mlp_w_up_and_w_down policy unfreezes dense_4h_to_h and dense_h_to_4h in FF."""
    config = RunConfig(
        base_model_id="EleutherAI/pythia-70m",
        fine_tuning_dataset_id="openai/gsm8k",
        dataset_split_name_train="train",
        dataset_split_name_validation="validation",
        context_length_tokens=64,
        trainable_parameter_policy="mlp_w_up_and_w_down",
        adaptation_method="ff",
    )
    with patch(
        "model.model_factory.create_causal_lm",
        return_value=tiny_neox_model,
    ):
        model = build_model_for_run(config)

    trainable = collect_trainable_parameter_names(model)
    assert len(trainable) == 4  # 2 layers * 2 (W_down + W_up)
    for name in trainable:
        assert name.endswith(".dense_4h_to_h.weight") or name.endswith(
            ".dense_h_to_4h.weight"
        )
        assert W_DOWN_MODULE_SUFFIX in name or W_UP_MODULE_SUFFIX in name


def test_build_model_for_run_ff_mlp_w_down_and_norms_trainable(tiny_neox_model):
    """mlp_w_down_and_norms policy unfreezes dense_4h_to_h and layer norms in FF."""
    config = RunConfig(
        base_model_id="EleutherAI/pythia-70m",
        fine_tuning_dataset_id="openai/gsm8k",
        dataset_split_name_train="train",
        dataset_split_name_validation="validation",
        context_length_tokens=64,
        trainable_parameter_policy="mlp_w_down_and_norms",
        adaptation_method="ff",
    )
    with patch(
        "model.model_factory.create_causal_lm",
        return_value=tiny_neox_model,
    ):
        model = build_model_for_run(config)

    trainable = collect_trainable_parameter_names(model)
    assert (
        len(trainable) >= 6
    )  # 2 layers: dense_4h_to_h + input_layernorm + post_attention_layernorm
    w_down_count = sum(1 for n in trainable if W_DOWN_MODULE_SUFFIX in n)
    assert w_down_count == 2
    layernorm_count = sum(
        1
        for n in trainable
        if "input_layernorm" in n or "post_attention_layernorm" in n
    )
    assert layernorm_count >= 2


def test_build_model_for_run_lora_mlp_w_up_and_w_down(tiny_neox_model):
    """mlp_w_up_and_w_down + LoRA yields LoRA adapters for dense_4h_to_h and dense_h_to_4h."""
    config = RunConfig(
        base_model_id="EleutherAI/pythia-70m",
        fine_tuning_dataset_id="openai/gsm8k",
        dataset_split_name_train="train",
        dataset_split_name_validation="validation",
        context_length_tokens=64,
        trainable_parameter_policy="mlp_w_up_and_w_down",
        adaptation_method="lora",
        lora_rank=4,
        lora_alpha=8.0,
        lora_dropout=0.0,
    )
    with patch(
        "model.model_factory.create_causal_lm",
        return_value=tiny_neox_model,
    ):
        model = build_model_for_run(config)

    trainable = collect_trainable_parameter_names(model)
    assert len(trainable) > 0
    dense_4h = sum(1 for n in trainable if "dense_4h_to_h" in n and "lora_" in n)
    dense_h_4h = sum(1 for n in trainable if "dense_h_to_4h" in n and "lora_" in n)
    assert dense_4h >= 2
    assert dense_h_4h >= 2


def test_build_model_for_run_lora_mlp_w_down_and_norms(tiny_neox_model):
    """mlp_w_down_and_norms + LoRA yields LoRA on dense_4h_to_h and unfrozen norms."""
    config = RunConfig(
        base_model_id="EleutherAI/pythia-70m",
        fine_tuning_dataset_id="openai/gsm8k",
        dataset_split_name_train="train",
        dataset_split_name_validation="validation",
        context_length_tokens=64,
        trainable_parameter_policy="mlp_w_down_and_norms",
        adaptation_method="lora",
        lora_rank=4,
        lora_alpha=8.0,
        lora_dropout=0.0,
    )
    with patch(
        "model.model_factory.create_causal_lm",
        return_value=tiny_neox_model,
    ):
        model = build_model_for_run(config)

    trainable = collect_trainable_parameter_names(model)
    assert len(trainable) > 0
    lora_w_down = [n for n in trainable if "dense_4h_to_h" in n and "lora_" in n]
    norms = [n for n in trainable if "layernorm" in n and "lora_" not in n]
    assert len(lora_w_down) >= 2
    assert len(norms) >= 2


def test_build_model_for_run_raises_on_invalid_adaptation_method(tiny_neox_model):
    """build_model_for_run raises ValueError for invalid adaptation_method."""
    config = RunConfig(
        base_model_id="EleutherAI/pythia-70m",
        fine_tuning_dataset_id="openai/gsm8k",
        dataset_split_name_train="train",
        dataset_split_name_validation="validation",
        context_length_tokens=64,
        trainable_parameter_policy="mlp_w_down_only",
        adaptation_method="invalid",
    )
    # Config validation will fail before we get to build; validate() is called inside build_model_for_run
    with patch(
        "model.model_factory.create_causal_lm",
        return_value=tiny_neox_model,
    ):
        with pytest.raises(ValueError, match="adaptation_method"):
            build_model_for_run(config)


# --- Tests for create_causal_lm (error path only; no network) ---


def test_create_causal_lm_raises_for_unsupported_architecture():
    """create_causal_lm raises when model_type is not in architecture_spec."""
    from transformers import GPT2Config, GPT2LMHeadModel

    config = GPT2Config(vocab_size=1000, n_positions=64, n_embd=32, n_layer=1, n_head=2)
    gpt2 = GPT2LMHeadModel(config)

    with patch(
        "model.model_factory.AutoModelForCausalLM.from_pretrained",
        return_value=gpt2,
    ):
        with pytest.raises(ValueError, match="Unsupported causal LM architecture"):
            create_causal_lm("gpt2")


def test_create_causal_lm_accepts_supported_llama(tiny_llama_model):
    """Supported ``model_type`` (e.g. llama) passes validation and returns the loaded model."""
    with patch(
        "model.model_factory.AutoModelForCausalLM.from_pretrained",
        return_value=tiny_llama_model,
    ):
        out = create_causal_lm("hf/llama-tiny")
    assert out is tiny_llama_model


def test_hub_tokenizer_forwards_model_revision():
    from model.model_factory import create_tokenizer

    revision = "a" * 40
    with patch("model.model_factory.AutoTokenizer.from_pretrained") as load:
        tokenizer = create_tokenizer("org/model", revision=revision)
    load.assert_called_once_with("org/model", revision=revision)
    assert tokenizer is load.return_value
