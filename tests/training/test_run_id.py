"""Tests for run_id_from_config: locks in run-id scheme so it stays stable."""

from __future__ import annotations

import pytest

from training.run_config import RunConfig
from training.run_id import policy_slug_from_policy_id, run_id_from_config


# --- Tests for policy_slug_from_policy_id ---


def test_policy_slug_mlp_w_down_only():
    """mlp_w_down_only -> mlp-wdown."""
    assert policy_slug_from_policy_id("mlp_w_down_only") == "mlp-wdown"
    assert (
        policy_slug_from_policy_id("mlp_w_down_only_frozen_norms_frozen_biases")
        == "mlp-wdown"
    )


def test_policy_slug_mlp_w_up_and_w_down():
    """mlp_w_up_and_w_down -> mlp-wup-wdown."""
    assert policy_slug_from_policy_id("mlp_w_up_and_w_down") == "mlp-wup-wdown"


def test_policy_slug_mlp_w_down_and_norms():
    """mlp_w_down_and_norms -> mlp-wdown-norms."""
    assert policy_slug_from_policy_id("mlp_w_down_and_norms") == "mlp-wdown-norms"


def test_policy_slug_raises_for_unknown():
    """Unknown policy id raises ValueError."""
    with pytest.raises(ValueError, match="Unknown trainable_parameter_policy"):
        policy_slug_from_policy_id("unknown_policy")


# --- Tests for FF config ---


def test_run_id_ff_single_seed():
    """FF config yields expected run id format with policy slug."""
    config = RunConfig(
        base_model_id="EleutherAI/pythia-70m",
        fine_tuning_dataset_id="openai/gsm8k",
        dataset_split_name_train="train",
        dataset_split_name_validation="validation",
        context_length_tokens=512,
        trainable_parameter_policy="mlp_w_down_only",
        adaptation_method="ff",
        lora_rank=None,
        lora_alpha=None,
        lora_dropout=None,
        random_seed=0,
    )
    rid = run_id_from_config(config)
    assert rid == "pythia-70m__gsm8k__ctx512__mlp-wdown__ff__seed0__lr0p00001__ws0"


def test_run_id_ff_model_without_slash():
    """Base model id without slash uses id as-is for base component."""
    config = RunConfig(
        base_model_id="pythia-70m",
        fine_tuning_dataset_id="openai/gsm8k",
        dataset_split_name_train="train",
        dataset_split_name_validation="validation",
        context_length_tokens=512,
        trainable_parameter_policy="mlp_w_down_only",
        adaptation_method="ff",
        lora_rank=None,
        lora_alpha=None,
        lora_dropout=None,
        random_seed=1,
    )
    rid = run_id_from_config(config)
    assert rid == "pythia-70m__gsm8k__ctx512__mlp-wdown__ff__seed1__lr0p00001__ws0"


# --- Tests for LoRA config ---


def test_run_id_warmup_cosine_adds_sched_suffix():
    """warmup_cosine appends __schedcosT{total}m{min_ratio} before penalty suffix."""
    config = RunConfig(
        base_model_id="EleutherAI/pythia-70m",
        fine_tuning_dataset_id="openai/gsm8k",
        dataset_split_name_train="train",
        dataset_split_name_validation="validation",
        context_length_tokens=512,
        trainable_parameter_policy="mlp_w_down_only",
        adaptation_method="lora",
        lora_rank=16,
        lora_alpha=32.0,
        lora_dropout=0.0,
        random_seed=2,
        lr_schedule_type="warmup_cosine",
        lr_schedule_total_optimizer_steps=100,
        lr_min_ratio=0.1,
    )
    rid = run_id_from_config(config)
    # Suffix is last when rank_penalty_type is none (no trailing __ after sched slug).
    assert rid.endswith("__schedcosT100m0p1")
    assert rid.startswith("pythia-70m__gsm8k__ctx512__mlp-wdown__lora_r16_a32__seed2__")


def test_run_id_lora_includes_rank_and_alpha():
    """LoRA config yields lora_r{rank}_a{alpha} in method component."""
    config = RunConfig(
        base_model_id="EleutherAI/pythia-70m",
        fine_tuning_dataset_id="openai/gsm8k",
        dataset_split_name_train="train",
        dataset_split_name_validation="validation",
        context_length_tokens=512,
        trainable_parameter_policy="mlp_w_down_only",
        adaptation_method="lora",
        lora_rank=16,
        lora_alpha=32.0,
        lora_dropout=0.0,
        random_seed=2,
    )
    rid = run_id_from_config(config)
    assert (
        rid
        == "pythia-70m__gsm8k__ctx512__mlp-wdown__lora_r16_a32__seed2__lr0p00001__ws0"
    )


def test_run_id_dataset_hyphens_to_underscores():
    """Dataset id hyphens become underscores in run id; truncated to 20 chars."""
    config = RunConfig(
        base_model_id="EleutherAI/pythia-70m",
        fine_tuning_dataset_id="wmt/wmt19:fr-de",
        dataset_split_name_train="train",
        dataset_split_name_validation="validation",
        context_length_tokens=256,
        trainable_parameter_policy="mlp_w_down_only",
        adaptation_method="ff",
        lora_rank=None,
        lora_alpha=None,
        lora_dropout=None,
        random_seed=0,
    )
    rid = run_id_from_config(config)
    assert "wmt19:fr_de" in rid  # last path component with hyphens normalized
    assert rid.endswith("__ctx256__mlp-wdown__ff__seed0__lr0p00001__ws0")


# --- Tests for uniqueness ---


def test_run_id_unique_per_config_tuple():
    """Different (model, dataset, method, rank, seed) yield different run ids."""
    base = {
        "fine_tuning_dataset_id": "openai/gsm8k",
        "dataset_split_name_train": "train",
        "dataset_split_name_validation": "validation",
        "context_length_tokens": 512,
        "trainable_parameter_policy": "mlp_w_down_only",
    }
    rids = set()
    for model in ["EleutherAI/pythia-70m", "EleutherAI/pythia-160m"]:
        for method, lora_rank, lora_alpha, lora_dropout in [
            ("ff", None, None, None),
            ("lora", 4, 32.0, 0.0),
        ]:
            config = RunConfig(
                base_model_id=model,
                adaptation_method=method,
                lora_rank=lora_rank,
                lora_alpha=lora_alpha,
                lora_dropout=lora_dropout,
                random_seed=0,
                **base,
            )
            rid = run_id_from_config(config)
            assert rid not in rids, f"Duplicate run id: {rid}"
            rids.add(rid)


def test_run_id_different_policy_yields_different_id():
    """Same config with different trainable_parameter_policy yields different run ids."""
    base = {
        "base_model_id": "EleutherAI/pythia-70m",
        "fine_tuning_dataset_id": "openai/gsm8k",
        "dataset_split_name_train": "train",
        "dataset_split_name_validation": "validation",
        "context_length_tokens": 512,
        "adaptation_method": "ff",
        "lora_rank": None,
        "lora_alpha": None,
        "lora_dropout": None,
        "random_seed": 0,
    }
    rids = set()
    for policy in ["mlp_w_down_only", "mlp_w_up_and_w_down", "mlp_w_down_and_norms"]:
        config = RunConfig(trainable_parameter_policy=policy, **base)
        rid = run_id_from_config(config)
        assert rid not in rids, f"Duplicate run id for policy {policy}: {rid}"
        rids.add(rid)
    assert any("__mlp-wdown__ff__" in r for r in rids)
    assert any("__mlp-wup-wdown__ff__" in r for r in rids)
    assert any("__mlp-wdown-norms__ff__" in r for r in rids)


def test_run_id_different_lora_alpha_yields_different_id():
    """Same LoRA config with different lora_alpha yields different run ids."""
    base = {
        "base_model_id": "EleutherAI/pythia-70m",
        "fine_tuning_dataset_id": "openai/gsm8k",
        "dataset_split_name_train": "train",
        "dataset_split_name_validation": "validation",
        "context_length_tokens": 512,
        "trainable_parameter_policy": "mlp_w_down_only",
        "adaptation_method": "lora",
        "lora_rank": 16,
        "lora_dropout": 0.0,
        "random_seed": 0,
    }
    rids = set()
    for alpha in (16.0, 32.0, 64.0):
        config = RunConfig(lora_alpha=alpha, **base)
        rid = run_id_from_config(config)
        assert rid not in rids, f"Duplicate run id for alpha {alpha}: {rid}"
        rids.add(rid)
    assert any("_a16__" in rid for rid in rids)
    assert any("_a32__" in rid for rid in rids)
    assert any("_a64__" in rid for rid in rids)


# --- Tests for LR and warmup in run_id ---


def test_run_id_includes_lr_and_warmup_suffix():
    """Run id includes __lr{lr}__ws{ws} suffix for unique identification."""
    config = RunConfig(
        base_model_id="EleutherAI/pythia-70m",
        fine_tuning_dataset_id="openai/gsm8k",
        dataset_split_name_train="train",
        dataset_split_name_validation="validation",
        context_length_tokens=512,
        trainable_parameter_policy="mlp_w_down_only",
        adaptation_method="ff",
        lora_rank=None,
        lora_alpha=None,
        lora_dropout=None,
        random_seed=0,
        learning_rate=1e-4,
        warmup_steps=100,
    )
    rid = run_id_from_config(config)
    assert "__lr0p0001__ws100" in rid
    assert rid.endswith("__lr0p0001__ws100")


def test_run_id_different_lr_warmup_yield_different_ids():
    """Same config with different LR or warmup yields different run ids."""
    base = {
        "base_model_id": "EleutherAI/pythia-70m",
        "fine_tuning_dataset_id": "openai/gsm8k",
        "dataset_split_name_train": "train",
        "dataset_split_name_validation": "validation",
        "context_length_tokens": 512,
        "trainable_parameter_policy": "mlp_w_down_only",
        "adaptation_method": "lora",
        "lora_rank": 16,
        "lora_alpha": 32.0,
        "lora_dropout": 0.0,
        "random_seed": 0,
    }
    rids = set()
    for lr, ws in [(1e-4, 0), (1e-4, 100), (3e-4, 0)]:
        config = RunConfig(learning_rate=lr, warmup_steps=ws, **base)
        rid = run_id_from_config(config)
        assert rid not in rids, f"Duplicate run id for lr={lr} ws={ws}: {rid}"
        rids.add(rid)


# --- Tests for rank penalty in run_id ---


def test_run_id_lora_with_rank_penalty_includes_suffix():
    """LoRA config with rank_penalty_type != none gets __pen-<type>_w<weight> in run id."""
    config = RunConfig(
        base_model_id="EleutherAI/pythia-70m",
        fine_tuning_dataset_id="openai/gsm8k",
        dataset_split_name_train="train",
        dataset_split_name_validation="validation",
        context_length_tokens=512,
        trainable_parameter_policy="mlp_w_down_only",
        adaptation_method="lora",
        lora_rank=16,
        lora_alpha=32.0,
        lora_dropout=0.0,
        random_seed=0,
        rank_penalty_type="entropy",
        rank_penalty_weight=0.01,
    )
    rid = run_id_from_config(config)
    assert rid.endswith("__pen-ent_w0p01")
    assert (
        "pythia-70m__gsm8k__ctx512__mlp-wdown__lora_r16_a32__seed0__lr0p00001__ws0"
        in rid
    )


def test_run_id_rank_penalty_warmup_inserts_ramp_before_pen_suffix():
    """rank_penalty_warmup_steps > 0 adds __ramp<lin|cos>W<n> immediately before __pen-."""
    config_lin = RunConfig(
        base_model_id="EleutherAI/pythia-70m",
        fine_tuning_dataset_id="openai/gsm8k",
        dataset_split_name_train="train",
        dataset_split_name_validation="validation",
        context_length_tokens=512,
        trainable_parameter_policy="mlp_w_down_only",
        adaptation_method="lora",
        lora_rank=16,
        lora_alpha=32.0,
        lora_dropout=0.0,
        random_seed=0,
        rank_penalty_type="entropy",
        rank_penalty_weight=0.01,
        rank_penalty_warmup_steps=50,
        rank_penalty_schedule_type="linear",
    )
    rid_lin = run_id_from_config(config_lin)
    assert "__ramplinW50__pen-ent_w0p01" in rid_lin
    config_cos = RunConfig(
        base_model_id="EleutherAI/pythia-70m",
        fine_tuning_dataset_id="openai/gsm8k",
        dataset_split_name_train="train",
        dataset_split_name_validation="validation",
        context_length_tokens=512,
        trainable_parameter_policy="mlp_w_down_only",
        adaptation_method="lora",
        lora_rank=16,
        lora_alpha=32.0,
        lora_dropout=0.0,
        random_seed=0,
        rank_penalty_type="entropy",
        rank_penalty_weight=0.01,
        rank_penalty_warmup_steps=50,
        rank_penalty_schedule_type="cosine",
    )
    rid_cos = run_id_from_config(config_cos)
    assert "__rampcosW50__pen-ent_w0p01" in rid_cos


def test_run_id_rank_penalty_late_start_includes_start_step_in_ramp_suffix():
    """Late-start ramps include S{start} in the ramp suffix (before __pen-)."""
    config = RunConfig(
        base_model_id="EleutherAI/pythia-70m",
        fine_tuning_dataset_id="openai/gsm8k",
        dataset_split_name_train="train",
        dataset_split_name_validation="validation",
        context_length_tokens=512,
        trainable_parameter_policy="mlp_w_down_only",
        adaptation_method="lora",
        lora_rank=16,
        lora_alpha=32.0,
        lora_dropout=0.0,
        random_seed=0,
        rank_penalty_type="entropy",
        rank_penalty_weight=0.01,
        rank_penalty_warmup_steps=50,
        rank_penalty_schedule_type="linear",
        rank_penalty_start_step=200,
    )
    rid = run_id_from_config(config)
    assert "__ramplinS200W50__pen-ent_w0p01" in rid


def test_run_id_rank_penalty_endgame_boost_includes_w0_in_ramp_suffix():
    """Endgame boosts include w0<...> in ramp suffix to prevent collisions."""
    config = RunConfig(
        base_model_id="EleutherAI/pythia-70m",
        fine_tuning_dataset_id="openai/gsm8k",
        dataset_split_name_train="train",
        dataset_split_name_validation="validation",
        context_length_tokens=512,
        trainable_parameter_policy="mlp_w_down_only",
        adaptation_method="lora",
        lora_rank=16,
        lora_alpha=32.0,
        lora_dropout=0.0,
        random_seed=0,
        rank_penalty_type="entropy",
        rank_penalty_weight=0.01,
        rank_penalty_warmup_steps=50,
        rank_penalty_schedule_type="cosine",
        rank_penalty_start_step=200,
        rank_penalty_initial_weight=0.001,
    )
    rid = run_id_from_config(config)
    assert "__rampcosS200W50w00p001__pen-ent_w0p01" in rid


def test_run_id_lora_without_penalty_no_suffix():
    """LoRA config with rank_penalty_type=none has no penalty suffix."""
    config = RunConfig(
        base_model_id="EleutherAI/pythia-70m",
        fine_tuning_dataset_id="openai/gsm8k",
        dataset_split_name_train="train",
        dataset_split_name_validation="validation",
        context_length_tokens=512,
        trainable_parameter_policy="mlp_w_down_only",
        adaptation_method="lora",
        lora_rank=16,
        lora_alpha=32.0,
        lora_dropout=0.0,
        random_seed=0,
        rank_penalty_type="none",
        rank_penalty_weight=0.0,
    )
    rid = run_id_from_config(config)
    assert (
        rid
        == "pythia-70m__gsm8k__ctx512__mlp-wdown__lora_r16_a32__seed0__lr0p00001__ws0"
    )
    assert "__pen-" not in rid
