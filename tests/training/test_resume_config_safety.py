"""Resume must not change the scientific recipe stored under one run UID."""

from __future__ import annotations

import pytest

from training.resume_resolver import configs_compatible_for_resume
from training.run_config import RETIRED_FIELD_INERT_VALUES, RunConfig


def _config() -> dict:
    return RunConfig(
        base_model_id="test",
        fine_tuning_dataset_id="local_jsonl:train.jsonl",
        dataset_split_name_train="train",
        dataset_split_name_validation="validation",
        context_length_tokens=8,
        trainable_parameter_policy="mlp_w_down_only",
        adaptation_method="lora",
        lora_rank=4,
        lora_alpha=8.0,
        lora_dropout=0.0,
        rank_penalty_type="entropy",
        rank_penalty_weight=0.1,
        max_tokens_to_train=128,
        record_rank_metrics=True,
    ).to_dict()


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("rank_penalty_type", "renyi2_rank"),
        ("rank_penalty_weight", 1.0),
        ("rank_penalty_start_step", 10),
        ("rank_penalty_warmup_steps", 20),
        ("rank_penalty_initial_weight", 0.01),
        ("rank_penalty_reduction", "mean"),
        ("rank_penalty_eps", 1e-6),
        ("rank_penalty_geometry_type", "norm_gate"),
        ("supervision_mode", "full"),
        ("pack_documents_into_blocks", True),
        ("batch_padding", "dynamic"),
        ("dataset_split_name_train", "test"),
        ("dataset_split_name_validation", "test"),
        ("train_dataset_fraction", 0.5),
        ("max_train_documents", 10),
        ("weight_decay", 0.2),
        ("max_grad_norm", 1.0),
        ("lr_min_ratio", 0.1),
        ("max_tokens_to_train", 256),
        ("max_optimizer_steps", 10),
        ("max_epochs", 2),
        ("loss_ema_beta", 0.9),
        ("ood_eval_datasets", {"ref_wiki": "local_jsonl:other.jsonl"}),
        ("ood_max_batches", 1),
        ("eval_every_optimizer_steps", 50),
        ("rank_metric_every_optimizer_steps", 10),
    ],
)
def test_resume_rejects_recipe_and_measurement_changes(field, value):
    original = _config()
    ok, reasons = configs_compatible_for_resume(original, {**original, field: value})
    assert not ok
    assert reasons == [f"mismatch {field}: disk={original[field]!r} incoming={value!r}"]


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("checkpoint_every_optimizer_steps", 20),
        ("resume_checkpoint_every_optimizer_steps", 20),
        ("ff_rank_metric_svd_device", "cpu"),
    ],
)
def test_resume_allows_only_documented_operational_changes(field, value):
    original = _config()
    assert configs_compatible_for_resume(original, {**original, field: value}) == (
        True,
        [],
    )


def test_resume_normalizes_legacy_defaults_without_mutating_inputs():
    requested = _config()
    original = {**requested, **RETIRED_FIELD_INERT_VALUES}
    original.pop("model_dtype")
    original.pop("rank_penalty_geometry_type")
    before = original.copy()
    assert configs_compatible_for_resume(original, requested) == (True, [])
    assert original == before


@pytest.mark.parametrize(
    "field", ["rank_penalty_wieght", "dpo_beta", "spectral_bound_delta", "tinylora_u"]
)
def test_resume_does_not_discard_unsupported_settings(field):
    requested = _config()
    ok, reasons = configs_compatible_for_resume({**requested, field: 999}, requested)
    assert not ok
    assert "invalid on-disk config" in reasons[0]


@pytest.mark.parametrize(
    ("field", "first", "second"),
    [
        ("base_model_revision", "a" * 40, "b" * 40),
        ("dataset_revisions", {"openai/gsm8k": "a" * 40}, {"openai/gsm8k": "b" * 40}),
    ],
)
def test_resume_requires_identical_input_pins(field, first, second):
    unpinned = {**_config(), "fine_tuning_dataset_id": "openai/gsm8k"}
    legacy = {
        field: value
        for field, value in unpinned.items()
        if field not in {"base_model_revision", "dataset_revisions"}
    }
    pinned = {**unpinned, field: first}
    for before, after in [
        (legacy, pinned),
        (pinned, legacy),
        (pinned, {**pinned, field: second}),
    ]:
        ok, reasons = configs_compatible_for_resume(before, after)
        assert not ok
        assert len(reasons) == 1 and reasons[0].startswith(f"mismatch {field}:")
    assert configs_compatible_for_resume(pinned, pinned) == (True, [])
    assert configs_compatible_for_resume(
        legacy, {**unpinned, "dataset_revisions": {}}
    ) == (
        True,
        [],
    )
