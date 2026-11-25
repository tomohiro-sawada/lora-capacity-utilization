"""Structural validation for ``fine_tuning_dataset_id`` (no HF loads)."""

from __future__ import annotations

import pytest

from data.dataset_id_validation import validate_fine_tuning_dataset_id


def test_validate_mix_canonical_three_domain_spec() -> None:
    validate_fine_tuning_dataset_id(
        "mix:openai/gsm8k|wmt/wmt19:cs-en|CohereLabs/aya_dataset:Hausa::"
        "weights=0.45,0.10,0.45::seed=0::shuffle_buffer=50000"
    )


def test_validate_mix_uniform_without_explicit_weights() -> None:
    validate_fine_tuning_dataset_id(
        "mix:openai/gsm8k|wmt/wmt19:cs-en|CohereLabs/aya_dataset:Hausa"
    )


def test_validate_mix_rejects_unknown_child() -> None:
    with pytest.raises(ValueError, match="Unknown fine_tuning_dataset_id"):
        validate_fine_tuning_dataset_id("mix:openai/gsm8k|not_a_real/dataset")


def test_validate_mix_rejects_bad_weights_count() -> None:
    with pytest.raises(ValueError, match="weights count"):
        validate_fine_tuning_dataset_id(
            "mix:openai/gsm8k|wmt/wmt19:cs-en::weights=0.5,0.3,0.2"
        )
