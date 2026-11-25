"""Integration: RunConfig.validate rejects unknown or malformed dataset ids early."""

from __future__ import annotations

import pytest

from training.run_config import RunConfig


def _minimal_ff_config(**overrides: object) -> RunConfig:
    kwargs: dict = {
        "base_model_id": "EleutherAI/pythia-14m",
        "fine_tuning_dataset_id": "openai/gsm8k",
        "dataset_split_name_train": "train",
        "dataset_split_name_validation": "validation",
        "context_length_tokens": 128,
        "trainable_parameter_policy": "mlp_w_down_only",
        "adaptation_method": "ff",
        "lora_rank": None,
        "lora_alpha": None,
        "lora_dropout": None,
    }
    kwargs.update(overrides)
    return RunConfig(**kwargs)


def test_validate_rejects_unknown_fine_tuning_dataset_id() -> None:
    cfg = _minimal_ff_config(fine_tuning_dataset_id="not/a/registered/dataset")
    with pytest.raises(ValueError, match="Unknown fine_tuning_dataset_id"):
        cfg.validate()


def test_validate_rejects_aya_language_typo() -> None:
    cfg = _minimal_ff_config(
        fine_tuning_dataset_id="CohereLabs/aya_dataset:Kurdishh",
    )
    with pytest.raises(ValueError, match="Unknown Aya language"):
        cfg.validate()


def test_validate_rejects_wmt19_unknown_subset() -> None:
    cfg = _minimal_ff_config(fine_tuning_dataset_id="wmt/wmt19:en-fr")
    with pytest.raises(ValueError, match="Unknown wmt/wmt19 subset"):
        cfg.validate()


def test_validate_rejects_malformed_mix_optional_segment() -> None:
    cfg = _minimal_ff_config(
        fine_tuning_dataset_id="mix:openai/gsm8k|wmt/wmt19:cs-en::notkeyvalue",
    )
    with pytest.raises(ValueError, match="key=value"):
        cfg.validate()


def test_validate_rejects_invalid_shuffle_buffer() -> None:
    cfg = _minimal_ff_config(
        fine_tuning_dataset_id=("mix:openai/gsm8k|wmt/wmt19:cs-en::shuffle_buffer=-1"),
    )
    with pytest.raises(ValueError, match="shuffle_buffer"):
        cfg.validate()


def test_validate_rejects_unknown_control_dataset_id() -> None:
    cfg = _minimal_ff_config(control_dataset_id="unknown/dataset")
    with pytest.raises(ValueError, match="Unknown fine_tuning_dataset_id"):
        cfg.validate()
