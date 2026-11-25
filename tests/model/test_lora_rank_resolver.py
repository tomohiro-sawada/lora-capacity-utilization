"""Tests for the single-run LoRA rank CLI override."""

from __future__ import annotations

from unittest.mock import patch

import pytest

from model.lora_rank_resolver import resolve_single_lora_rank_cli_value


@pytest.mark.parametrize(
    ("value", "expected"),
    [(" 8 ", 8), ("max", 64), ("max_rank", 64), ("MAX_RANKS", 64)],
)
def test_resolve_single_lora_rank_cli_value(value: str, expected: int) -> None:
    with patch(
        "model.model_factory.infer_max_feasible_lora_rank_for_trainable_parameter_policy",
        return_value=64,
    ) as infer:
        assert (
            resolve_single_lora_rank_cli_value(
                base_model_id="dummy/model",
                value=value,
                trainable_parameter_policy="mlp_w_down_only",
                local_files_only=True,
                revision="a" * 40,
            )
            == expected
        )
    infer.assert_called_once_with(
        base_model_id="dummy/model",
        trainable_parameter_policy="mlp_w_down_only",
        local_files_only=True,
        revision="a" * 40,
    )


@pytest.mark.parametrize(
    ("value", "error"),
    [
        ("4,8", "no commas"),
        (" ", "empty"),
        ("999", "exceeds max feasible rank"),
        ("not_a_number", "Invalid LoRA rank token"),
        ("0", "must be >= 1"),
    ],
)
def test_resolve_single_lora_rank_cli_value_rejects_invalid_rank(
    value: str, error: str
) -> None:
    with patch(
        "model.model_factory.infer_max_feasible_lora_rank_for_trainable_parameter_policy",
        return_value=64,
    ):
        with pytest.raises(ValueError, match=error):
            resolve_single_lora_rank_cli_value(
                base_model_id="dummy/model",
                value=value,
                trainable_parameter_policy="mlp_w_down_only",
            )
