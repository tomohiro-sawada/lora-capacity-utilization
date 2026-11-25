"""Loader dtype contracts without external models, tensor execution, or downloads."""

from __future__ import annotations

from unittest.mock import Mock, sentinel

import pytest
import torch

from model import model_factory
from training.run_config import RunConfig


def _config(model_dtype=None, adaptation_method="ff") -> RunConfig:
    lora = adaptation_method == "lora"
    return RunConfig(
        base_model_id="Qwen/Qwen2.5-0.5B",
        fine_tuning_dataset_id="local_jsonl:test",
        dataset_split_name_train="train",
        dataset_split_name_validation="validation",
        context_length_tokens=16,
        trainable_parameter_policy="mlp_w_down_only",
        adaptation_method=adaptation_method,
        lora_rank=4 if lora else None,
        lora_alpha=8.0 if lora else None,
        lora_dropout=0.0 if lora else None,
        model_dtype=model_dtype,
    )


@pytest.fixture
def mocked_pretrained(monkeypatch):
    loader = Mock(return_value=sentinel.model)
    monkeypatch.setattr(model_factory.AutoModelForCausalLM, "from_pretrained", loader)
    monkeypatch.setattr(
        model_factory,
        "get_architecture_spec_for_model",
        Mock(return_value=sentinel.spec),
    )
    monkeypatch.setattr(
        model_factory, "get_trainable_parameter_policy", Mock(return_value=Mock())
    )
    monkeypatch.setattr(
        model_factory,
        "lora_target_modules_for_policy",
        Mock(return_value=["down_proj"]),
    )
    monkeypatch.setattr(model_factory, "_validate_lora_rank_against_targets", Mock())
    monkeypatch.setattr(model_factory, "apply_lora", Mock(return_value=sentinel.model))
    return loader


@pytest.mark.parametrize("adaptation_method", ["ff", "lora"])
@pytest.mark.parametrize(
    "model_dtype,expected_dtype",
    [
        (None, None),
        ("float32", torch.float32),
        ("float16", torch.float16),
        ("bfloat16", torch.bfloat16),
    ],
)
def test_build_model_forwards_config_dtype_to_hf(
    mocked_pretrained, adaptation_method, model_dtype, expected_dtype
):
    config = _config(model_dtype, adaptation_method)
    result = model_factory.build_model_for_run(config, device_map="cpu")
    assert result is sentinel.model
    kwargs = {"local_files_only": False, "device_map": "cpu"}
    if expected_dtype is not None:
        kwargs["dtype"] = expected_dtype
    mocked_pretrained.assert_called_once_with(config.base_model_id, **kwargs)
    assert config.model_dtype == model_dtype


@pytest.mark.parametrize(
    "dtype", [torch.float32, torch.float16, torch.bfloat16, torch.float64]
)
def test_build_model_preserves_explicit_dtype_with_unset_config(
    mocked_pretrained, dtype
):
    config = _config()
    model_factory.build_model_for_run(config, torch_dtype=dtype)
    mocked_pretrained.assert_called_once_with(
        config.base_model_id, local_files_only=False, device_map=None, dtype=dtype
    )
    assert config.model_dtype is None


@pytest.mark.parametrize(
    "model_dtype,dtype",
    [
        ("float32", torch.float32),
        ("float16", torch.float16),
        ("bfloat16", torch.bfloat16),
    ],
)
def test_build_model_accepts_matching_explicit_dtype(
    mocked_pretrained, model_dtype, dtype
):
    config = _config(model_dtype)
    model_factory.build_model_for_run(config, torch_dtype=dtype)
    mocked_pretrained.assert_called_once_with(
        config.base_model_id, local_files_only=False, device_map=None, dtype=dtype
    )


@pytest.mark.parametrize(
    "model_dtype,dtype",
    [
        ("float32", torch.float16),
        ("float32", torch.bfloat16),
        ("float16", torch.float32),
        ("float16", torch.bfloat16),
        ("bfloat16", torch.float32),
        ("bfloat16", torch.float16),
    ],
)
def test_build_model_rejects_dtype_conflict_before_loading(
    mocked_pretrained, model_dtype, dtype
):
    config = _config(model_dtype)
    with pytest.raises(
        ValueError, match="torch_dtype=.*conflicts with config.model_dtype"
    ):
        model_factory.build_model_for_run(config, torch_dtype=dtype)
    mocked_pretrained.assert_not_called()
    assert config.model_dtype == model_dtype


def test_build_model_rejects_invalid_dtype_before_loading(mocked_pretrained):
    with pytest.raises(ValueError, match="model_dtype must be"):
        model_factory.build_model_for_run(_config("auto"))
    mocked_pretrained.assert_not_called()


@pytest.mark.parametrize("dtype", [None, torch.float32, torch.float16, torch.bfloat16])
def test_create_causal_lm_preserves_torch_dtype_api(mocked_pretrained, dtype):
    result = model_factory.create_causal_lm(
        "local-test-model", torch_dtype=dtype, device_map="cpu", local_files_only=True
    )
    assert result is sentinel.model
    kwargs = {"local_files_only": True, "device_map": "cpu"}
    if dtype is not None:
        kwargs["dtype"] = dtype
    mocked_pretrained.assert_called_once_with("local-test-model", **kwargs)


def test_hub_model_loader_forwards_revision(mocked_pretrained):
    revision = "a" * 40
    model_factory.create_causal_lm("org/model", revision=revision)
    mocked_pretrained.assert_called_once_with(
        "org/model", revision=revision, local_files_only=False, device_map=None
    )
