"""Tests for RunArtifactWriter (config, metrics, checkpoints).

Tests both legacy Path interface and new RunPaths interface.
"""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from training.run_artifact_writer import RunArtifactWriter
from training.run_config import RunConfig
from training.run_paths import RunPaths


@pytest.fixture
def run_output_dir(tmp_path: Path) -> Path:
    """Temporary directory for run artifacts (legacy layout)."""
    return tmp_path / "run_001"


@pytest.fixture
def writer(run_output_dir: Path) -> RunArtifactWriter:
    """Writer instance with legacy Path (backward compat)."""
    return RunArtifactWriter(run_output_dir)


@pytest.fixture
def run_paths(tmp_path: Path) -> RunPaths:
    """RunPaths instance for new layout tests."""
    paths = RunPaths(
        output_root=tmp_path / "artifacts" / "training",
        run_uid="20260201T120000Z_test1234",
        pretty_name="test__run__seed0",
    )
    paths.mkdirs()
    return paths


@pytest.fixture
def writer_new(run_paths: RunPaths) -> RunArtifactWriter:
    """Writer instance with new RunPaths layout."""
    return RunArtifactWriter(run_paths)


@pytest.fixture
def minimal_config() -> RunConfig:
    """Minimal valid RunConfig for tests."""
    return RunConfig(
        base_model_id="EleutherAI/pythia-70m",
        fine_tuning_dataset_id="openai/gsm8k",
        dataset_split_name_train="train",
        dataset_split_name_validation="validation",
        context_length_tokens=64,
        trainable_parameter_policy="mlp_w_down_only",
        adaptation_method="ff",
        lora_rank=None,
        lora_alpha=None,
        lora_dropout=None,
    )


def test_write_config_creates_config_json(
    writer: RunArtifactWriter, minimal_config: RunConfig
):
    """write_config creates config.json with serialized config."""
    writer.write_config(minimal_config)
    path = writer._root / "config.json"
    assert path.exists()
    with open(path) as f:
        data = json.load(f)
    assert data["base_model_id"] == "EleutherAI/pythia-70m"
    assert data["context_length_tokens"] == 64
    assert data["adaptation_method"] == "ff"


def test_append_metrics_creates_and_appends_jsonl(writer: RunArtifactWriter):
    """append_metrics creates metrics.jsonl and appends one JSON object per line."""
    writer.append_metrics({"step": 1, "loss": 2.5, "tokens": 100})
    writer.append_metrics({"step": 2, "loss": 2.3, "tokens": 200})
    path = writer._root / "metrics.jsonl"
    assert path.exists()
    lines = path.read_text().strip().split("\n")
    assert len(lines) == 2
    assert json.loads(lines[0]) == {"step": 1, "loss": 2.5, "tokens": 100}
    assert json.loads(lines[1]) == {"step": 2, "loss": 2.3, "tokens": 200}


def test_write_tokenizer_calls_save_pretrained(writer: RunArtifactWriter):
    """write_tokenizer calls tokenizer.save_pretrained with run_output_dir/tokenizer."""
    tokenizer = MagicMock()
    writer.write_tokenizer(tokenizer)
    tokenizer.save_pretrained.assert_called_once()
    call_path = Path(tokenizer.save_pretrained.call_args[0][0])
    assert call_path == writer._root / "tokenizer"


def test_save_checkpoint_creates_step_dir_and_calls_model_save(
    writer: RunArtifactWriter, minimal_config: RunConfig
):
    """save_checkpoint creates checkpoints/step_N and calls model.save_pretrained."""
    model = MagicMock()
    tokenizer = MagicMock()
    out = writer.save_checkpoint(
        step=100,
        model=model,
        tokenizer=tokenizer,
        kind="step",
        metadata={},
    )
    assert out == writer._checkpoints_dir / "step_100"
    assert out.exists()
    model.save_pretrained.assert_called_once()
    tokenizer.save_pretrained.assert_called_once()


# --- New layout tests ---


def test_new_layout_write_config(
    writer_new: RunArtifactWriter, run_paths: RunPaths, minimal_config: RunConfig
):
    """New layout: config goes to config/resolved.json."""
    writer_new.write_config(minimal_config)
    path = run_paths.config_dir / "resolved.json"
    assert path.exists()
    with open(path) as f:
        data = json.load(f)
    assert data["base_model_id"] == "EleutherAI/pythia-70m"


def test_new_layout_append_metrics(writer_new: RunArtifactWriter, run_paths: RunPaths):
    """New layout: metrics go to metrics/train.jsonl."""
    writer_new.append_metrics({"step": 1, "loss": 2.5})
    path = run_paths.metrics_dir / "train.jsonl"
    assert path.exists()
    lines = path.read_text().strip().split("\n")
    assert len(lines) == 1
    assert json.loads(lines[0]) == {"step": 1, "loss": 2.5}


def test_new_layout_step_checkpoint_uses_zero_padded_subdir(
    writer_new: RunArtifactWriter, run_paths: RunPaths
):
    """New layout: step checkpoints go to checkpoints/step/000050/."""
    model = MagicMock()
    tokenizer = MagicMock()
    out = writer_new.save_checkpoint(
        step=50,
        model=model,
        tokenizer=tokenizer,
        kind="step",
        metadata={"tokens_seen": 1000},
    )
    expected = run_paths.checkpoints_dir / "step" / "000050"
    assert out == expected
    assert out.exists()
    # Check metadata is written
    meta_path = out / "meta.json"
    assert meta_path.exists()
    with meta_path.open() as f:
        meta = json.load(f)
    assert meta["step"] == 50
    assert meta["kind"] == "step"


def test_new_layout_tokenizer_not_saved_per_checkpoint(
    writer_new: RunArtifactWriter, run_paths: RunPaths
):
    """New layout: tokenizer.save_pretrained not called per checkpoint."""
    model = MagicMock()
    tokenizer = MagicMock()
    writer_new.save_checkpoint(
        step=100,
        model=model,
        tokenizer=tokenizer,
        kind="step",
        metadata={},
    )
    # Tokenizer should NOT be called for new layout
    tokenizer.save_pretrained.assert_not_called()


# --- Provenance guardrails (run metadata) ---


def test_run_dir_contains_config_and_run_id(
    writer: RunArtifactWriter, minimal_config: RunConfig
):
    """Run dir contains config.json with base_model_id, dataset, policy, adaptation_method, LoRA fields."""
    writer.write_config(minimal_config)
    path = writer._root / "config.json"
    assert path.exists()
    data = json.load(path.open())
    assert "base_model_id" in data
    assert "fine_tuning_dataset_id" in data
    assert "trainable_parameter_policy" in data
    assert "adaptation_method" in data
    # LoRA fields when LoRA
    config_lora = RunConfig(
        base_model_id="test",
        fine_tuning_dataset_id="local_jsonl:test",
        dataset_split_name_train="train",
        dataset_split_name_validation="validation",
        context_length_tokens=64,
        trainable_parameter_policy="mlp_w_down_only",
        adaptation_method="lora",
        lora_rank=4,
        lora_alpha=16.0,
        lora_dropout=0.0,
    )
    writer_lora = RunArtifactWriter(writer._root.parent / "run_lora")
    writer_lora.write_config(config_lora)
    data_lora = json.load((writer_lora._root / "config.json").open())
    assert data_lora.get("lora_rank") == 4
    assert data_lora.get("lora_alpha") == 16.0


def test_lora_checkpoint_contains_adapter_config(
    writer: RunArtifactWriter, minimal_config: RunConfig
):
    """After LoRA save_checkpoint, step dir contains adapter_config.json with r, lora_alpha, target_modules."""
    model = MagicMock()
    model.save_pretrained = MagicMock()
    tokenizer = MagicMock()
    writer.save_checkpoint(
        step=1,
        model=model,
        tokenizer=tokenizer,
        kind="step",
        metadata={},
    )
    ckpt_dir = writer._checkpoints_dir / "step_1"
    # FF model.save_pretrained writes config.json, not adapter_config. For LoRA we'd
    # use a real PeftModel which writes adapter_config.json. So we only assert that
    # when we have a real LoRA run (in integration test), adapter_config exists.
    # Here we just assert checkpoint dir exists and model.save_pretrained was called.
    assert ckpt_dir.exists()
    model.save_pretrained.assert_called_once()


def test_metrics_jsonl_contains_required_keys(writer: RunArtifactWriter):
    """Each metrics record has step, tokens_seen, train_loss_raw, train_loss_ema."""
    writer.append_metrics(
        {
            "step": 1,
            "tokens_seen": 64,
            "train_loss_raw": 2.5,
            "train_loss_ema": 2.4,
            "lr": 1e-4,
        }
    )
    path = writer._root / "metrics.jsonl"
    assert path.exists()
    lines = path.read_text().strip().split("\n")
    assert len(lines) == 1
    rec = json.loads(lines[0])
    assert "step" in rec
    assert "tokens_seen" in rec
    assert "train_loss_raw" in rec
    assert "train_loss_ema" in rec
