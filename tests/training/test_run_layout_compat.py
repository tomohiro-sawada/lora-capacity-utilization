"""Tests for run_layout_compat: backward-compatible readers for run artifacts."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from training.run_layout_compat import (
    get_metrics_path,
    list_checkpoint_dirs,
    load_run_config,
)


# --- Tests for list_checkpoint_dirs (step checkpoints only) ---


def test_list_checkpoint_dirs_new_layout_step(tmp_path: Path) -> None:
    """New layout: checkpoints/step/000050/ yields (step_50, path)."""
    checkpoints = tmp_path / "checkpoints"
    step_dir = checkpoints / "step"
    step_dir.mkdir(parents=True)
    (step_dir / "000050").mkdir()

    result = list_checkpoint_dirs(tmp_path)
    assert len(result) == 1
    name, path = result[0]
    assert name == "step_50"
    assert path == step_dir / "000050"


def test_list_checkpoint_dirs_new_layout_iso_loss_dir_ignored(tmp_path: Path) -> None:
    """New layout: iso_loss/ subdir is no longer listed; only step/ is listed."""
    checkpoints = tmp_path / "checkpoints"
    iso_dir = checkpoints / "iso_loss"
    iso_dir.mkdir(parents=True)
    (iso_dir / "loss_2p5").mkdir()

    result = list_checkpoint_dirs(tmp_path)
    assert len(result) == 0


def test_list_checkpoint_dirs_new_layout_step_and_iso_loss(tmp_path: Path) -> None:
    """New layout: only step/ subdirs are listed, not iso_loss/."""
    checkpoints = tmp_path / "checkpoints"
    (checkpoints / "step" / "000010").mkdir(parents=True)
    (checkpoints / "iso_loss" / "loss_3p0000").mkdir(parents=True)

    result = list_checkpoint_dirs(tmp_path)
    names = [n for n, _ in result]
    assert names == ["step_10"]


# --- Tests for list_checkpoint_dirs (legacy layout) ---


def test_list_checkpoint_dirs_legacy_layout(tmp_path: Path) -> None:
    """Legacy layout: only step_* dirs are listed."""
    checkpoints = tmp_path / "checkpoints"
    checkpoints.mkdir()
    (checkpoints / "step_50").mkdir()
    (checkpoints / "iso_loss_2.5").mkdir()

    result = list_checkpoint_dirs(tmp_path)
    names = [n for n, _ in result]
    assert names == ["step_50"]


def test_list_checkpoint_dirs_new_layout_skips_non_checkpoint_subdirs(
    tmp_path: Path,
) -> None:
    """New layout: only step/ subdir is listed; other dirs ignored."""
    checkpoints = tmp_path / "checkpoints"
    (checkpoints / "step" / "000010").mkdir(parents=True)
    (checkpoints / "junk").mkdir(parents=True)

    result = list_checkpoint_dirs(tmp_path)
    names = [n for n, _ in result]
    assert names == ["step_10"]
    assert "junk" not in names


def test_list_checkpoint_dirs_legacy_skips_non_checkpoint_dirs(tmp_path: Path) -> None:
    """Legacy layout: non-step_* dirs are ignored."""
    checkpoints = tmp_path / "checkpoints"
    checkpoints.mkdir()
    (checkpoints / "step_50").mkdir()
    (checkpoints / "other_dir").mkdir()

    result = list_checkpoint_dirs(tmp_path)
    names = [n for n, _ in result]
    assert names == ["step_50"]


# --- Tests for get_metrics_path ---


def test_get_metrics_path_new_layout(tmp_path: Path) -> None:
    """New layout: metrics/train.jsonl exists -> return that."""
    (tmp_path / "metrics" / "train.jsonl").parent.mkdir(parents=True)
    (tmp_path / "metrics" / "train.jsonl").touch()

    result = get_metrics_path(tmp_path)
    assert result == tmp_path / "metrics" / "train.jsonl"


def test_get_metrics_path_legacy_layout(tmp_path: Path) -> None:
    """Legacy layout: no metrics/ dir -> return metrics.jsonl."""
    result = get_metrics_path(tmp_path)
    assert result == tmp_path / "metrics.jsonl"


# --- Tests for load_run_config ---


def test_load_run_config_new_layout(tmp_path: Path) -> None:
    """New layout: config/resolved.json is loaded."""
    (tmp_path / "config").mkdir()
    config_data = {"base_model_id": "test"}
    with (tmp_path / "config" / "resolved.json").open("w") as f:
        json.dump(config_data, f)

    result = load_run_config(tmp_path)
    assert result["base_model_id"] == "test"


def test_load_run_config_legacy_layout(tmp_path: Path) -> None:
    """Legacy layout: config.json is loaded when config/ does not exist."""
    config_data = {"base_model_id": "legacy"}
    with (tmp_path / "config.json").open("w") as f:
        json.dump(config_data, f)

    result = load_run_config(tmp_path)
    assert result["base_model_id"] == "legacy"


def test_load_run_config_not_found_raises(tmp_path: Path) -> None:
    """When neither layout exists, raises FileNotFoundError."""
    with pytest.raises(FileNotFoundError, match="Run config not found"):
        load_run_config(tmp_path)
