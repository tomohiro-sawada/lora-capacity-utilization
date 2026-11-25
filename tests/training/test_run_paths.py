"""Tests for run_paths: UID generation, path layout, and index mappings."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import pytest

from training.run_paths import (
    RunPaths,
    config_hash,
    generate_run_uid,
    index_by_config_hash_path,
    index_by_pretty_name_path,
    resolve_run_dir_from_index,
    write_config_hash_index,
    write_pretty_name_index,
    zero_pad_step,
)


class TestGenerateRunUid:
    def test_format_matches_timestamp_plus_suffix(self):
        """run_uid has format YYYYMMDDTHHMMSSZ_xxxxxxxx."""
        uid = generate_run_uid()
        pattern = r"^\d{8}T\d{6}Z_[a-z0-9]{8}$"
        assert re.match(pattern, uid), f"Unexpected format: {uid}"

    def test_uniqueness(self):
        """Two calls should produce different UIDs."""
        uid1 = generate_run_uid()
        uid2 = generate_run_uid()
        assert uid1 != uid2


class TestZeroPadStep:
    def test_default_width(self):
        assert zero_pad_step(50) == "000050"
        assert zero_pad_step(1) == "000001"
        assert zero_pad_step(123456) == "123456"

    def test_custom_width(self):
        assert zero_pad_step(50, width=4) == "0050"
        assert zero_pad_step(999, width=8) == "00000999"


class TestConfigHash:
    def test_deterministic(self):
        cfg = {"a": 1, "b": "x"}
        h1 = config_hash(cfg)
        h2 = config_hash(cfg)
        assert h1 == h2

    def test_order_independent(self):
        cfg1 = {"a": 1, "b": 2}
        cfg2 = {"b": 2, "a": 1}
        assert config_hash(cfg1) == config_hash(cfg2)

    def test_different_configs_differ(self):
        cfg1 = {"a": 1}
        cfg2 = {"a": 2}
        assert config_hash(cfg1) != config_hash(cfg2)

    def test_length(self):
        h = config_hash({"x": 123})
        assert len(h) == 16

    @staticmethod
    def _sha256_prefix(payload: dict) -> str:
        """The hashing formula, written out independently of ``config_hash``."""
        canonical = json.dumps(payload, sort_keys=True)
        return hashlib.sha256(canonical.encode()).hexdigest()[:16]

    def test_unpinned_hash_is_the_sorted_json_sha256_prefix(self):
        """Configs without input pins keep the hash they had before pins existed."""
        cfg = {"base_model_id": "org/model", "lora_rank": 4, "weight_decay": 0.01}
        expected = self._sha256_prefix(cfg)
        assert config_hash(cfg) == expected
        # Unset pins are identity-neutral, in either empty representation.
        unset = {**cfg, "base_model_revision": None, "dataset_revisions": None}
        assert config_hash(unset) == expected
        assert config_hash({**cfg, "dataset_revisions": {}}) == expected

    def test_explicit_pins_enter_the_hash(self):
        cfg = {"base_model_id": "org/model", "lora_rank": 4}
        model_pinned = {**cfg, "base_model_revision": "a" * 40}
        data_pinned = {**cfg, "dataset_revisions": {"org/data": "b" * 40}}
        assert config_hash(model_pinned) == self._sha256_prefix(model_pinned)
        assert config_hash(data_pinned) == self._sha256_prefix(data_pinned)
        assert len({config_hash(c) for c in (cfg, model_pinned, data_pinned)}) == 3
        # A set pin beside an unset one hashes without the unset field.
        mixed = {**model_pinned, "dataset_revisions": None}
        assert config_hash(mixed) == self._sha256_prefix(model_pinned)


class TestRunPaths:
    @pytest.fixture
    def paths(self, tmp_path: Path) -> RunPaths:
        return RunPaths(
            output_root=tmp_path / "artifacts" / "training",
            run_uid="20260201T120000Z_abc12345",
            pretty_name="pythia-70m__wikitext__seed0",
        )

    def test_run_dir(self, paths: RunPaths, tmp_path: Path):
        expected = (
            tmp_path / "artifacts" / "training" / "runs" / "20260201T120000Z_abc12345"
        )
        assert paths.run_dir == expected

    def test_subdirs(self, paths: RunPaths):
        assert paths.meta_dir == paths.run_dir / "meta"
        assert paths.config_dir == paths.run_dir / "config"
        assert paths.metrics_dir == paths.run_dir / "metrics"
        assert paths.checkpoints_dir == paths.run_dir / "checkpoints"
        assert paths.tokenizer_dir == paths.run_dir / "tokenizer"
        assert paths.external_dir == paths.run_dir / "external"
        assert paths.wandb_dir == paths.run_dir / "external" / "wandb"
        assert paths.logs_dir == paths.run_dir / "logs"

    def test_step_checkpoint_dir(self, paths: RunPaths):
        assert (
            paths.step_checkpoint_dir(50) == paths.checkpoints_dir / "step" / "000050"
        )
        assert (
            paths.step_checkpoint_dir(100) == paths.checkpoints_dir / "step" / "000100"
        )

    def test_mkdirs_creates_all(self, paths: RunPaths):
        paths.mkdirs()
        assert paths.meta_dir.is_dir()
        assert paths.config_dir.is_dir()
        assert paths.metrics_dir.is_dir()
        assert paths.checkpoints_dir.is_dir()
        assert (paths.checkpoints_dir / "step").is_dir()
        assert paths.tokenizer_dir.is_dir()
        assert paths.external_dir.is_dir()
        assert paths.logs_dir.is_dir()


class TestIndexMappings:
    def test_index_by_pretty_name_path(self, tmp_path: Path):
        path = index_by_pretty_name_path(tmp_path, "run_name__seed0")
        assert path == tmp_path / "index" / "by_pretty_name" / "run_name__seed0.json"

    def test_write_and_resolve_pretty_name_index(self, tmp_path: Path):
        run_dir = tmp_path / "runs" / "uid123"
        write_pretty_name_index(tmp_path, "my_run", "uid123", run_dir, status="success")
        resolved = resolve_run_dir_from_index(tmp_path, "my_run")
        assert resolved == run_dir

    def test_resolve_missing_returns_none(self, tmp_path: Path):
        resolved = resolve_run_dir_from_index(tmp_path, "nonexistent")
        assert resolved is None

    def test_write_config_hash_index(self, tmp_path: Path):
        write_config_hash_index(tmp_path, "abc123", "uid456", "pretty", "success")
        path = index_by_config_hash_path(tmp_path, "abc123")
        assert path.exists()
        with path.open() as f:
            data = json.load(f)
        assert data["config_hash"] == "abc123"
        assert data["run_uid"] == "uid456"
        assert data["status"] == "success"
