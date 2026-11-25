"""Tests for cached 1-epoch token budget (key stability, cache hit)."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from unittest.mock import patch

import pytest
from torch.utils.data import DataLoader

from data.causal_lm_block_dataset import CausalLmBlockDataset
from data.document_packing import DocumentBlockBuilder
from data.document_source import DatasetDocumentSource
from training.epoch_token_budget_cache import (
    build_cache_key,
    get_or_compute_epoch_token_budget,
    load_cached_budget,
    save_cached_budget,
)
from training.run_config import RunConfig
from training.trainer import _collate_blocks


class _InMemoryDocumentSource(DatasetDocumentSource):
    """Minimal document source for cache tests."""

    def __init__(self, documents: list[str]) -> None:
        self._documents = documents

    @property
    def dataset_id(self) -> str:
        return "test"

    @property
    def template_version(self) -> str:
        return "v1"

    def iter_serialized_documents(self, split_name: str) -> Iterator[str]:
        del split_name
        yield from self._documents

    def get_document_stratum(self, example: dict) -> None:
        del example
        return None


def _make_train_loader(source_docs: list[str], tokenizer, batch_size: int = 2):
    source = _InMemoryDocumentSource(source_docs)
    builder = DocumentBlockBuilder(
        tokenizer=tokenizer,
        context_length_tokens=4,
        append_eos_to_each_document=True,
        pack_documents_into_blocks=False,
    )
    dataset = CausalLmBlockDataset(source, builder, split_name="train")
    return DataLoader(
        dataset,
        batch_size=batch_size,
        collate_fn=_collate_blocks,
    )


def _minimal_config() -> RunConfig:
    return RunConfig(
        base_model_id="test",
        fine_tuning_dataset_id="openai/gsm8k",
        dataset_split_name_train="train",
        dataset_split_name_validation="validation",
        context_length_tokens=4,
        batch_padding="fixed",
        supervision_mode="full",
        trainable_parameter_policy="mlp_w_down_only",
        adaptation_method="ff",
        lora_rank=None,
        lora_alpha=None,
        lora_dropout=None,
        pack_documents_into_blocks=False,
    )


def test_build_cache_key_differs_between_supervision_modes(fake_tokenizer_for_neox):
    """Epoch budget cache must distinguish assistant-only vs full loss."""
    cfg_full = _minimal_config()
    cfg_full.validate()
    cfg_asst = _minimal_config()
    cfg_asst.supervision_mode = "assistant_only"
    cfg_asst.validate()
    with patch(
        "training.epoch_token_budget_cache._document_source_for_dataset_id"
    ) as mock_source:
        mock_source.return_value.template_version = "v1"
        k_full = build_cache_key(cfg_full, fake_tokenizer_for_neox, None)
        k_asst = build_cache_key(cfg_asst, fake_tokenizer_for_neox, None)
    assert k_full != k_asst


@pytest.mark.parametrize(
    ("field", "value"),
    [("max_train_documents", 100), ("train_dataset_fraction", 0.5), ("random_seed", 7)],
)
def test_build_cache_key_covers_what_bounds_or_orders_the_train_stream(
    fake_tokenizer_for_neox, field, value
):
    """A capped, thinned or reseeded stream has a different one-epoch token count."""
    base = _minimal_config()
    base.validate()
    changed = _minimal_config()
    setattr(changed, field, value)
    changed.validate()
    with patch(
        "training.epoch_token_budget_cache._document_source_for_dataset_id"
    ) as mock_source:
        mock_source.return_value.template_version = "v1"
        assert build_cache_key(base, fake_tokenizer_for_neox, None) != build_cache_key(
            changed, fake_tokenizer_for_neox, None
        )


def test_build_cache_key_stable_for_fixed_config_and_tokenizer(
    fake_tokenizer_for_neox,
):
    """Same config and tokenizer produce the same cache key."""
    config = _minimal_config()
    config.validate()
    with patch(
        "training.epoch_token_budget_cache._document_source_for_dataset_id"
    ) as mock_source:
        mock_source.return_value.template_version = "v1"
        key1 = build_cache_key(config, fake_tokenizer_for_neox, None)
        key2 = build_cache_key(config, fake_tokenizer_for_neox, None)
    assert key1 == key2
    assert len(key1) == 16


def test_get_or_compute_cache_hit_returns_same_value_as_fresh_dry_pass(
    fake_tokenizer_for_neox,
    tmp_path: Path,
):
    """First call computes and caches; second call returns cached value (cache hit)."""
    config = _minimal_config()
    config.validate()
    with patch(
        "training.epoch_token_budget_cache._document_source_for_dataset_id"
    ) as mock_source:
        mock_source.return_value.template_version = "v1"
        train_loader1 = _make_train_loader(["ab", "cd"], fake_tokenizer_for_neox)
        budget1, hit1, key1 = get_or_compute_epoch_token_budget(
            tmp_path,
            config,
            fake_tokenizer_for_neox,
            train_loader1,
            cache_dir=None,
        )
    assert hit1 is False
    assert budget1 >= 1

    with patch(
        "training.epoch_token_budget_cache._document_source_for_dataset_id"
    ) as mock_source:
        mock_source.return_value.template_version = "v1"
        train_loader2 = _make_train_loader(["ab", "cd"], fake_tokenizer_for_neox)
        budget2, hit2, key2 = get_or_compute_epoch_token_budget(
            tmp_path,
            config,
            fake_tokenizer_for_neox,
            train_loader2,
            cache_dir=None,
        )
    assert hit2 is True
    assert budget2 == budget1
    assert key2 == key1


def test_load_cached_budget_and_save_cached_budget_roundtrip(tmp_path: Path):
    """Save then load returns the same budget."""
    save_cached_budget(tmp_path, "abc123", 42)
    loaded = load_cached_budget(tmp_path, "abc123")
    assert loaded == 42
    assert load_cached_budget(tmp_path, "nonexistent") is None


def test_build_cache_key_follows_the_content_of_a_local_training_file(
    fake_tokenizer_for_neox, tmp_path: Path
):
    """A regenerated file misses the cache; unchanged bytes still hit it."""

    def key_for(path: Path) -> str:
        config = _minimal_config()
        config.fine_tuning_dataset_id = f"local_jsonl:{path}"
        config.validate()
        with patch(
            "training.epoch_token_budget_cache._document_source_for_dataset_id"
        ) as mock_source:
            mock_source.return_value.template_version = "v1"
            return build_cache_key(config, fake_tokenizer_for_neox, None)

    train = tmp_path / "train.jsonl"
    train.write_text('{"text": "ab"}\n')
    one_row = key_for(train)
    train.write_text('{"text": "ab"}\n{"text": "cd"}\n')
    two_rows = key_for(train)

    assert one_row != two_rows
    assert key_for(train) == two_rows


def test_save_cached_budget_leaves_another_writers_temporary_file_alone(
    tmp_path: Path,
):
    """Two jobs finishing the same scan must not share one temporary name."""
    cache_dir = tmp_path / "cache" / "training" / "epoch_token_budget"
    cache_dir.mkdir(parents=True)
    in_flight = cache_dir / "abc123.json.tmp"
    in_flight.write_text("partial")

    save_cached_budget(tmp_path, "abc123", 42)

    assert in_flight.read_text() == "partial"
    assert load_cached_budget(tmp_path, "abc123") == 42
    assert sorted(p.name for p in cache_dir.iterdir()) == [
        "abc123.json",
        "abc123.json.tmp",
    ]


def test_get_or_compute_skips_dry_run_for_infinite_mix_prefix(
    fake_tokenizer_for_neox, tmp_path: Path
) -> None:
    """Unbounded mix: interleaves cannot be counted to exhaustion."""
    config = RunConfig(
        base_model_id="t",
        fine_tuning_dataset_id="mix:openai/gsm8k|wmt/wmt19:cs-en",
        dataset_split_name_train="train",
        dataset_split_name_validation="validation",
        context_length_tokens=4,
        trainable_parameter_policy="mlp_w_down_only",
        adaptation_method="ff",
    )
    config.validate()
    with patch("data.dataset_loader._document_source_for_dataset_id") as mock_source:
        mock_source.return_value.template_version = "v1"
        train_loader1 = _make_train_loader(["ab"], fake_tokenizer_for_neox)
        budget, hit, key = get_or_compute_epoch_token_budget(
            tmp_path,
            config,
            fake_tokenizer_for_neox,
            train_loader1,
            cache_dir=None,
        )
    assert budget is None
    assert hit is False
    assert key == "infinite_interleaved_train_stream"
