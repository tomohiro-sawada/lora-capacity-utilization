"""Tests for dataset loader (source selection and create_block_dataset_for_run)."""

from __future__ import annotations

from collections.abc import Iterator
from itertools import islice
from pathlib import Path

import pytest

from data.causal_lm_block_dataset import CausalLmBlockDataset
from data.causal_lm_segment_block_dataset import CausalLmSegmentBlockDataset
from data.dataset_loader import (
    _document_source_for_dataset_id,
    create_block_dataset_for_dataset_id,
    create_block_dataset_for_run,
    is_infinite_epoch_budget_train_stream,
)
from data.document_packing import DocumentBlockBuilder
from training.run_config import RunConfig

from tests.data.conftest import _make_fake_tokenizer


class InMemoryDocumentSource:
    """Minimal document source for tests: yields from a list."""

    def __init__(self, documents: list[str], dataset_id: str = "test") -> None:
        self._documents = documents
        self._dataset_id = dataset_id

    @property
    def dataset_id(self) -> str:
        return self._dataset_id

    @property
    def template_version(self) -> str:
        return "v1"

    def iter_serialized_documents(self, split_name: str) -> Iterator[str]:
        del split_name
        yield from self._documents

    def get_document_stratum(self, example: dict) -> None:
        del example
        return None


# --- Tests for _document_source_for_dataset_id ---


def test_document_source_for_gsm8k_returns_gsm8k_source():
    source = _document_source_for_dataset_id("openai/gsm8k")
    assert source.dataset_id == "openai/gsm8k"


def test_document_source_for_wmt19_subset_returns_wmt_source():
    source = _document_source_for_dataset_id("wmt/wmt19:cs-en")
    assert source.dataset_id == "wmt/wmt19:cs-en"


def test_document_source_for_aya_language_returns_aya_source():
    source = _document_source_for_dataset_id("CohereLabs/aya_dataset:Hausa")
    assert source.dataset_id == "CohereLabs/aya_dataset:Hausa"


def test_document_source_for_unknown_id_raises():
    with pytest.raises(ValueError, match="Unknown fine_tuning_dataset_id"):
        _document_source_for_dataset_id("unknown/dataset")


def _minimal_run_config_for_mix(dataset_id: str, **kwargs) -> RunConfig:
    return RunConfig(
        base_model_id="t",
        fine_tuning_dataset_id=dataset_id,
        dataset_split_name_train="train",
        dataset_split_name_validation="validation",
        context_length_tokens=8,
        trainable_parameter_policy="mlp_w_down_only",
        adaptation_method="ff",
        random_seed=0,
        **kwargs,
    )


def test_is_infinite_epoch_budget_true_for_unbounded_mix() -> None:
    c = _minimal_run_config_for_mix("mix:openai/gsm8k|wmt/wmt19:cs-en::weights=0.5,0.5")
    c.validate()
    assert is_infinite_epoch_budget_train_stream(c) is True


def test_is_infinite_epoch_budget_false_for_mix_with_document_cap() -> None:
    config = _minimal_run_config_for_mix(
        "mix:openai/gsm8k|wmt/wmt19:cs-en",
        max_train_documents=1000,
    )
    config.validate()
    assert is_infinite_epoch_budget_train_stream(config) is False


def test_is_infinite_epoch_budget_true_for_mix_with_train_fraction() -> None:
    """A fraction thins a mixture without bounding it; only a document cap does."""
    c = _minimal_run_config_for_mix(
        "mix:openai/gsm8k|wmt/wmt19:cs-en",
        train_dataset_fraction=0.1,
    )
    c.validate()
    assert is_infinite_epoch_budget_train_stream(c) is True


def test_fraction_of_a_recycling_mixture_never_ends() -> None:
    """The reason for the rule above, shown on the wrappers themselves.

    The fraction keeps every k-th document of a stream that recycles its
    exhausted children, so three source documents still yield without end.
    """
    from data.document_source_wrappers import (
        FractionalDocumentSource,
        InterleavingDocumentSource,
    )

    mixture = InterleavingDocumentSource(
        [
            InMemoryDocumentSource(["a", "b"], dataset_id="first"),
            InMemoryDocumentSource(["c"], dataset_id="second"),
        ],
        seed=0,
    )
    thinned = FractionalDocumentSource(mixture, 0.5)

    assert len(list(islice(thinned.iter_serialized_documents("train"), 50))) == 50


def test_document_source_for_local_messages_jsonl_returns_source(tmp_path):
    p = tmp_path / "m.jsonl"
    p.write_text("", encoding="utf-8")
    src = _document_source_for_dataset_id(f"local_messages_jsonl:{p.as_posix()}")
    assert "local_messages_jsonl" in src.dataset_id


# --- Tests for create_block_dataset_for_run (no HF) ---


def test_create_block_dataset_for_run_returns_iterable_dataset():
    """Default supervision_mode is assistant_only -> CausalLmSegmentBlockDataset."""
    config = RunConfig(
        base_model_id="gpt2",
        fine_tuning_dataset_id="openai/gsm8k",
        dataset_split_name_train="train",
        dataset_split_name_validation="validation",
        context_length_tokens=8,
        trainable_parameter_policy="mlp_w_down_only",
        adaptation_method="ff",
    )
    tokenizer = _make_fake_tokenizer(pad_token_id=0, eos_token_id=1, token_offset=10)
    dataset = create_block_dataset_for_run(config, tokenizer)
    assert isinstance(dataset, CausalLmSegmentBlockDataset)
    # Iterating would load GSM8K; type check is sufficient here.


def test_create_block_dataset_for_run_full_mode_uses_block_dataset():
    """supervision_mode=full uses DocumentBlockBuilder path."""
    config = RunConfig(
        base_model_id="gpt2",
        fine_tuning_dataset_id="openai/gsm8k",
        dataset_split_name_train="train",
        dataset_split_name_validation="validation",
        context_length_tokens=8,
        supervision_mode="full",
        trainable_parameter_policy="mlp_w_down_only",
        adaptation_method="ff",
    )
    tokenizer = _make_fake_tokenizer(pad_token_id=0, eos_token_id=1, token_offset=10)
    dataset = create_block_dataset_for_run(config, tokenizer)
    assert isinstance(dataset, CausalLmBlockDataset)


def test_create_block_dataset_for_dataset_id_full_mode(tmp_path: Path) -> None:
    """Explicit supervision_mode=full yields CausalLmBlockDataset."""
    p = (tmp_path / "t.jsonl").resolve()
    p.write_text('{"text": "ab"}\n', encoding="utf-8")
    dataset_id = f"local_jsonl:{p.as_posix()}"
    tokenizer = _make_fake_tokenizer(pad_token_id=0, eos_token_id=1, token_offset=10)
    ds = create_block_dataset_for_dataset_id(
        dataset_id=dataset_id,
        split_name="train",
        context_length_tokens=8,
        pack_documents_into_blocks=False,
        tokenizer=tokenizer,
        pad_to_context_length=True,
        supervision_mode="full",
    )
    assert isinstance(ds, CausalLmBlockDataset)


def test_causal_lm_block_dataset_yields_blocks_from_in_memory_source():
    """Full chain: in-memory source -> block builder -> dataset yields expected keys."""
    tokenizer = _make_fake_tokenizer(pad_token_id=0, eos_token_id=1, token_offset=10)
    source = InMemoryDocumentSource(["hello", "world"])
    builder = DocumentBlockBuilder(
        tokenizer=tokenizer,
        context_length_tokens=5,
        append_eos_to_each_document=True,
        pack_documents_into_blocks=False,
    )
    dataset = CausalLmBlockDataset(source, builder, split_name="train")
    blocks = list(dataset)
    assert len(blocks) >= 1
    for block in blocks:
        assert "input_ids" in block
        assert "attention_mask" in block
        assert "labels" in block
        assert len(block["input_ids"]) == 5


def test_create_block_dataset_for_run_applies_fraction_on_train_split(monkeypatch):
    """Train split applies deterministic fractional wrapper when configured."""
    tokenizer = _make_fake_tokenizer(pad_token_id=0, eos_token_id=1, token_offset=10)
    # Id must pass RunConfig.validate(); HF/local load is replaced by monkeypatch below.
    fine_tuning_dataset_id = "openai/gsm8k"
    config = RunConfig(
        base_model_id="gpt2",
        fine_tuning_dataset_id=fine_tuning_dataset_id,
        dataset_split_name_train="train",
        dataset_split_name_validation="validation",
        context_length_tokens=8,
        trainable_parameter_policy="mlp_w_down_only",
        adaptation_method="ff",
        train_dataset_fraction=0.5,
    )
    base_source = InMemoryDocumentSource(
        documents=["a", "b", "c", "d", "e", "f"],
        dataset_id=fine_tuning_dataset_id,
    )
    monkeypatch.setattr(
        "data.dataset_loader._document_source_for_dataset_id",
        lambda dataset_id,
        cache_dir=None,
        default_mix_interleave_seed=None,
        dataset_revisions=None: base_source,
    )

    train_dataset = create_block_dataset_for_run(
        config, tokenizer, split_name=config.dataset_split_name_train
    )
    train_blocks = list(train_dataset)
    assert len(train_blocks) == 3

    val_dataset = create_block_dataset_for_run(
        config, tokenizer, split_name=config.dataset_split_name_validation
    )
    val_blocks = list(val_dataset)
    assert len(val_blocks) == 6


@pytest.mark.parametrize("revisions", [{"openai/gsm8k": "a" * 40}, None])
def test_create_block_dataset_for_run_forwards_configured_revisions(
    monkeypatch, revisions
):
    """The pins set in RunConfig reach document-source selection for every split."""
    tokenizer = _make_fake_tokenizer(pad_token_id=0, eos_token_id=1, token_offset=10)
    config = RunConfig(
        base_model_id="gpt2",
        fine_tuning_dataset_id="openai/gsm8k",
        dataset_split_name_train="train",
        dataset_split_name_validation="validation",
        context_length_tokens=8,
        trainable_parameter_policy="mlp_w_down_only",
        adaptation_method="ff",
        dataset_revisions=revisions,
    )
    seen = []

    def select(
        dataset_id,
        cache_dir=None,
        default_mix_interleave_seed=None,
        dataset_revisions=None,
    ):
        seen.append((dataset_id, dataset_revisions))
        return InMemoryDocumentSource(documents=["a", "b"], dataset_id=dataset_id)

    monkeypatch.setattr("data.dataset_loader._document_source_for_dataset_id", select)
    for split in (
        config.dataset_split_name_train,
        config.dataset_split_name_validation,
    ):
        create_block_dataset_for_run(config, tokenizer, split_name=split)

    assert seen == [("openai/gsm8k", revisions)] * 2


@pytest.mark.parametrize(
    ("options", "mix_seed", "child_seeds"),
    [
        ("::seed=31", 31, [1470305407, 1266594438, 347163392]),
        ("", 73, [1470305321, 1266594512, 347163478]),
    ],
)
def test_mixture_propagates_revisions_seed_and_shuffle(
    monkeypatch, options, mix_seed, child_seeds
):
    from data import dataset_loader
    from data.datasets import aya_dataset, gsm8k_dataset, wmt19_dataset

    revisions = {
        "openai/gsm8k": "a" * 40,
        "wmt/wmt19": "b" * 40,
        "CohereLabs/aya_dataset": "c" * 40,
    }
    calls = {}

    def fake_load(repo_id, config_name, **kwargs):
        calls[repo_id] = (config_name, kwargs["revision"], kwargs["split"])
        return [
            {
                "question": "Q",
                "answer": "A",
                "translation": {"cs": "Q", "en": "A"},
                "language": "Hausa",
                "inputs": "Q",
                "targets": "A",
            }
        ]

    for provider in (aya_dataset, gsm8k_dataset, wmt19_dataset):
        monkeypatch.setattr(provider, "load_dataset", fake_load)
    shuffled = []
    interleaved = []
    make_shuffle = dataset_loader.BufferShuffledDocumentSource
    make_interleave = dataset_loader.InterleavingDocumentSource

    def record_shuffle(source, buffer_size, seed):
        shuffled.append((source.dataset_id, buffer_size, seed))
        return make_shuffle(source, buffer_size, seed)

    def record_interleave(sources, **kwargs):
        interleaved.append(kwargs)
        return make_interleave(sources, **kwargs)

    monkeypatch.setattr(dataset_loader, "BufferShuffledDocumentSource", record_shuffle)
    monkeypatch.setattr(dataset_loader, "InterleavingDocumentSource", record_interleave)
    children = ["openai/gsm8k", "wmt/wmt19:cs-en", "CohereLabs/aya_dataset:Hausa"]
    dataset_id = (
        "mix:" + "|".join(children) + "::weights=1,2,3::shuffle_buffer=7" + options
    )
    source = _document_source_for_dataset_id(
        dataset_id, dataset_revisions=revisions, default_mix_interleave_seed=73
    )
    assert shuffled == [
        (dataset_id, 7, seed)
        for dataset_id, seed in zip(children, child_seeds, strict=True)
    ]
    assert len(interleaved) == 1
    assert interleaved[0]["seed"] == mix_seed
    assert interleaved[0]["weights"] == [1.0, 2.0, 3.0]
    assert len(list(islice(source.iter_segmented_documents("train"), 30))) == 30
    assert calls == {
        "openai/gsm8k": ("main", revisions["openai/gsm8k"], "train"),
        "wmt/wmt19": ("cs-en", revisions["wmt/wmt19"], "train"),
        "CohereLabs/aya_dataset": (
            "default",
            revisions["CohereLabs/aya_dataset"],
            "train",
        ),
    }
