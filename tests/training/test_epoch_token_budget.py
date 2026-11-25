"""Tests for 1-epoch token budget computation (dry pass over dataloader)."""

from __future__ import annotations

from collections.abc import Iterator

from torch.utils.data import DataLoader

from data.causal_lm_block_dataset import CausalLmBlockDataset
from data.document_packing import DocumentBlockBuilder
from data.document_source import DatasetDocumentSource
from training.epoch_token_budget import compute_epoch_token_budget_from_dataloader
from training.trainer import _collate_blocks


class _InMemoryDocumentSource(DatasetDocumentSource):
    """Minimal document source for budget tests."""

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


def test_compute_epoch_token_budget_from_dataloader_matches_supervised_targets(
    fake_tokenizer_for_neox,
):
    """Dry pass sum equals manual count of supervised targets (labels[..., 1:] != -100)."""
    source = _InMemoryDocumentSource(["ab", "cd"])
    builder = DocumentBlockBuilder(
        tokenizer=fake_tokenizer_for_neox,
        context_length_tokens=4,
        append_eos_to_each_document=True,
        pack_documents_into_blocks=False,
    )
    dataset = CausalLmBlockDataset(source, builder, split_name="train")
    train_loader = DataLoader(
        dataset,
        batch_size=2,
        collate_fn=_collate_blocks,
    )
    budget = compute_epoch_token_budget_from_dataloader(train_loader)
    # Each block has 4 positions; causal shift leaves 3 targets per block when no padding.
    # Two short docs -> 2 blocks (depending on tokenization). Manually sum from loader.
    manual_sum = 0
    for batch in DataLoader(
        CausalLmBlockDataset(source, builder, split_name="train"),
        batch_size=2,
        collate_fn=_collate_blocks,
    ):
        labels = batch["labels"]
        if labels.size(1) >= 2:
            manual_sum += (labels[:, 1:] != -100).sum().item()
    assert budget == manual_sum
    assert budget >= 1


def test_epoch_budget_equals_one_full_pass_tokens_seen(
    fake_tokenizer_for_neox,
) -> None:
    """With fixed seed and no shuffle, one full dataloader pass tokens equal epoch budget.

    Trainer recycles iterator on StopIteration; this test ensures the budget from
    a dry pass matches what the trainer would see in one complete epoch.
    """
    source = _InMemoryDocumentSource(["ab", "cd", "ef", "xy"])
    builder = DocumentBlockBuilder(
        tokenizer=fake_tokenizer_for_neox,
        context_length_tokens=4,
        append_eos_to_each_document=True,
        pack_documents_into_blocks=False,
    )
    dataset = CausalLmBlockDataset(source, builder, split_name="train")
    train_loader = DataLoader(
        dataset,
        batch_size=2,
        collate_fn=_collate_blocks,
        shuffle=False,
    )
    budget = compute_epoch_token_budget_from_dataloader(train_loader)
    one_pass_tokens = 0
    for batch in train_loader:
        one_pass_tokens += (batch["labels"][:, 1:] != -100).sum().item()
    assert one_pass_tokens == budget, (
        f"One full pass tokens ({one_pass_tokens}) != epoch budget ({budget})"
    )
