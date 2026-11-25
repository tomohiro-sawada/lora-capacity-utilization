"""Trainer: validation eval uses dynamic padding when batch_padding=dynamic."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
from torch.utils.data import DataLoader, IterableDataset

from data.causal_lm_block_dataset import CausalLmBlockDataset
from data.document_packing import DocumentBlockBuilder
from data.document_source import DatasetDocumentSource

from model.trainable_parameter_policy import get_trainable_parameter_policy
from training.run_artifact_writer import RunArtifactWriter
from training.run_config import RunConfig
from training.trainer import CausalLmTrainer, _collate_blocks, _collate_fn_for_config


class _InMemoryDocumentSource(DatasetDocumentSource):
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


class _VarLenValIterable(IterableDataset):
    """Yields two blocks of different lengths (lists of ints)."""

    def __iter__(self):
        yield {
            "input_ids": [10, 11, 12],
            "attention_mask": [1, 1, 1],
            "labels": [-100, 50, 51],
        }
        yield {
            "input_ids": [20, 21, 22, 23, 24],
            "attention_mask": [1, 1, 1, 1, 1],
            "labels": [-100, 60, 61, 62, 63],
        }


def test_fixed_collate_raises_on_ragged_sequences() -> None:
    """Regression guard: stacked tensors require equal-length rows."""
    with pytest.raises(Exception):
        _collate_blocks(
            [
                {
                    "input_ids": [1, 2],
                    "attention_mask": [1, 1],
                    "labels": [-100, 5],
                },
                {
                    "input_ids": [1, 2, 3],
                    "attention_mask": [1, 1, 1],
                    "labels": [-100, 5, 6],
                },
            ]
        )


def test_evaluate_validation_loss_dynamic_padding_batches_variable_length(
    tiny_neox_model,
    fake_tokenizer_for_neox,
    tmp_path: Path,
) -> None:
    """Dynamic collate pads to batch max so variable-length val blocks work."""
    policy = get_trainable_parameter_policy("mlp_w_down_only")
    policy.apply_to_model(tiny_neox_model)
    model = tiny_neox_model.to(torch.device("cpu"))
    tokenizer = fake_tokenizer_for_neox

    config = RunConfig(
        base_model_id="test",
        fine_tuning_dataset_id="local_jsonl:test",
        dataset_split_name_train="train",
        dataset_split_name_validation="validation",
        context_length_tokens=8,
        trainable_parameter_policy="mlp_w_down_only",
        adaptation_method="ff",
        lora_rank=None,
        lora_alpha=None,
        lora_dropout=None,
        batch_padding="dynamic",
        micro_batch_size_sequences=2,
        max_validation_batches=1,
    )
    config.validate()

    train_source = _InMemoryDocumentSource(["ab", "cd"])
    builder = DocumentBlockBuilder(
        tokenizer=tokenizer,
        context_length_tokens=4,
        append_eos_to_each_document=True,
        pack_documents_into_blocks=False,
    )
    train_ds = CausalLmBlockDataset(train_source, builder, split_name="train")
    train_loader = DataLoader(
        train_ds,
        batch_size=1,
        collate_fn=_collate_blocks,
    )

    val_ds = _VarLenValIterable()
    artifact_writer = RunArtifactWriter(tmp_path / "run")

    trainer = CausalLmTrainer(
        model=model,
        train_dataloader=train_loader,
        optimizer=torch.optim.AdamW(
            [p for p in model.parameters() if p.requires_grad], lr=1e-4
        ),
        config=config,
        artifact_writer=artifact_writer,
        tokenizer=tokenizer,
    )

    with patch(
        "training.trainer.create_block_dataset_for_run",
        return_value=val_ds,
    ):
        mean_loss, total_tokens = trainer.evaluate_validation_loss()

    assert total_tokens > 0
    assert mean_loss == mean_loss and abs(mean_loss) < 1e6


def test_collate_fn_for_config_selects_dynamic_when_config_says_dynamic(
    fake_tokenizer_for_neox,
) -> None:
    """Smoke: dynamic config returns a callable distinct from fixed stack collate."""
    config = RunConfig(
        base_model_id="test",
        fine_tuning_dataset_id="local_jsonl:test",
        dataset_split_name_train="train",
        dataset_split_name_validation="validation",
        context_length_tokens=8,
        trainable_parameter_policy="mlp_w_down_only",
        adaptation_method="ff",
        lora_rank=None,
        lora_alpha=None,
        lora_dropout=None,
        batch_padding="dynamic",
    )
    config.validate()
    fn = _collate_fn_for_config(config, fake_tokenizer_for_neox)
    assert fn is not _collate_blocks
    batch = fn(
        [
            {"input_ids": [1, 2], "attention_mask": [1, 1], "labels": [-100, 3]},
            {
                "input_ids": [4, 5, 6],
                "attention_mask": [1, 1, 1],
                "labels": [-100, 7, 8],
            },
        ]
    )
    assert batch["input_ids"].shape == (2, 3)
