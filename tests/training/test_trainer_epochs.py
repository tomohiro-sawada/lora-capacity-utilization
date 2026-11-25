"""Tests for epoch-aware trainer behavior."""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from data.causal_lm_block_dataset import CausalLmBlockDataset
from data.document_packing import DocumentBlockBuilder
from data.document_source import DatasetDocumentSource
from model.trainable_parameter_policy import get_trainable_parameter_policy
from training.run_artifact_writer import RunArtifactWriter
from training.run_config import RunConfig
from training.trainer import CausalLmTrainer, _collate_blocks


class _InMemoryDocumentSource(DatasetDocumentSource):
    """Minimal document source for epoch tests."""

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


def _load_metrics(metrics_path: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in metrics_path.read_text().strip().split("\n")
        if line.strip()
    ]


def _build_trainer(
    *,
    documents: list[str],
    tiny_neox_model,
    fake_tokenizer_for_neox,
    tmp_path: Path,
    gradient_accumulation_steps: int = 1,
    max_epochs: int | None = None,
    max_optimizer_steps: int | None = None,
) -> tuple[CausalLmTrainer, Path]:
    policy = get_trainable_parameter_policy("mlp_w_down_only")
    policy.apply_to_model(tiny_neox_model)
    model = tiny_neox_model.to("cpu")
    tokenizer = fake_tokenizer_for_neox
    source = _InMemoryDocumentSource(documents)
    builder = DocumentBlockBuilder(
        tokenizer=tokenizer,
        context_length_tokens=4,
        append_eos_to_each_document=True,
        pack_documents_into_blocks=False,
    )
    dataset = CausalLmBlockDataset(source, builder, split_name="train")
    train_loader = DataLoader(
        dataset,
        batch_size=1,
        collate_fn=_collate_blocks,
    )
    config = RunConfig(
        base_model_id="test",
        fine_tuning_dataset_id="local_jsonl:test",
        dataset_split_name_train="train",
        dataset_split_name_validation="validation",
        context_length_tokens=4,
        trainable_parameter_policy="mlp_w_down_only",
        adaptation_method="ff",
        lora_rank=None,
        lora_alpha=None,
        lora_dropout=None,
        micro_batch_size_sequences=1,
        gradient_accumulation_steps=gradient_accumulation_steps,
        max_tokens_to_train=0,
        max_optimizer_steps=max_optimizer_steps,
        max_epochs=max_epochs,
        epoch_boundary_behavior="count_and_recycle",
        checkpoint_every_optimizer_steps=None,
        eval_every_optimizer_steps=None,
        max_validation_batches=None,
    )
    config.validate()
    run_dir = tmp_path / "run_epochs"
    artifact_writer = RunArtifactWriter(run_dir)
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=1e-4,
    )
    trainer = CausalLmTrainer(
        model=model,
        train_dataloader=train_loader,
        optimizer=optimizer,
        config=config,
        artifact_writer=artifact_writer,
        tokenizer=tokenizer,
    )
    return trainer, run_dir


def test_trainer_count_and_recycle_stops_after_requested_epochs(
    tiny_neox_model,
    fake_tokenizer_for_neox,
    tmp_path: Path,
):
    """Epoch-aware runs stop after the requested number of completed passes."""
    trainer, run_dir = _build_trainer(
        documents=["xy"],
        tiny_neox_model=tiny_neox_model,
        fake_tokenizer_for_neox=fake_tokenizer_for_neox,
        tmp_path=tmp_path,
        max_epochs=2,
    )
    trainer.train()
    records = _load_metrics(run_dir / "metrics.jsonl")
    epoch_end_records = [rec for rec in records if rec.get("event") == "epoch_end"]
    train_records = [rec for rec in records if "train_loss_raw" in rec]
    assert [rec["epoch"] for rec in epoch_end_records] == [1, 2]
    assert [rec["step"] for rec in train_records] == [1, 2]


def test_trainer_epoch_mode_still_stops_at_earlier_step_budget(
    tiny_neox_model,
    fake_tokenizer_for_neox,
    tmp_path: Path,
):
    """Whichever budget comes first still applies when epochs are enabled."""
    trainer, run_dir = _build_trainer(
        documents=["xy"],
        tiny_neox_model=tiny_neox_model,
        fake_tokenizer_for_neox=fake_tokenizer_for_neox,
        tmp_path=tmp_path,
        max_epochs=10,
        max_optimizer_steps=1,
    )
    trainer.train()
    records = _load_metrics(run_dir / "metrics.jsonl")
    train_records = [rec for rec in records if "train_loss_raw" in rec]
    epoch_end_records = [rec for rec in records if rec.get("event") == "epoch_end"]
    assert [rec["step"] for rec in train_records] == [1]
    assert epoch_end_records == []


def test_trainer_flushes_partial_gradient_accumulation_at_epoch_end(
    tiny_neox_model,
    fake_tokenizer_for_neox,
    tmp_path: Path,
):
    """A short final accumulation window at epoch end still produces an optimizer step."""
    trainer, run_dir = _build_trainer(
        documents=["ab", "cd", "ef"],
        tiny_neox_model=tiny_neox_model,
        fake_tokenizer_for_neox=fake_tokenizer_for_neox,
        tmp_path=tmp_path,
        gradient_accumulation_steps=2,
        max_epochs=1,
    )
    trainer.train()
    records = _load_metrics(run_dir / "metrics.jsonl")
    train_records = [rec for rec in records if "train_loss_raw" in rec]
    epoch_end_records = [rec for rec in records if rec.get("event") == "epoch_end"]
    assert [rec["step"] for rec in train_records] == [1, 2]
    assert len(epoch_end_records) == 1
    assert train_records[-1]["train_loss_raw"] == train_records[-1]["train_loss_raw"]
