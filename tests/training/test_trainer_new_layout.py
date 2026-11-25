"""RunArtifactWriter + RunPaths: metrics live under metrics/train.jsonl."""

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
from training.run_paths import RunPaths
from training.trainer import CausalLmTrainer, _collate_blocks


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


def test_trainer_writes_metrics_to_train_jsonl_when_using_run_paths(
    tiny_neox_model,
    fake_tokenizer_for_neox,
    tmp_path: Path,
) -> None:
    """New layout uses metrics/train.jsonl (not legacy metrics.jsonl)."""
    policy = get_trainable_parameter_policy("mlp_w_down_only")
    policy.apply_to_model(tiny_neox_model)
    model = tiny_neox_model.to(torch.device("cpu"))
    tokenizer = fake_tokenizer_for_neox

    source = _InMemoryDocumentSource(["ab", "cd"])
    builder = DocumentBlockBuilder(
        tokenizer=tokenizer,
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
        micro_batch_size_sequences=2,
        gradient_accumulation_steps=1,
        max_tokens_to_train=64,
        checkpoint_every_optimizer_steps=None,
        eval_every_optimizer_steps=None,
        max_validation_batches=None,
    )
    config.validate()

    output_root = tmp_path / "artifacts" / "training"
    run_paths = RunPaths(
        output_root=output_root,
        run_uid="test_run_uid",
        pretty_name="pretty",
    )
    run_paths.mkdirs()
    artifact_writer = RunArtifactWriter(run_paths)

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
    trainer.train()

    metrics_new = run_paths.metrics_dir / "train.jsonl"
    legacy = run_paths.run_dir / "metrics.jsonl"
    assert metrics_new.exists(), "Expected metrics/train.jsonl"
    assert not legacy.exists(), "Legacy metrics.jsonl should not appear in new layout"
    lines = [ln for ln in metrics_new.read_text().strip().split("\n") if ln]
    assert len(lines) >= 1
    assert "step" in json.loads(lines[0])
