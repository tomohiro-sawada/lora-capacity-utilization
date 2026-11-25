"""Control-set eval cadence vs validation cadence (intended semantics).

Currently ``control_eval_every_optimizer_steps`` is not consulted inside
``CausalLmTrainer.train``; control metrics are only added when validation
runs. This test documents the desired behavior and is expected to fail
until implemented.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path
from unittest.mock import patch

import pytest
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


@pytest.mark.xfail(
    reason="control_eval_every_optimizer_steps not wired in CausalLmTrainer.train",
    strict=False,
)
def test_control_metrics_logged_on_control_cadence_without_validation_eval(
    tiny_neox_model,
    fake_tokenizer_for_neox,
    tmp_path: Path,
) -> None:
    """When eval_every is None, control-only cadence should still emit control_* metrics."""
    policy = get_trainable_parameter_policy("mlp_w_down_only")
    policy.apply_to_model(tiny_neox_model)
    model = tiny_neox_model.to(torch.device("cpu"))
    tokenizer = fake_tokenizer_for_neox

    source = _InMemoryDocumentSource(["ab", "cd", "ef", "gh"])
    builder = DocumentBlockBuilder(
        tokenizer=tokenizer,
        context_length_tokens=4,
        append_eos_to_each_document=True,
        pack_documents_into_blocks=False,
    )
    train_dataset = CausalLmBlockDataset(source, builder, split_name="train")
    ctrl_dataset = CausalLmBlockDataset(
        _InMemoryDocumentSource(["c1", "c2"]),
        builder,
        split_name="validation",
    )
    train_loader = DataLoader(
        train_dataset,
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
        max_tokens_to_train=128,
        checkpoint_every_optimizer_steps=None,
        eval_every_optimizer_steps=None,
        max_validation_batches=1,
        control_dataset_id="openai/gsm8k",
        control_eval_every_optimizer_steps=1,
        control_max_batches=1,
    )
    config.validate()

    run_dir = tmp_path / "run_ctrl_cadence"
    artifact_writer = RunArtifactWriter(run_dir)

    def mock_create_for_run(cfg, tok, split_name=None, cache_dir=None):
        del cfg, tok, cache_dir
        if split_name == config.dataset_split_name_validation:
            return train_dataset
        return train_dataset

    def mock_create_for_dataset_id(**kwargs):
        del kwargs
        return ctrl_dataset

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

    with (
        patch(
            "training.trainer.create_block_dataset_for_run",
            side_effect=mock_create_for_run,
        ),
        patch(
            "training.trainer.create_block_dataset_for_dataset_id",
            side_effect=mock_create_for_dataset_id,
        ),
    ):
        trainer.train()

    lines = [ln for ln in (run_dir / "metrics.jsonl").read_text().split("\n") if ln]
    assert any("control_loss" in json.loads(ln) for ln in lines), (
        "Expected at least one metrics row with control_loss when "
        "control_eval_every_optimizer_steps is set and train runs multiple steps"
    )
