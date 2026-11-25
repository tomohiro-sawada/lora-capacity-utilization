"""Train vs eval loss objective alignment: same batch yields same loss."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import torch
from torch.utils.data import DataLoader

from data.causal_lm_block_dataset import CausalLmBlockDataset
from data.document_packing import DocumentBlockBuilder
from data.document_source import DatasetDocumentSource
from model.trainable_parameter_policy import get_trainable_parameter_policy
from training.loss_tracker import TokenLossAccumulator
from training.run_artifact_writer import RunArtifactWriter
from training.run_config import RunConfig
from training.trainer import (
    CausalLmTrainer,
    _collate_blocks,
    _count_supervised_targets,
)


class _InMemoryDocumentSource(DatasetDocumentSource):
    """Minimal document source for loss alignment tests."""

    def __init__(self, documents: list[str]) -> None:
        self._documents = documents

    @property
    def dataset_id(self) -> str:
        return "test"

    @property
    def template_version(self) -> str:
        return "v1"

    def iter_serialized_documents(self, split_name: str):
        del split_name
        yield from self._documents

    def get_document_stratum(self, example: dict) -> None:
        del example
        return None


def test_train_and_eval_loss_same_for_identical_batch(
    tiny_neox_model,
    fake_tokenizer_for_neox,
) -> None:
    """Same batch through train forward and eval forward yields the same loss.

    Both use CrossEntropyLoss with ignore_index=-100; no dropout in eval should
    not change loss for deterministic forward.
    """
    policy = get_trainable_parameter_policy("mlp_w_down_only")
    policy.apply_to_model(tiny_neox_model)
    model = tiny_neox_model
    tokenizer = fake_tokenizer_for_neox
    model = model.to("cpu")

    source = _InMemoryDocumentSource(["ab", "cd", "ef"])
    builder = DocumentBlockBuilder(
        tokenizer=tokenizer,
        context_length_tokens=4,
        append_eos_to_each_document=True,
        pack_documents_into_blocks=False,
    )
    dataset = CausalLmBlockDataset(source, builder, split_name="train")
    loader = DataLoader(
        dataset,
        batch_size=2,
        collate_fn=_collate_blocks,
    )
    batch = next(iter(loader))

    model.train()
    out_train = model(
        input_ids=batch["input_ids"],
        attention_mask=batch["attention_mask"],
        labels=batch["labels"],
    )
    train_loss = out_train.loss.item()

    model.eval()
    with torch.no_grad():
        out_eval = model(
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"],
            labels=batch["labels"],
        )
    eval_loss = out_eval.loss.item()

    assert train_loss == eval_loss, (
        f"Train loss ({train_loss}) != eval loss ({eval_loss}) for same batch"
    )


def test_evaluate_validation_loss_uses_same_count_supervised_targets(
    tiny_neox_model,
    fake_tokenizer_for_neox,
    tmp_path: Path,
) -> None:
    """evaluate_validation_loss uses same per-token mean as TokenLossAccumulator.

    Loss is sum(loss_i * n_i) / sum(n_i) where n_i = _count_supervised_targets(labels).
    """
    policy = get_trainable_parameter_policy("mlp_w_down_only")
    policy.apply_to_model(tiny_neox_model)
    model = tiny_neox_model
    tokenizer = fake_tokenizer_for_neox
    model = model.to("cpu")

    source = _InMemoryDocumentSource(["ab", "cd", "ef", "xy"])
    builder = DocumentBlockBuilder(
        tokenizer=tokenizer,
        context_length_tokens=4,
        append_eos_to_each_document=True,
        pack_documents_into_blocks=False,
    )
    val_dataset = CausalLmBlockDataset(source, builder, split_name="validation")
    val_loader = DataLoader(
        val_dataset,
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
        max_tokens_to_train=0,
        checkpoint_every_optimizer_steps=None,
        eval_every_optimizer_steps=None,
        max_validation_batches=2,
        random_seed=42,
    )
    config.validate()

    run_dir = tmp_path / "run_val"
    artifact_writer = RunArtifactWriter(run_dir)
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=1e-4)
    train_loader = DataLoader(
        CausalLmBlockDataset(source, builder, split_name="train"),
        batch_size=2,
        collate_fn=_collate_blocks,
    )

    def mock_create_for_run(cfg, tok, split_name=None, cache_dir=None):
        del cfg, tok, split_name, cache_dir
        return val_dataset

    trainer = CausalLmTrainer(
        model=model,
        train_dataloader=train_loader,
        optimizer=optimizer,
        config=config,
        artifact_writer=artifact_writer,
        tokenizer=tokenizer,
    )

    with patch(
        "training.trainer.create_block_dataset_for_run", side_effect=mock_create_for_run
    ):
        val_mean_loss, val_total_tokens = trainer.evaluate_validation_loss()

    # Manual: same batches, TokenLossAccumulator
    acc = TokenLossAccumulator()
    model.eval()
    with torch.no_grad():
        for i, batch in enumerate(val_loader):
            if i >= config.max_validation_batches:
                break
            batch = {k: v for k, v in batch.items()}
            outputs = model(**batch)
            if outputs.loss is not None:
                n_tokens = _count_supervised_targets(batch["labels"])
                if n_tokens > 0 and torch.isfinite(outputs.loss).item():
                    acc.update(outputs.loss.item() * n_tokens, n_tokens)

    assert val_total_tokens == acc.total_tokens, (
        f"evaluate_validation_loss total_tokens ({val_total_tokens}) != "
        f"manual accumulator ({acc.total_tokens})"
    )
    assert abs(val_mean_loss - acc.mean_loss) < 1e-6, (
        f"evaluate_validation_loss mean_loss ({val_mean_loss}) != "
        f"manual mean_loss ({acc.mean_loss})"
    )
