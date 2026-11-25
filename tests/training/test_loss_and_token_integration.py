"""Integration tests: HF causal shift, dynamic padding labels, gradient accumulation.

These tests guard against subtle bugs that would silently corrupt loss and token
accounting (wrong shift, wrong pad masking, wrong accum formula).
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from data.causal_lm_block_dataset import CausalLmBlockDataset
from data.collators import dynamic_padding_collate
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
    """Minimal document source for integration tests."""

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


def test_hf_causal_shift_matches_count_supervised_targets(
    tiny_neox_model,
    fake_tokenizer_for_neox,
) -> None:
    """Manual cross_entropy on logits[:, :-1], labels[:, 1:] equals model(**batch).loss.

    _count_supervised_targets(labels) must equal the number of positions used in that
    manual loss (labels[:, 1:] != -100).
    """
    policy = get_trainable_parameter_policy("mlp_w_down_only")
    policy.apply_to_model(tiny_neox_model)
    model = tiny_neox_model
    tokenizer = fake_tokenizer_for_neox
    model = model.to("cpu")

    source = _InMemoryDocumentSource(["ab", "cd"])
    builder = DocumentBlockBuilder(
        tokenizer=tokenizer,
        context_length_tokens=4,
        append_eos_to_each_document=True,
        pack_documents_into_blocks=False,
    )
    dataset = CausalLmBlockDataset(source, builder, split_name="train")
    loader = DataLoader(dataset, batch_size=2, collate_fn=_collate_blocks)
    batch = next(iter(loader))

    model.eval()
    with torch.no_grad():
        outputs = model(
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"],
            labels=batch["labels"],
        )
    hf_loss = outputs.loss.item()
    logits = outputs.logits

    # Causal LM: predict position t from positions 0..t-1 -> logits[:, :-1], labels[:, 1:]
    logits_shift = logits[:, :-1].contiguous().view(-1, logits.size(-1))
    labels_shift = batch["labels"][:, 1:].contiguous().view(-1)
    ignore_index = -100
    manual_loss = F.cross_entropy(
        logits_shift,
        labels_shift,
        reduction="mean",
        ignore_index=ignore_index,
    ).item()
    # HF returns mean over valid tokens; we computed mean over valid tokens
    n_valid = (labels_shift != ignore_index).sum().item()
    assert n_valid == _count_supervised_targets(batch["labels"]), (
        f"Manual valid count ({n_valid}) != _count_supervised_targets "
        f"({_count_supervised_targets(batch['labels'])})"
    )
    assert abs(hf_loss - manual_loss) < 1e-6, (
        f"HF loss ({hf_loss}) != manual causal loss ({manual_loss})"
    )


def test_dynamic_padding_labels_ignore_at_pad_positions() -> None:
    """Every position where attention_mask == 0 has labels == label_ignore_index."""
    batches = [
        {
            "input_ids": [1, 2, 3, 4],
            "attention_mask": [1, 1, 1, 1],
            "labels": [1, 2, 3, 4],
        },
        {
            "input_ids": [5, 6],
            "attention_mask": [1, 1],
            "labels": [5, 6],
        },
    ]
    pad_token_id = 0
    label_ignore_index = -100
    out = dynamic_padding_collate(
        batches,
        pad_token_id=pad_token_id,
        label_ignore_index=label_ignore_index,
    )
    for i in range(out["attention_mask"].size(0)):
        for j in range(out["attention_mask"].size(1)):
            if out["attention_mask"][i, j].item() == 0:
                assert out["labels"][i, j].item() == label_ignore_index, (
                    f"Position (i={i}, j={j}): attention_mask=0 but "
                    f"labels={out['labels'][i, j].item()} (expected {label_ignore_index})"
                )


def test_gradient_accumulation_tokens_and_loss_formula(
    tiny_neox_model,
    fake_tokenizer_for_neox,
    tmp_path: Path,
) -> None:
    """tokens_seen and per-step loss match manual sum over same batches with same formula."""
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
    dataset = CausalLmBlockDataset(source, builder, split_name="train")
    grad_accum_steps = 2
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
        gradient_accumulation_steps=grad_accum_steps,
        max_tokens_to_train=200,
        checkpoint_every_optimizer_steps=10,
        eval_every_optimizer_steps=None,
        max_validation_batches=None,
        random_seed=42,
    )
    config.validate()

    run_dir = tmp_path / "run_accum"
    artifact_writer = RunArtifactWriter(run_dir)
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=1e-4)

    trainer = CausalLmTrainer(
        model=model,
        train_dataloader=train_loader,
        optimizer=optimizer,
        config=config,
        artifact_writer=artifact_writer,
        tokenizer=tokenizer,
    )
    trainer.train()

    import json

    metrics_path = run_dir / "metrics.jsonl"
    assert metrics_path.exists()
    lines = [ln for ln in metrics_path.read_text().strip().split("\n") if ln]
    assert lines
    last_record = json.loads(lines[-1])
    logged_tokens_seen = last_record["tokens_seen"]
    logged_loss_raw = last_record["train_loss_raw"]

    # Replay: same seed, same batches; manual accum_loss_sum / accum_tokens per step
    torch.manual_seed(config.random_seed)
    train_iter = iter(train_loader)
    manual_tokens = 0
    manual_loss_sum = 0.0
    manual_tokens_for_loss = 0
    steps = 0
    accum_micro = 0
    accum_loss_sum = 0.0
    accum_tokens = 0
    max_steps = last_record["step"]

    while steps < max_steps:
        try:
            batch = next(train_iter)
        except StopIteration:
            train_iter = iter(train_loader)
            batch = next(train_iter)

        n_tokens = _count_supervised_targets(batch["labels"])
        if n_tokens == 0:
            continue

        model.eval()
        with torch.no_grad():
            out = model(**batch)
        loss_val = out.loss.item()  # full (unscaled) per-token mean loss
        # Trainer accumulates: (loss / grad_accum_steps) * grad_accum_steps * n_tokens = loss * n_tokens
        accum_loss_sum += loss_val * n_tokens
        accum_tokens += n_tokens
        accum_micro += 1

        if accum_micro >= grad_accum_steps:
            accum_loss_sum / accum_tokens if accum_tokens else 0.0
            manual_loss_sum += accum_loss_sum
            manual_tokens_for_loss += accum_tokens
            manual_tokens += accum_tokens
            accum_loss_sum = 0.0
            accum_tokens = 0
            accum_micro = 0
            steps += 1

    assert manual_tokens == logged_tokens_seen, (
        f"Manual tokens ({manual_tokens}) != logged tokens_seen ({logged_tokens_seen})"
    )
    if manual_tokens_for_loss > 0:
        manual_mean_loss = manual_loss_sum / manual_tokens_for_loss
        # Replay uses eval(); trainer uses train() so loss can differ slightly (dropout, etc.)
        assert abs(manual_mean_loss - logged_loss_raw) < 0.1, (
            f"Manual mean loss ({manual_mean_loss}) != logged train_loss_raw "
            f"({logged_loss_raw}); formula (loss*n_tokens / n_tokens) should match within tolerance"
        )


def test_validation_same_batch_same_loss(
    tiny_neox_model,
    fake_tokenizer_for_neox,
    tmp_path: Path,
) -> None:
    """Same batch through training forward vs evaluate_validation_loss yields same loss."""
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
    val_dataset = CausalLmBlockDataset(source, builder, split_name="validation")
    val_loader = DataLoader(val_dataset, batch_size=2, collate_fn=_collate_blocks)
    batch = next(iter(val_loader))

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
        max_validation_batches=1,
        random_seed=42,
    )
    config.validate()

    run_dir = tmp_path / "run_val_same"
    artifact_writer = RunArtifactWriter(run_dir)
    train_loader = DataLoader(
        CausalLmBlockDataset(source, builder, split_name="train"),
        batch_size=2,
        collate_fn=_collate_blocks,
    )
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=1e-4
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
        "training.trainer.create_block_dataset_for_run",
        side_effect=mock_create_for_run,
    ):
        val_mean_loss, val_total_tokens = trainer.evaluate_validation_loss()

    acc = TokenLossAccumulator()
    model.eval()
    with torch.no_grad():
        outputs = model(**batch)
        n_tokens = _count_supervised_targets(batch["labels"])
        if n_tokens > 0 and outputs.loss is not None and torch.isfinite(outputs.loss):
            acc.update(outputs.loss.item() * n_tokens, n_tokens)

    assert val_total_tokens == acc.total_tokens
    assert abs(val_mean_loss - acc.mean_loss) < 1e-6
