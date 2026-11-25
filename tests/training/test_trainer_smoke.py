"""Smoke tests for CausalLmTrainer: in-memory data, tiny NeoX, metrics and loss decrease."""

from __future__ import annotations

import json
import math
from collections.abc import Iterator
from pathlib import Path
from unittest.mock import patch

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
    """Minimal document source for smoke tests."""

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


def _training_metric_records(metrics_path: Path) -> list[dict]:
    """Records from metrics.jsonl that correspond to an optimizer step (training log).

    Step-0 auxiliary rows (e.g. ``params/*`` from ``log_param_counts``) omit
    ``train_loss_raw`` and must be excluded when asserting on training fields.
    """
    lines = [ln for ln in metrics_path.read_text().strip().split("\n") if ln]
    records = [json.loads(ln) for ln in lines]
    return [rec for rec in records if "train_loss_raw" in rec]


def test_trainer_smoke_produces_metrics_and_checkpoint_dir(
    tiny_neox_model,
    fake_tokenizer_for_neox,
    tmp_path: Path,
):
    """Training runs for a small token budget and produces non-empty metrics.jsonl."""
    policy = get_trainable_parameter_policy("mlp_w_down_only")
    policy.apply_to_model(tiny_neox_model)
    model = tiny_neox_model
    tokenizer = fake_tokenizer_for_neox
    device = torch.device("cpu")
    model = model.to(device)

    source = _InMemoryDocumentSource(["ab", "cd", "ef"])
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
        checkpoint_every_optimizer_steps=2,
        eval_every_optimizer_steps=None,
        max_validation_batches=None,
    )
    config.validate()

    run_dir = tmp_path / "run_smoke"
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

    metrics_path = run_dir / "metrics.jsonl"
    assert metrics_path.exists(), "metrics.jsonl should be written"
    train_records = _training_metric_records(metrics_path)
    assert train_records, "At least one training metrics row after training"
    for record in train_records:
        assert "step" in record
        assert "train_loss_raw" in record
        assert "train_loss_ema" in record
        assert record["train_loss_raw"] == record["train_loss_raw"]  # not NaN
        assert record["train_loss_ema"] == record["train_loss_ema"]


def test_trainer_smoke_loss_decreases_over_steps(
    tiny_neox_model,
    fake_tokenizer_for_neox,
    tmp_path: Path,
):
    """Loss decreases over first few optimizer steps (within tolerance)."""
    policy = get_trainable_parameter_policy("mlp_w_down_only")
    policy.apply_to_model(tiny_neox_model)
    model = tiny_neox_model
    tokenizer = fake_tokenizer_for_neox
    model = model.to("cpu")

    source = _InMemoryDocumentSource(["x" * 2, "y" * 2, "z" * 2])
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
        max_tokens_to_train=128,
        checkpoint_every_optimizer_steps=5,
        eval_every_optimizer_steps=None,
        max_validation_batches=None,
        random_seed=42,
    )
    config.validate()

    run_dir = tmp_path / "run_loss"
    artifact_writer = RunArtifactWriter(run_dir)
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=1e-3)

    trainer = CausalLmTrainer(
        model=model,
        train_dataloader=train_loader,
        optimizer=optimizer,
        config=config,
        artifact_writer=artifact_writer,
        tokenizer=tokenizer,
    )
    trainer.train()

    metrics_path = run_dir / "metrics.jsonl"
    assert metrics_path.exists()
    train_records = _training_metric_records(metrics_path)
    assert len(train_records) >= 2, (
        "Need at least 2 training metric rows to compare loss decrease"
    )
    losses = [rec["train_loss_ema"] for rec in train_records]
    first_loss = losses[0]
    last_loss = losses[-1]
    assert last_loss <= first_loss + 0.5, (
        f"Loss should decrease or stay similar: first={first_loss}, last={last_loss}"
    )


def test_trainer_control_set_metrics_when_control_dataset_id_set(
    tiny_neox_model,
    fake_tokenizer_for_neox,
    tmp_path: Path,
):
    """When control_dataset_id is set, metrics include control_loss, control_tokens, control_ppl."""
    policy = get_trainable_parameter_policy("mlp_w_down_only")
    policy.apply_to_model(tiny_neox_model)
    model = tiny_neox_model
    tokenizer = fake_tokenizer_for_neox
    model = model.to("cpu")

    source = _InMemoryDocumentSource(["a" * 2, "b" * 2])
    builder = DocumentBlockBuilder(
        tokenizer=tokenizer,
        context_length_tokens=4,
        append_eos_to_each_document=True,
        pack_documents_into_blocks=False,
    )
    ctrl_source = _InMemoryDocumentSource(["ctrl1", "ctrl2"])
    ctrl_dataset = CausalLmBlockDataset(ctrl_source, builder, split_name="validation")

    val_dataset = CausalLmBlockDataset(source, builder, split_name="validation")

    train_dataset = CausalLmBlockDataset(source, builder, split_name="train")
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
        max_tokens_to_train=32,
        checkpoint_every_optimizer_steps=10,
        eval_every_optimizer_steps=2,
        max_validation_batches=1,
        supervision_mode="full",
        control_dataset_id="local_jsonl:control",
        control_split_name="validation",
        control_max_batches=1,
    )
    config.validate()

    expected_control_split = (
        config.control_split_name
        if config.control_split_name is not None
        else config.dataset_split_name_validation
    )
    expected_pad_to_context_length = config.batch_padding == "fixed"

    def mock_create_for_run(cfg, tokenizer, split_name=None, cache_dir=None):
        del cfg, tokenizer, split_name, cache_dir
        return val_dataset

    def mock_create_for_dataset_id(**kwargs):
        assert kwargs["dataset_id"] == config.control_dataset_id
        assert kwargs["split_name"] == expected_control_split
        assert kwargs["context_length_tokens"] == config.context_length_tokens
        assert kwargs["pack_documents_into_blocks"] == config.pack_documents_into_blocks
        assert kwargs["supervision_mode"] == config.supervision_mode
        assert kwargs["pad_to_context_length"] == expected_pad_to_context_length
        return ctrl_dataset

    run_dir = tmp_path / "run_control"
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

    metrics_path = run_dir / "metrics.jsonl"
    assert metrics_path.exists()
    lines = [ln for ln in metrics_path.read_text().strip().split("\n") if ln]
    control_records = [
        json.loads(ln) for ln in lines if "control_loss" in json.loads(ln)
    ]
    assert len(control_records) >= 1, "At least one record with control metrics"
    rec = control_records[0]
    assert "control_loss" in rec
    assert "control_tokens" in rec
    assert "control_ppl" in rec


# --- Tests: skip bad batches (zero valid tokens / NaN loss) ---


def test_trainer_skips_batch_with_all_ignore_labels_does_not_log_nan(
    tiny_neox_model,
    fake_tokenizer_for_neox,
    tmp_path: Path,
):
    """When the first batch has all labels -100, trainer skips it and never logs NaN.

    A batch with zero valid label positions yields NaN loss; the trainer must
    skip such batches so EMA and metrics stay finite.
    """
    policy = get_trainable_parameter_policy("mlp_w_down_only")
    policy.apply_to_model(tiny_neox_model)
    model = tiny_neox_model
    tokenizer = fake_tokenizer_for_neox
    model = model.to("cpu")

    # Empty string with append_eos=False yields 0 tokens -> one block with all -100.
    # Then "xy", "ab" yield 2 tokens each -> valid labels so we get at least one step.
    # (Single-char "x" yields 1 token; after shift, 0 valid positions -> NaN loss -> skip.)
    source = _InMemoryDocumentSource(["", "xy", "ab"])
    builder = DocumentBlockBuilder(
        tokenizer=tokenizer,
        context_length_tokens=4,
        append_eos_to_each_document=False,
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
        gradient_accumulation_steps=1,
        max_tokens_to_train=16,
        checkpoint_every_optimizer_steps=10,
        eval_every_optimizer_steps=None,
        max_validation_batches=None,
    )
    config.validate()

    run_dir = tmp_path / "run_skip_bad"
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

    metrics_path = run_dir / "metrics.jsonl"
    assert metrics_path.exists()
    for record in _training_metric_records(metrics_path):
        raw = record.get("train_loss_raw")
        ema = record.get("train_loss_ema")
        assert raw == raw and not math.isnan(raw), (
            "train_loss_raw must never be NaN after skipping bad batches"
        )
        assert ema == ema and not math.isnan(ema), (
            "train_loss_ema must never be NaN after skipping bad batches"
        )


def test_trainer_skips_batch_with_zero_supervised_targets_after_shift(
    tiny_neox_model,
    fake_tokenizer_for_neox,
    tmp_path: Path,
):
    """When first batch has only position 0 non-ignore (rest -100), after shift 0 supervised -> skip.

    Shift-aware counting: labels[..., 1:] are the targets; so [x, -100, -100, -100]
    yields 0 supervised. Trainer must skip and not log NaN; later batches with valid
    targets must complete at least one step.
    """
    policy = get_trainable_parameter_policy("mlp_w_down_only")
    policy.apply_to_model(tiny_neox_model)
    model = tiny_neox_model
    tokenizer = fake_tokenizer_for_neox
    model = model.to("cpu")

    # "x" with append_eos=False -> 1 token -> block [x, pad, pad, pad], labels [x, -100, -100, -100].
    # After causal shift, supervised targets = labels[:, 1:] -> 0. Next docs yield valid blocks.
    source = _InMemoryDocumentSource(["x", "ab", "cd"])
    builder = DocumentBlockBuilder(
        tokenizer=tokenizer,
        context_length_tokens=4,
        append_eos_to_each_document=False,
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
        gradient_accumulation_steps=1,
        max_tokens_to_train=16,
        checkpoint_every_optimizer_steps=10,
        eval_every_optimizer_steps=None,
        max_validation_batches=None,
    )
    config.validate()

    run_dir = tmp_path / "run_shift_empty"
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

    metrics_path = run_dir / "metrics.jsonl"
    assert metrics_path.exists()
    train_records = _training_metric_records(metrics_path)
    assert train_records, (
        "At least one step after skipping shift-empty batch (first batch has 0 supervised)"
    )
    for record in train_records:
        raw = record.get("train_loss_raw")
        ema = record.get("train_loss_ema")
        assert raw == raw and not math.isnan(raw), "train_loss_raw must never be NaN"
        assert ema == ema and not math.isnan(ema), "train_loss_ema must never be NaN"


# --- Tests: token budget semantics + StopIteration recycle ---


def test_trainer_max_tokens_to_train_terminates_deterministically(
    tiny_neox_model,
    fake_tokenizer_for_neox,
    tmp_path: Path,
):
    """When max_tokens_to_train is small (e.g. 1), training stops after budget is reached.

    Regression: Token budget is checked at loop start; can overshoot by one microbatch.
    Verify training terminates and produces at least one metrics record.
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
        max_tokens_to_train=1,
        checkpoint_every_optimizer_steps=100,
        eval_every_optimizer_steps=None,
        max_validation_batches=None,
    )
    config.validate()

    run_dir = tmp_path / "run_token_budget"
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

    metrics_path = run_dir / "metrics.jsonl"
    assert metrics_path.exists()
    train_records = _training_metric_records(metrics_path)
    assert train_records, "At least one training metrics record after token-budget stop"
    rec = train_records[0]
    assert "tokens_seen" in rec
    assert rec["tokens_seen"] >= 1


def test_trainer_max_optimizer_steps_stops_after_exact_step_budget(
    tiny_neox_model,
    fake_tokenizer_for_neox,
    tmp_path: Path,
):
    """Step budget stops after the requested number of completed optimizer updates."""
    policy = get_trainable_parameter_policy("mlp_w_down_only")
    policy.apply_to_model(tiny_neox_model)
    model = tiny_neox_model.to("cpu")
    tokenizer = fake_tokenizer_for_neox

    source = _InMemoryDocumentSource(["ab", "cd", "ef", "gh"])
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
        max_tokens_to_train=0,
        max_optimizer_steps=3,
        checkpoint_every_optimizer_steps=100,
        eval_every_optimizer_steps=None,
        max_validation_batches=None,
    )
    config.validate()

    run_dir = tmp_path / "run_step_budget"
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

    metrics_path = run_dir / "metrics.jsonl"
    train_records = _training_metric_records(metrics_path)
    assert [rec["step"] for rec in train_records] == [1, 2, 3]


def test_trainer_stops_at_earlier_of_token_and_step_budgets(
    tiny_neox_model,
    fake_tokenizer_for_neox,
    tmp_path: Path,
):
    """When both budgets are set, trainer stops at the earlier completed limit."""
    policy = get_trainable_parameter_policy("mlp_w_down_only")
    policy.apply_to_model(tiny_neox_model)
    model = tiny_neox_model.to("cpu")
    tokenizer = fake_tokenizer_for_neox

    source = _InMemoryDocumentSource(["ab", "cd", "ef", "gh"])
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
        max_tokens_to_train=1,
        max_optimizer_steps=5,
        checkpoint_every_optimizer_steps=100,
        eval_every_optimizer_steps=None,
        max_validation_batches=None,
    )
    config.validate()

    run_dir = tmp_path / "run_token_vs_step_budget"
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

    metrics_path = run_dir / "metrics.jsonl"
    train_records = _training_metric_records(metrics_path)
    assert len(train_records) == 1
    assert train_records[0]["step"] == 1
    assert train_records[0]["tokens_seen"] >= 1


# --- No unintended trainables ---


def test_trainer_forbidden_params_zero_grad_throughout_training(
    tiny_neox_model,
    fake_tokenizer_for_neox,
    tmp_path: Path,
) -> None:
    """Forbidden params never receive gradients; only W_down (or LoRA) has non-zero grad after backward."""
    policy = get_trainable_parameter_policy("mlp_w_down_only")
    policy.apply_to_model(tiny_neox_model)
    model = tiny_neox_model
    tokenizer = fake_tokenizer_for_neox
    model = model.to("cpu")

    expected_trainable = {
        name for name, p in model.named_parameters() if p.requires_grad
    }

    source = _InMemoryDocumentSource(["ab", "cd", "ef", "xy"])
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
        checkpoint_every_optimizer_steps=10,
        eval_every_optimizer_steps=None,
        max_validation_batches=None,
    )
    config.validate()

    run_dir = tmp_path / "run_forbidden"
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

    # One more forward+backward so we can inspect grads (trainer zero_grads after step)
    device = next(model.parameters()).device
    batch = next(iter(train_loader))
    batch = {k: v.to(device) for k, v in batch.items()}
    model.train()
    outputs = model(**batch)
    outputs.loss.backward()

    for name, p in model.named_parameters():
        if name not in expected_trainable:
            if p.grad is not None:
                max_grad = p.grad.abs().max().item()
                assert max_grad < 1e-12, (
                    f"Frozen param {name!r} has non-zero grad (max={max_grad})"
                )


def test_optimizer_param_groups_only_contain_trainable_params(
    tiny_neox_model,
    fake_tokenizer_for_neox,
    tmp_path: Path,
) -> None:
    """Optimizer param_groups contain exactly the parameters with requires_grad=True."""
    policy = get_trainable_parameter_policy("mlp_w_down_only")
    policy.apply_to_model(tiny_neox_model)
    model = tiny_neox_model
    tokenizer = fake_tokenizer_for_neox
    model = model.to("cpu")

    expected_trainable_ids = {id(p) for p in model.parameters() if p.requires_grad}

    source = _InMemoryDocumentSource(["ab", "cd"])
    builder = DocumentBlockBuilder(
        tokenizer=tokenizer,
        context_length_tokens=4,
        append_eos_to_each_document=True,
        pack_documents_into_blocks=False,
    )
    dataset = CausalLmBlockDataset(source, builder, split_name="train")
    DataLoader(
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
        max_tokens_to_train=32,
        checkpoint_every_optimizer_steps=100,
        eval_every_optimizer_steps=None,
        max_validation_batches=None,
    )
    config.validate()

    run_dir = tmp_path / "run_opt"
    RunArtifactWriter(run_dir)
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=1e-4)

    optimizer_param_ids = {
        id(p) for group in optimizer.param_groups for p in group["params"]
    }
    assert optimizer_param_ids == expected_trainable_ids, (
        f"Optimizer param groups do not match trainable params: "
        f"optimizer has {len(optimizer_param_ids)}, expected {len(expected_trainable_ids)}"
    )


def test_trainer_stop_iteration_recycles_dataloader(
    tiny_neox_model,
    fake_tokenizer_for_neox,
    tmp_path: Path,
):
    """When dataloader exhausts (StopIteration), trainer reinitializes and continues.

    Regression: Trainer must recycle iterator on StopIteration; otherwise training
    would crash on first epoch end. Use dataset yielding exactly 1 batch per epoch.
    """
    policy = get_trainable_parameter_policy("mlp_w_down_only")
    policy.apply_to_model(tiny_neox_model)
    model = tiny_neox_model
    tokenizer = fake_tokenizer_for_neox
    model = model.to("cpu")

    # Single short doc -> 1 block -> 1 batch per "epoch". After 1 batch, StopIteration.
    source = _InMemoryDocumentSource(["x"])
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
        gradient_accumulation_steps=1,
        max_tokens_to_train=50,
        checkpoint_every_optimizer_steps=100,
        eval_every_optimizer_steps=None,
        max_validation_batches=None,
    )
    config.validate()

    run_dir = tmp_path / "run_recycle"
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

    metrics_path = run_dir / "metrics.jsonl"
    assert metrics_path.exists()
    lines = [ln for ln in metrics_path.read_text().strip().split("\n") if ln]
    assert len(lines) >= 2, (
        "Multiple metrics records: dataloader recycled across epochs"
    )


def test_token_budget_reached_mid_accumulation_drops_the_partial_window(
    tiny_neox_model,
    fake_tokenizer_for_neox,
    tmp_path: Path,
):
    """Pin the stop/count semantics behind the archived 999,761-token mixture logs.

    The budget is checked before each microbatch. If it is reached on a microbatch
    that does not complete an accumulation window, training stops without applying
    or logging that window: the last logged ``tokens_seen`` stays below the budget
    while the final restart state has already counted the dropped microbatch.
    """
    from training.restart_state import load_restart_state
    from training.run_layout_compat import list_checkpoint_dirs

    policy = get_trainable_parameter_policy("mlp_w_down_only")
    policy.apply_to_model(tiny_neox_model)
    model = tiny_neox_model.to("cpu")
    tokenizer = fake_tokenizer_for_neox

    source = _InMemoryDocumentSource(["ab", "cd", "ef", "gh", "ij", "kl"])
    builder = DocumentBlockBuilder(
        tokenizer=tokenizer,
        context_length_tokens=4,
        append_eos_to_each_document=True,
        pack_documents_into_blocks=False,
    )
    dataset = CausalLmBlockDataset(source, builder, split_name="train")
    per_block = [
        sum(1 for label in block["labels"][1:] if label != -100) for block in dataset
    ]
    assert len(set(per_block)) == 1 and per_block[0] > 0
    targets = per_block[0]
    budget = 2 * targets + 1  # crossed by the third microbatch, mid-window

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
        gradient_accumulation_steps=2,
        max_tokens_to_train=budget,
        checkpoint_every_optimizer_steps=100,
        eval_every_optimizer_steps=None,
        max_validation_batches=None,
    )
    config.validate()

    run_dir = tmp_path / "run_budget_mid_window"
    trainer = CausalLmTrainer(
        model=model,
        train_dataloader=DataLoader(dataset, batch_size=1, collate_fn=_collate_blocks),
        optimizer=torch.optim.AdamW(
            [p for p in model.parameters() if p.requires_grad], lr=1e-4
        ),
        config=config,
        artifact_writer=RunArtifactWriter(run_dir),
        tokenizer=tokenizer,
    )
    trainer.train()

    train_records = _training_metric_records(run_dir / "metrics.jsonl")
    assert [r["step"] for r in train_records] == [1]
    assert train_records[-1]["tokens_seen"] == 2 * targets < budget

    checkpoints = list_checkpoint_dirs(run_dir)
    assert [name for name, _path in checkpoints] == ["step_1"]
    restart = load_restart_state(checkpoints[-1][1] / "restart_state.pt")
    assert restart.step == 1
    assert restart.tokens_seen == 3 * targets >= budget
    assert restart.microbatches_consumed_total == 3
