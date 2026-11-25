"""Integration tests for LoRA: training → checkpoint → read adapter → SVD rank invariant.

These tests verify algorithmic invariants (e.g., induced ΔW has rank ≤ r) by running
a short LoRA training loop on CPU, saving the adapter, and asserting on singular values.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path

import pytest
import safetensors.torch
import torch
from torch.utils.data import DataLoader

from data.causal_lm_block_dataset import CausalLmBlockDataset
from data.document_packing import DocumentBlockBuilder
from data.document_source import DatasetDocumentSource
from model.lora_factor_views import iter_lora_factor_views
from model.lora_factory import apply_lora, apply_lora_to_w_down
from model.trainable_parameter_policy import get_trainable_parameter_policy
from training.run_artifact_writer import RunArtifactWriter
from training.run_config import RunConfig
from training.trainer import CausalLmTrainer, _collate_blocks

pytestmark = pytest.mark.integration_slow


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

    def iter_serialized_documents(self, split_name: str) -> Iterator[str]:
        del split_name
        yield from self._documents

    def get_document_stratum(self, example: dict) -> None:
        del example
        return None


def _find_first_step_checkpoint(checkpoints_dir: Path) -> Path | None:
    """Return first step checkpoint dir (legacy: step_N; new: step/NNNNNN)."""
    step_subdir = checkpoints_dir / "step"
    if step_subdir.is_dir():
        subs = sorted(d for d in step_subdir.iterdir() if d.is_dir())
        return subs[0] if subs else None
    # Legacy: step_1, step_2, ...
    step_dirs = sorted(
        d
        for d in checkpoints_dir.iterdir()
        if d.is_dir() and d.name.startswith("step_")
    )
    return step_dirs[0] if step_dirs else None


def _saved_neox_w_down_updates(checkpoint_dir: Path, model_config, *, rank: int):
    """Read this fixture's two NeoX adapter pairs, not an offline analysis format."""
    adapter_config = json.loads((checkpoint_dir / "adapter_config.json").read_text())
    assert adapter_config["r"] == rank
    assert adapter_config["lora_alpha"] == 8.0
    assert set(adapter_config["target_modules"]) == {"dense_4h_to_h"}
    tensors = safetensors.torch.load_file(
        str(checkpoint_dir / "adapter_model.safetensors")
    )
    module_names = [
        f"gpt_neox.layers.{i}.mlp.dense_4h_to_h"
        for i in range(model_config.num_hidden_layers)
    ]
    assert len(module_names) == 2
    assert set(tensors) == {
        f"base_model.model.{name}.lora_{factor}.weight"
        for name in module_names
        for factor in ("A", "B")
    }
    updates = []
    for name in module_names:
        a = tensors[f"base_model.model.{name}.lora_A.weight"]
        b = tensors[f"base_model.model.{name}.lora_B.weight"]
        assert a.shape == (rank, model_config.intermediate_size)
        assert b.shape == (model_config.hidden_size, rank)
        updates.append((f"{name}.weight", a, b, adapter_config["lora_alpha"] / rank))
    return updates


def test_lora_training_checkpoint_matches_live_factors(
    tiny_neox_model,
    fake_tokenizer_for_neox,
    tmp_path: Path,
) -> None:
    """Training saves every W_down adapter pair with the live values and scaling."""
    lora_rank = 4
    peft_model = apply_lora_to_w_down(
        tiny_neox_model,
        lora_rank=lora_rank,
        lora_alpha=8.0,
        lora_dropout=0.0,
    )
    tokenizer = fake_tokenizer_for_neox
    device = torch.device("cpu")
    peft_model = peft_model.to(device)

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
        adaptation_method="lora",
        lora_rank=lora_rank,
        lora_alpha=8.0,
        lora_dropout=0.0,
        micro_batch_size_sequences=2,
        gradient_accumulation_steps=1,
        # One optimizer step is sufficient for this checkpoint readability assertion.
        max_tokens_to_train=4,
        checkpoint_every_optimizer_steps=1,
        eval_every_optimizer_steps=None,
        max_validation_batches=None,
    )
    config.validate()

    run_dir = tmp_path / "run_lora"
    artifact_writer = RunArtifactWriter(run_dir)
    trainable = [p for p in peft_model.parameters() if p.requires_grad]
    optimizer = torch.optim.SGD(trainable, lr=0.01)

    trainer = CausalLmTrainer(
        model=peft_model,
        train_dataloader=train_loader,
        optimizer=optimizer,
        config=config,
        artifact_writer=artifact_writer,
        tokenizer=tokenizer,
    )
    trainer.train()

    checkpoints_dir = run_dir / "checkpoints"
    assert checkpoints_dir.exists(), "Checkpoints dir should exist"
    ckpt_dir = _find_first_step_checkpoint(checkpoints_dir)
    assert ckpt_dir is not None, "At least one step checkpoint should be saved"

    updates = _saved_neox_w_down_updates(ckpt_dir, peft_model.config, rank=lora_rank)
    live = {view.base_weight_name: view for view in iter_lora_factor_views(peft_model)}
    assert set(live) == {name for name, *_ in updates}
    for base_name, lora_a, lora_b, scaling in updates:
        view = live[base_name]
        torch.testing.assert_close(lora_a, view.lora_a, atol=0, rtol=0)
        torch.testing.assert_close(lora_b, view.lora_b, atol=0, rtol=0)
        assert view.scaling == scaling


def test_lora_induced_update_has_rank_at_most_r(
    tiny_neox_model,
    fake_tokenizer_for_neox,
    tmp_path: Path,
) -> None:
    """Train LoRA, save checkpoint, compute SVD of ΔW; assert rank(ΔW) ≤ r.

    Algorithmic invariant: ΔW = (α/r) B A has rank at most r, so s_{r+1} ≈ 0.
    """
    torch.manual_seed(42)
    lora_rank = 4
    peft_model = apply_lora_to_w_down(
        tiny_neox_model,
        lora_rank=lora_rank,
        lora_alpha=8.0,
        lora_dropout=0.0,
    )
    tokenizer = fake_tokenizer_for_neox
    device = torch.device("cpu")
    peft_model = peft_model.to(device)

    source = _InMemoryDocumentSource(["ab", "cd", "ef", "xy", "zz", "ww"])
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
        adaptation_method="lora",
        lora_rank=lora_rank,
        lora_alpha=8.0,
        lora_dropout=0.0,
        micro_batch_size_sequences=2,
        gradient_accumulation_steps=1,
        # Rank(BA) <= r is structural; one trained step is enough to exercise the path.
        max_tokens_to_train=4,
        checkpoint_every_optimizer_steps=1,
        eval_every_optimizer_steps=None,
        max_validation_batches=None,
        random_seed=42,
    )
    config.validate()

    run_dir = tmp_path / "run_lora_rank"
    artifact_writer = RunArtifactWriter(run_dir)
    trainable = [p for p in peft_model.parameters() if p.requires_grad]
    optimizer = torch.optim.SGD(trainable, lr=0.01)

    trainer = CausalLmTrainer(
        model=peft_model,
        train_dataloader=train_loader,
        optimizer=optimizer,
        config=config,
        artifact_writer=artifact_writer,
        tokenizer=tokenizer,
    )
    trainer.train()

    checkpoints_dir = run_dir / "checkpoints"
    ckpt_dir = _find_first_step_checkpoint(checkpoints_dir)
    assert ckpt_dir is not None

    updates = _saved_neox_w_down_updates(ckpt_dir, peft_model.config, rank=lora_rank)
    rtol_small = 1e-3  # s_{r+1} <= rtol * s_1
    atol_small = 1e-5

    for base_name, lora_a, lora_b, scaling in updates:
        # Use the full dense spectrum: a reduced rank-r SVD cannot test s_{r+1}.
        delta = scaling * (lora_b.double() @ lora_a.double())
        svals = torch.linalg.svdvals(delta)
        assert torch.isfinite(svals).all()
        assert svals.numel() > lora_rank
        s1 = svals[0].item()
        assert s1 > 0.0, f"Training should produce a nonzero update for {base_name}"
        s_r_plus_1 = svals[lora_rank].item()
        threshold = atol_small + rtol_small * max(s1, 1e-10)
        assert s_r_plus_1 <= threshold, (
            f"rank(ΔW) must be ≤ {lora_rank}: s_{{r+1}}={s_r_plus_1:.2e} > {threshold:.2e} "
            f"(s_1={s1:.2e}) for {base_name}"
        )


def test_lora_penalty_enabled_run_logs_objective_and_rank_metrics(
    tiny_neox_model,
    fake_tokenizer_for_neox,
    tmp_path: Path,
) -> None:
    """Penalty-enabled LoRA run completes and metrics include objective_total, rank_penalty, rank_penalty_type."""
    lora_rank = 4
    peft_model = apply_lora_to_w_down(
        tiny_neox_model,
        lora_rank=lora_rank,
        lora_alpha=8.0,
        lora_dropout=0.0,
    )
    tokenizer = fake_tokenizer_for_neox
    peft_model = peft_model.to("cpu")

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

    # Fast path: this test only checks objective logging, not rank diagnostics.
    config = RunConfig(
        base_model_id="test",
        fine_tuning_dataset_id="local_jsonl:test",
        dataset_split_name_train="train",
        dataset_split_name_validation="validation",
        context_length_tokens=4,
        trainable_parameter_policy="mlp_w_down_only",
        adaptation_method="lora",
        lora_rank=lora_rank,
        lora_alpha=8.0,
        lora_dropout=0.0,
        rank_penalty_type="entropy",
        rank_penalty_weight=0.01,
        rank_penalty_targets="all_lora_modules",
        record_rank_metrics=False,
        rank_metric_every_optimizer_steps=None,
        micro_batch_size_sequences=2,
        gradient_accumulation_steps=1,
        # This test only needs one log record with objective/rank-penalty fields.
        max_tokens_to_train=4,
        checkpoint_every_optimizer_steps=None,
        eval_every_optimizer_steps=None,
        max_validation_batches=None,
    )
    config.validate()

    run_dir = tmp_path / "run_lora_penalty"
    artifact_writer = RunArtifactWriter(run_dir)
    trainable = [p for p in peft_model.parameters() if p.requires_grad]
    optimizer = torch.optim.SGD(trainable, lr=0.01)

    trainer = CausalLmTrainer(
        model=peft_model,
        train_dataloader=train_loader,
        optimizer=optimizer,
        config=config,
        artifact_writer=artifact_writer,
        tokenizer=tokenizer,
    )
    trainer.train()

    metrics_path = run_dir / "metrics.jsonl"
    assert metrics_path.exists()
    records = [
        json.loads(line)
        for line in metrics_path.read_text().strip().split("\n")
        if line
    ]
    train_records = [record for record in records if "train_loss_raw" in record]
    assert train_records
    for record in train_records:
        assert "objective_total" in record
        assert "rank_penalty" in record
        assert record["rank_penalty_type"] == "entropy"
        assert record["objective_total"] == record["objective_total"]  # not NaN
        assert record["rank_penalty"] == record["rank_penalty"]  # not NaN


def test_lora_penalty_rank_diagnostics_respect_record_toggle(
    tiny_neox_model,
    fake_tokenizer_for_neox,
    tmp_path: Path,
) -> None:
    """record_rank_metrics=False omits expensive erank/nrank/srank diagnostics."""
    lora_rank = 4
    peft_model = apply_lora_to_w_down(
        tiny_neox_model,
        lora_rank=lora_rank,
        lora_alpha=8.0,
        lora_dropout=0.0,
    )
    tokenizer = fake_tokenizer_for_neox
    peft_model = peft_model.to("cpu")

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
        adaptation_method="lora",
        lora_rank=lora_rank,
        lora_alpha=8.0,
        lora_dropout=0.0,
        rank_penalty_type="entropy",
        rank_penalty_weight=0.01,
        rank_penalty_targets="all_lora_modules",
        record_rank_metrics=False,
        rank_metric_every_optimizer_steps=1,
        micro_batch_size_sequences=2,
        gradient_accumulation_steps=1,
        # Single step is enough to assert rank diagnostics are omitted.
        max_tokens_to_train=4,
        checkpoint_every_optimizer_steps=None,
        eval_every_optimizer_steps=None,
        max_validation_batches=None,
    )
    config.validate()

    run_dir = tmp_path / "run_lora_penalty_no_rank_diag"
    artifact_writer = RunArtifactWriter(run_dir)
    trainable = [p for p in peft_model.parameters() if p.requires_grad]
    optimizer = torch.optim.SGD(trainable, lr=0.01)

    trainer = CausalLmTrainer(
        model=peft_model,
        train_dataloader=train_loader,
        optimizer=optimizer,
        config=config,
        artifact_writer=artifact_writer,
        tokenizer=tokenizer,
    )
    trainer.train()

    records = [
        json.loads(line)
        for line in (run_dir / "metrics.jsonl").read_text().strip().split("\n")
        if line
    ]
    train_records = [record for record in records if "train_loss_raw" in record]
    assert train_records
    assert all("objective_total" in rec for rec in train_records)
    assert all("rank_penalty" in rec for rec in train_records)
    assert not any(
        key.startswith("erank_") or key.startswith("nrank_") or key.startswith("srank_")
        for rec in train_records
        for key in rec
    )


def test_lora_penalty_rank_diagnostics_cover_w_up_and_w_down_modules(
    tiny_neox_model,
    fake_tokenizer_for_neox,
    tmp_path: Path,
) -> None:
    """record_rank_metrics=True logs diagnostics for both targeted LoRA module kinds."""
    policy = get_trainable_parameter_policy("mlp_w_up_and_w_down")
    policy.apply_to_model(tiny_neox_model)
    peft_model = apply_lora(
        tiny_neox_model,
        target_modules=["dense_4h_to_h", "dense_h_to_4h"],
        lora_rank=4,
        lora_alpha=8.0,
        lora_dropout=0.0,
    )
    tokenizer = fake_tokenizer_for_neox
    peft_model = peft_model.to("cpu")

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
        trainable_parameter_policy="mlp_w_up_and_w_down",
        adaptation_method="lora",
        lora_rank=4,
        lora_alpha=8.0,
        lora_dropout=0.0,
        rank_penalty_type="entropy",
        rank_penalty_weight=0.01,
        rank_penalty_targets="all_lora_modules",
        record_rank_metrics=True,
        rank_metric_every_optimizer_steps=1,
        micro_batch_size_sequences=2,
        gradient_accumulation_steps=1,
        # Single step is enough to verify diagnostics include both module kinds.
        max_tokens_to_train=4,
        checkpoint_every_optimizer_steps=None,
        eval_every_optimizer_steps=None,
        max_validation_batches=None,
    )
    config.validate()

    run_dir = tmp_path / "run_lora_penalty_both_targets"
    artifact_writer = RunArtifactWriter(run_dir)
    trainable = [p for p in peft_model.parameters() if p.requires_grad]
    optimizer = torch.optim.SGD(trainable, lr=0.01)

    trainer = CausalLmTrainer(
        model=peft_model,
        train_dataloader=train_loader,
        optimizer=optimizer,
        config=config,
        artifact_writer=artifact_writer,
        tokenizer=tokenizer,
    )
    trainer.train()

    records = [
        json.loads(line)
        for line in (run_dir / "metrics.jsonl").read_text().strip().split("\n")
        if line
    ]
    assert records
    rank_keys = {
        key
        for rec in records
        for key in rec.keys()
        if key.startswith("erank_")
        or key.startswith("nrank_")
        or key.startswith("srank_")
    }
    assert rank_keys, "Expected rank diagnostics when record_rank_metrics=True."
    assert any("dense_4h_to_h" in key for key in rank_keys), (
        "Expected diagnostics for W_down LoRA modules."
    )
    assert any("dense_h_to_4h" in key for key in rank_keys), (
        "Expected diagnostics for W_up LoRA modules."
    )
    for rec in records:
        for key in rec:
            if (
                key.startswith("erank_")
                or key.startswith("nrank_")
                or key.startswith("srank_")
            ):
                val = rec[key]
                assert isinstance(val, (int, float)), f"{key} must be numeric"
                assert val == val, f"{key} must not be NaN"
                assert val != float("inf") and val != float("-inf"), (
                    f"{key} must be finite"
                )


def test_lora_entropy_penalty_with_rank_metrics_logs_finite_erank(
    tiny_neox_model,
    fake_tokenizer_for_neox,
    tmp_path: Path,
) -> None:
    """Short entropy-penalty run with record_rank_metrics=True emits finite erank_* values."""
    lora_rank = 4
    peft_model = apply_lora_to_w_down(
        tiny_neox_model,
        lora_rank=lora_rank,
        lora_alpha=8.0,
        lora_dropout=0.0,
    )
    tokenizer = fake_tokenizer_for_neox
    peft_model = peft_model.to("cpu")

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
        adaptation_method="lora",
        lora_rank=lora_rank,
        lora_alpha=8.0,
        lora_dropout=0.0,
        rank_penalty_type="entropy",
        rank_penalty_weight=0.01,
        rank_penalty_targets="all_lora_modules",
        record_rank_metrics=True,
        rank_metric_every_optimizer_steps=1,
        micro_batch_size_sequences=2,
        gradient_accumulation_steps=1,
        max_tokens_to_train=8,
        checkpoint_every_optimizer_steps=None,
        eval_every_optimizer_steps=None,
        max_validation_batches=None,
    )
    config.validate()

    run_dir = tmp_path / "run_lora_entropy_rank_metrics"
    artifact_writer = RunArtifactWriter(run_dir)
    trainable = [p for p in peft_model.parameters() if p.requires_grad]
    optimizer = torch.optim.SGD(trainable, lr=0.01)

    trainer = CausalLmTrainer(
        model=peft_model,
        train_dataloader=train_loader,
        optimizer=optimizer,
        config=config,
        artifact_writer=artifact_writer,
        tokenizer=tokenizer,
    )
    trainer.train()

    metrics_path = run_dir / "metrics.jsonl"
    assert metrics_path.exists()
    records = [
        json.loads(line)
        for line in metrics_path.read_text().strip().split("\n")
        if line
    ]
    train_records = [record for record in records if "train_loss_raw" in record]
    assert train_records, "Expected at least one training metrics record"

    erank_keys = [k for r in train_records for k in r if k.startswith("erank_")]
    assert erank_keys, (
        "Expected at least one erank_* metric when record_rank_metrics=True"
    )

    for rec in train_records:
        assert rec.get("rank_penalty_type") == "entropy"
        assert rec.get("objective_total") == rec.get("objective_total"), (
            "objective_total must not be NaN"
        )
        assert rec.get("rank_penalty") == rec.get("rank_penalty"), (
            "rank_penalty must not be NaN"
        )
        for key in rec:
            if key.startswith("erank_"):
                val = rec[key]
                assert isinstance(val, (int, float)), f"{key} must be numeric"
                assert val == val and val != float("inf") and val != float("-inf"), (
                    f"{key} must be finite, got {val}"
                )


def test_lora_step_diagnostics_emit_requested_metrics(
    tiny_neox_model,
    fake_tokenizer_for_neox,
    tmp_path: Path,
) -> None:
    """LoRA run emits gradient, clipping, update-ratio, rank, norm, and token diagnostics."""
    lora_rank = 4
    peft_model = apply_lora_to_w_down(
        tiny_neox_model,
        lora_rank=lora_rank,
        lora_alpha=8.0,
        lora_dropout=0.0,
    ).to("cpu")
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
        adaptation_method="lora",
        lora_rank=lora_rank,
        lora_alpha=8.0,
        lora_dropout=0.0,
        rank_penalty_type="entropy",
        rank_penalty_weight=0.01,
        record_rank_metrics=True,
        rank_metric_every_optimizer_steps=1,
        micro_batch_size_sequences=2,
        gradient_accumulation_steps=1,
        max_tokens_to_train=8,
        max_grad_norm=0.1,
        update_ratio_every_optimizer_steps=1,
        checkpoint_every_optimizer_steps=None,
        eval_every_optimizer_steps=None,
        max_validation_batches=None,
    )
    config.validate()

    run_dir = tmp_path / "run_lora_step_diagnostics"
    artifact_writer = RunArtifactWriter(run_dir)
    trainable = [p for p in peft_model.parameters() if p.requires_grad]
    optimizer = torch.optim.SGD(trainable, lr=0.01)

    trainer = CausalLmTrainer(
        model=peft_model,
        train_dataloader=train_loader,
        optimizer=optimizer,
        config=config,
        artifact_writer=artifact_writer,
        tokenizer=tokenizer,
    )
    trainer.train()

    records = [
        json.loads(line)
        for line in (run_dir / "metrics.jsonl").read_text().strip().split("\n")
        if line
    ]
    assert records
    train_records = [record for record in records if "train_loss_raw" in record]
    assert train_records
    record = train_records[-1]

    assert "grad/global_norm_l2" in record
    assert "grad/max_abs" in record
    assert "grad/global_norm_l2_preclip" in record
    assert "grad/global_norm_l2_postclip" in record
    assert "clip_applied" in record
    assert "update_ratio/global" in record
    assert "tokens/supervised_fraction" in record
    assert "tokens/nonpad_fraction" in record
    assert any(key.startswith("lora_norm/") for key in record)
    assert any(key.startswith("erank_") for key in record)
