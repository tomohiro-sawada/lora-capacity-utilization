"""Training checkpoints and live rank metrics agree with independent dense deltas.

FF and LoRA retain per-layer shape/norm guarantees without offline spectra files.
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
from model.lora_factory import apply_lora_to_w_down
from model.trainable_parameter_policy import get_trainable_parameter_policy
from training.run_artifact_writer import RunArtifactWriter
from training.run_config import RunConfig
from training.trainer import CausalLmTrainer, _collate_blocks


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
    step_dirs = sorted(
        d
        for d in checkpoints_dir.iterdir()
        if d.is_dir() and d.name.startswith("step_")
    )
    return step_dirs[0] if step_dirs else None


def _training_record_for_checkpoint(metrics_path: Path, checkpoint_dir: Path) -> dict:
    step = json.loads((checkpoint_dir / "meta.json").read_text())["step"]
    records = [json.loads(line) for line in metrics_path.read_text().splitlines()]
    matching = [r for r in records if "train_loss_raw" in r and r["step"] == step]
    assert len(matching) == 1
    return matching[0]


def _assert_live_rank_metrics(
    delta: torch.Tensor,
    record: dict,
    base_weight_name: str,
    *,
    eps: float,
    rank: int | None = None,
) -> None:
    """Derive expectations from dense SVD, never from training metric helpers."""
    assert delta.ndim == 2
    assert torch.isfinite(delta).all()
    svals = torch.linalg.svdvals(delta.double())
    assert svals[0] > 0, f"Expected a trained update for {base_weight_name}"
    fro_norm = delta.double().norm()
    assert svals[0] <= fro_norm + 1e-5
    torch.testing.assert_close(svals.square().sum(), fro_norm.square())

    # Live LoRA diagnostics use the rank-r spectrum, not dense numerical-zero tails.
    if rank is not None:
        svals = svals[:rank]
    svals = svals.clamp(min=eps)
    p = svals / (svals.sum() + eps)
    expected = {
        "erank": torch.exp(-(p * (p + eps).log()).sum()).item(),
        "nrank": (svals.sum() / svals[0]).item(),
        "srank": (svals.square().sum() / svals[0].square()).item(),
    }
    key = base_weight_name.replace(".", "_")[:40]
    for metric, value in expected.items():
        assert record[f"{metric}_{key}"] == pytest.approx(value, rel=1e-4, abs=1e-5)


def test_ff_checkpoint_delta_matches_live_rank_metrics(
    tiny_neox_model,
    fake_tokenizer_for_neox,
    tmp_path: Path,
) -> None:
    """Each saved FF W_down delta agrees with the same step's live diagnostics."""
    policy = get_trainable_parameter_policy("mlp_w_down_only")
    policy.apply_to_model(tiny_neox_model)
    model = tiny_neox_model
    tokenizer = fake_tokenizer_for_neox
    model = model.to("cpu")

    # Save base model before training
    base_dir = tmp_path / "base"
    model.save_pretrained(base_dir, safe_serialization=True)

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
        record_rank_metrics=True,
        rank_metric_every_optimizer_steps=1,
        ff_rank_metric_svd_device="cpu",
        micro_batch_size_sequences=2,
        gradient_accumulation_steps=1,
        max_tokens_to_train=64,
        checkpoint_every_optimizer_steps=1,
        eval_every_optimizer_steps=None,
        max_validation_batches=None,
    )
    config.validate()

    run_dir = tmp_path / "run_ff"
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

    checkpoints_dir = run_dir / "checkpoints"
    ckpt_dir = _find_first_step_checkpoint(checkpoints_dir)
    assert ckpt_dir is not None

    base = safetensors.torch.load_file(str(base_dir / "model.safetensors"))
    trained = safetensors.torch.load_file(str(ckpt_dir / "model.safetensors"))
    expected_names = {f"gpt_neox.layers.{i}.mlp.dense_4h_to_h.weight" for i in range(2)}
    assert {
        name for name in trained if name.endswith("dense_4h_to_h.weight")
    } == expected_names
    record = _training_record_for_checkpoint(artifact_writer.metrics_path, ckpt_dir)
    for name in sorted(expected_names):
        assert (
            trained[name].shape
            == base[name].shape
            == (
                model.config.hidden_size,
                model.config.intermediate_size,
            )
        )
        _assert_live_rank_metrics(
            trained[name].double() - base[name].double(),
            record,
            name,
            eps=config.rank_penalty_eps,
        )
    assert not (run_dir / "analysis").exists()


def test_lora_checkpoint_delta_matches_live_rank_metrics(
    tiny_neox_model,
    fake_tokenizer_for_neox,
    tmp_path: Path,
) -> None:
    """Saved LoRA factors reproduce live rank diagnostics for every W_down layer."""
    lora_rank = 4
    peft_model = apply_lora_to_w_down(
        tiny_neox_model,
        lora_rank=lora_rank,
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
        trainable_parameter_policy="mlp_w_down_only",
        adaptation_method="lora",
        lora_rank=lora_rank,
        lora_alpha=8.0,
        lora_dropout=0.0,
        record_rank_metrics=True,
        rank_metric_every_optimizer_steps=1,
        micro_batch_size_sequences=2,
        gradient_accumulation_steps=1,
        max_tokens_to_train=64,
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
    ckpt_dir = _find_first_step_checkpoint(checkpoints_dir)
    assert ckpt_dir is not None

    saved_config = json.loads((ckpt_dir / "adapter_config.json").read_text())
    assert saved_config["r"] == lora_rank
    assert saved_config["lora_alpha"] == config.lora_alpha
    assert set(saved_config["target_modules"]) == {"dense_4h_to_h"}
    saved = safetensors.torch.load_file(str(ckpt_dir / "adapter_model.safetensors"))
    module_names = [f"gpt_neox.layers.{i}.mlp.dense_4h_to_h" for i in range(2)]
    assert set(saved) == {
        f"base_model.model.{name}.lora_{factor}.weight"
        for name in module_names
        for factor in ("A", "B")
    }
    record = _training_record_for_checkpoint(artifact_writer.metrics_path, ckpt_dir)
    for name in module_names:
        a = saved[f"base_model.model.{name}.lora_A.weight"]
        b = saved[f"base_model.model.{name}.lora_B.weight"]
        assert a.shape == (lora_rank, peft_model.config.intermediate_size)
        assert b.shape == (peft_model.config.hidden_size, lora_rank)
        delta = (saved_config["lora_alpha"] / lora_rank) * (b.double() @ a.double())
        _assert_live_rank_metrics(
            delta,
            record,
            f"{name}.weight",
            eps=config.rank_penalty_eps,
            rank=lora_rank,
        )
    assert not (run_dir / "analysis").exists()
