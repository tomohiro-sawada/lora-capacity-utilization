"""Tests for debug dump helpers and trainer integration."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch.utils.data import DataLoader, Dataset

from training.debug_dumper import DebugDumper
from training.run_artifact_writer import RunArtifactWriter
from training.run_config import RunConfig
from training.trainer import CausalLmTrainer


class _FixedBatchDataset(Dataset[dict[str, torch.Tensor]]):
    """Small map-style dataset returning prebuilt causal-LM batches."""

    def __init__(self, batches: list[dict[str, torch.Tensor]]) -> None:
        self._batches = batches

    def __len__(self) -> int:
        return len(self._batches)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        return self._batches[index]


class _FakeTokenizer:
    pad_token_id = 0
    eos_token_id = 1

    def decode(self, ids, skip_special_tokens=False):  # noqa: ARG002
        return " ".join(str(x) for x in ids)

    def save_pretrained(self, path):  # noqa: ANN001
        Path(path).mkdir(parents=True, exist_ok=True)


class _ScheduledLossModel(torch.nn.Module):
    """Model whose loss follows a predefined schedule while remaining differentiable."""

    def __init__(self, scheduled_losses: list[float]) -> None:
        super().__init__()
        self._scheduled_losses = scheduled_losses
        self._call_idx = 0
        self.weight = torch.nn.Parameter(torch.tensor(1.0))

    def forward(self, **batch):  # noqa: ANN003
        del batch
        value = self._scheduled_losses[
            min(self._call_idx, len(self._scheduled_losses) - 1)
        ]
        self._call_idx += 1
        return SimpleNamespace(loss=self.weight * value)


def _make_batch() -> dict[str, torch.Tensor]:
    return {
        "input_ids": torch.tensor([[3, 4, 1, 0]], dtype=torch.long),
        "attention_mask": torch.tensor([[1, 1, 1, 0]], dtype=torch.long),
        "labels": torch.tensor([[3, 4, 1, -100]], dtype=torch.long),
    }


def _build_config(**overrides) -> RunConfig:
    data = dict(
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
        checkpoint_every_optimizer_steps=None,
        eval_every_optimizer_steps=None,
        max_validation_batches=None,
        max_tokens_to_train=64,
    )
    data.update(overrides)
    config = RunConfig(**data)
    config.validate()
    return config


def test_debug_dumper_enforces_cooldown_and_max_events():
    """Cooldown and max-event limits prevent unbounded dump spam."""
    dumper = DebugDumper(max_events=2, cooldown_optimizer_steps=3)
    assert dumper.should_dump(step=1)
    dumper.record_dump_written(step=1)
    assert not dumper.should_dump(step=2)
    assert not dumper.should_dump(step=3)
    assert dumper.should_dump(step=4)
    dumper.record_dump_written(step=4)
    assert not dumper.should_dump(step=10)


def test_trainer_writes_pilot_debug_dumps_for_first_n_steps(tmp_path: Path):
    """Pilot mode writes one structured dump per requested initial optimizer step."""
    dataset = _FixedBatchDataset([_make_batch(), _make_batch()])
    loader = DataLoader(dataset, batch_size=1, collate_fn=lambda rows: rows[0])
    model = _ScheduledLossModel([1.0, 1.5]).to("cpu")
    trainer = CausalLmTrainer(
        model=model,
        train_dataloader=loader,
        optimizer=torch.optim.AdamW(model.parameters(), lr=1e-3),
        config=_build_config(
            debug_dump_first_n_optimizer_steps=2,
            debug_dump_cooldown_optimizer_steps=0,
        ),
        artifact_writer=RunArtifactWriter(tmp_path / "run_pilot"),
        tokenizer=_FakeTokenizer(),
    )
    trainer.train()
    debug_dir = tmp_path / "run_pilot" / "debug_dumps"
    dumps = sorted(debug_dir.glob("*.json"))
    assert [path.name for path in dumps] == [
        "step_000001_pilot_sample.json",
        "step_000002_pilot_sample.json",
    ]


def test_trainer_writes_nonfinite_loss_dump_before_skipping_batch(tmp_path: Path):
    """A non-finite loss produces a debug artifact before the bad batch is skipped."""
    dataset = _FixedBatchDataset([_make_batch(), _make_batch()])
    loader = DataLoader(dataset, batch_size=1, collate_fn=lambda rows: rows[0])
    model = _ScheduledLossModel([float("nan"), 1.0]).to("cpu")
    trainer = CausalLmTrainer(
        model=model,
        train_dataloader=loader,
        optimizer=torch.optim.AdamW(model.parameters(), lr=1e-3),
        config=_build_config(debug_dump_cooldown_optimizer_steps=0),
        artifact_writer=RunArtifactWriter(tmp_path / "run_nonfinite"),
        tokenizer=_FakeTokenizer(),
    )
    trainer.train()
    dump_path = (
        tmp_path / "run_nonfinite" / "debug_dumps" / "step_000000_nonfinite_loss.json"
    )
    assert dump_path.exists()
    payload = json.loads(dump_path.read_text())
    assert payload["kind"] == "nonfinite_loss"


def test_trainer_writes_grad_norm_trigger_dump(tmp_path: Path):
    """Gradient diagnostics above the configured threshold trigger a sample dump."""
    dataset = _FixedBatchDataset([_make_batch()])
    loader = DataLoader(dataset, batch_size=1, collate_fn=lambda rows: rows[0])
    model = _ScheduledLossModel([1.0]).to("cpu")
    trainer = CausalLmTrainer(
        model=model,
        train_dataloader=loader,
        optimizer=torch.optim.AdamW(model.parameters(), lr=1e-3),
        config=_build_config(
            debug_trigger_grad_norm_l2=1.0,
            debug_dump_cooldown_optimizer_steps=0,
        ),
        artifact_writer=RunArtifactWriter(tmp_path / "run_grad"),
        tokenizer=_FakeTokenizer(),
    )
    with patch(
        "training.trainer.compute_grad_diagnostics",
        return_value={
            "grad/global_norm_l2": 5.0,
            "grad/max_abs": 1.0,
            "grad/nonfinite_tensors": 0.0,
            "grad/num_tensors_with_grad": 1.0,
        },
    ):
        trainer.train()
    dump_path = (
        tmp_path / "run_grad" / "debug_dumps" / "step_000001_grad_norm_trigger.json"
    )
    assert dump_path.exists()


def test_trainer_writes_loss_spike_trigger_dump(tmp_path: Path):
    """A large loss jump relative to the EMA produces a debug dump artifact."""
    dataset = _FixedBatchDataset([_make_batch(), _make_batch()])
    loader = DataLoader(dataset, batch_size=1, collate_fn=lambda rows: rows[0])
    model = _ScheduledLossModel([1.0, 20.0]).to("cpu")
    trainer = CausalLmTrainer(
        model=model,
        train_dataloader=loader,
        optimizer=torch.optim.AdamW(model.parameters(), lr=1e-3),
        config=_build_config(
            debug_trigger_loss_spike_ratio=2.0,
            debug_dump_cooldown_optimizer_steps=0,
        ),
        artifact_writer=RunArtifactWriter(tmp_path / "run_spike"),
        tokenizer=_FakeTokenizer(),
    )
    trainer.train()
    dump_path = (
        tmp_path / "run_spike" / "debug_dumps" / "step_000002_loss_spike_trigger.json"
    )
    assert dump_path.exists()
