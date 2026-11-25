"""Offline regression checks for observable, unchanged nonfinite-loss filtering."""

from __future__ import annotations

import itertools
import json
import math
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from torch.utils.data import DataLoader

from training.run_artifact_writer import RunArtifactWriter
from training.run_config import RunConfig
from training.trainer import CausalLmTrainer, _collate_blocks


class _ScriptedLossModel(torch.nn.Module):
    def __init__(self, losses: list[float | None]) -> None:
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor(1.0))
        self.losses = iter(losses)
        self.forward_calls = 0

    def forward(self, **batch) -> SimpleNamespace:
        del batch
        self.forward_calls += 1
        value = next(self.losses)
        loss = None if value is None else self.weight.square() * value
        return SimpleNamespace(loss=loss)


def _block(labels: list[int]) -> dict[str, list[int]]:
    return {
        "input_ids": [1, 2, 3, 4],
        "attention_mask": [1, 1, 1, 1],
        "labels": labels,
    }


def _examples(include_skipped: bool):
    losses = [2.0, 4.0]
    blocks = [
        _block([-100, 2, -100, -100]),
        _block([-100, 2, 3, 4]),
    ]
    if include_skipped:
        losses = [
            float("nan"),
            float("inf"),
            -float("inf"),
            float("nan"),
            float("nan"),
            *losses,
        ]
        blocks = [
            _block([-100, 2, 3, -100]),
            _block([-100, 2, 3, -100]),
            _block([-100, 2, 3, -100]),
            _block([-100, -100, -100, -100]),
            # A label at position zero is not a supervised causal target.
            _block([1, -100, -100, -100]),
            *blocks,
        ]
    return losses, blocks


def _make_trainer(tmp_path: Path, losses, blocks, **config_overrides):
    config_kwargs = {
        "base_model_id": "test",
        "fine_tuning_dataset_id": "local_jsonl:unused",
        "dataset_split_name_train": "train",
        "dataset_split_name_validation": "validation",
        "context_length_tokens": 4,
        "trainable_parameter_policy": "mlp_w_down_only",
        "adaptation_method": "ff",
        "gradient_accumulation_steps": 2,
        "max_optimizer_steps": 1,
        "checkpoint_every_optimizer_steps": None,
        "eval_every_optimizer_steps": None,
        "log_grad_diagnostics": False,
        "log_token_audit": False,
        "log_param_counts": False,
        "debug_dump_decode_tokens": False,
        "debug_dump_max_events": 1,
    }
    config_kwargs.update(config_overrides)
    config = RunConfig(**config_kwargs)
    config.validate()
    model = _ScriptedLossModel(losses)
    writer = RunArtifactWriter(tmp_path / "run")
    trainer = CausalLmTrainer(
        model=model,
        train_dataloader=DataLoader(blocks, batch_size=1, collate_fn=_collate_blocks),
        optimizer=torch.optim.SGD(model.parameters(), lr=0.05),
        config=config,
        artifact_writer=writer,
        tokenizer=SimpleNamespace(save_pretrained=lambda path: None),
    )
    return trainer, model, writer


def _records(writer: RunArtifactWriter) -> list[dict]:
    if not writer.metrics_path.exists():
        return []
    records = [
        json.loads(line) for line in writer.metrics_path.read_text().splitlines()
    ]
    # Events and ordinary metrics must remain safe for strict JSON consumers.
    json.dumps(records, allow_nan=False)
    return records


@pytest.mark.parametrize("include_skipped", [False, True])
def test_training_events_preserve_updates_and_token_accounting(
    tmp_path: Path, include_skipped: bool
) -> None:
    losses, blocks = _examples(include_skipped)
    trainer, model, writer = _make_trainer(tmp_path, losses, blocks)

    trainer.train()

    records = _records(writer)
    events = [row for row in records if row.get("event") == "nonfinite_loss_skipped"]
    expected = {
        "event": "nonfinite_loss_skipped",
        "phase": "train",
        "supervised_tokens": 2,
        "step": 0,
    }
    # All three events survive even though sample debug dumps are capped at one.
    assert events == [expected] * (3 if include_skipped else 0)
    steps = [row for row in records if "train_loss_raw" in row]
    assert len(steps) == 1
    assert steps[0]["step"] == 1
    assert steps[0]["tokens_seen"] == 4
    assert steps[0]["train_loss_raw"] == pytest.approx(3.5)
    assert steps[0]["objective_total"] == pytest.approx(3.5)
    # Two accumulated finite gradients: (4 + 8) / 2, SGD LR 0.05.
    assert model.weight.item() == pytest.approx(0.7)
    assert model.forward_calls == len(blocks)


@pytest.mark.parametrize("phase", ["validation", "control", "ood"])
@pytest.mark.parametrize("include_skipped", [False, True])
def test_evaluation_events_preserve_finite_token_weighted_aggregation(
    tmp_path: Path, phase: str, include_skipped: bool
) -> None:
    losses, blocks = _examples(include_skipped)
    # Missing loss is already ignored in evaluators, not a nonfinite-loss event.
    losses = [None, *losses]
    blocks = [_block([-100, 2, 3, 4]), *blocks]
    trainer, model, writer = _make_trainer(
        tmp_path,
        losses,
        blocks,
        control_dataset_id="local_jsonl:unused_control",
        ood_eval_datasets={"ref_wiki": "local_jsonl:unused_reference"},
    )

    with (
        patch("training.trainer.create_block_dataset_for_run", return_value=blocks),
        patch(
            "training.trainer.create_block_dataset_for_dataset_id", return_value=blocks
        ),
    ):
        if phase == "validation":
            loss, tokens = trainer.evaluate_validation_loss()
        elif phase == "control":
            loss, tokens = trainer.evaluate_control_loss()
        else:
            metrics = trainer.evaluate_ood_losses()
            loss = metrics["ood_loss_ref_wiki"]
            tokens = metrics["ood_tokens_ref_wiki"]
            assert metrics["ood_ppl_ref_wiki"] == pytest.approx(math.exp(3.5))

    assert loss == pytest.approx(3.5)
    assert tokens == 4
    assert model.training
    assert model.weight.item() == 1.0
    assert model.forward_calls == len(blocks)
    expected = {
        "event": "nonfinite_loss_skipped",
        "phase": phase,
        "supervised_tokens": 2,
    }
    if phase == "ood":
        expected["category"] = "ref_wiki"
    # Direct evaluators have no active optimizer step; do not fabricate one.
    assert _records(writer) == [expected] * (3 if include_skipped else 0)


@pytest.mark.parametrize("has_unmeasured_targets", [False, True])
def test_unavailable_and_measured_unit_perplexity_are_logged_separately(
    tmp_path: Path,
    has_unmeasured_targets: bool,
) -> None:
    losses, blocks = _examples(include_skipped=False)
    no_targets = [_block([1, -100, -100, -100])]
    measured = [_block([-100, 2, -100, -100])]
    unavailable = measured if has_unmeasured_targets else no_targets
    status = "no_finite_loss" if has_unmeasured_targets else "zero_coverage"
    trainer, _, writer = _make_trainer(
        tmp_path,
        [
            float("nan"),
            float("nan"),
            0.0,
            *losses,
            float("nan"),
            float("nan"),
            float("nan"),
            0.0,
        ],
        blocks,
        baseline_eval_at_start=True,
        eval_every_optimizer_steps=1,
        control_dataset_id="local_jsonl:unused_control",
        ood_eval_datasets={
            "empty": "local_jsonl:unused_empty",
            "perfect": "local_jsonl:unused_perfect",
        },
    )

    def probe_dataset(*, dataset_id, **kwargs):
        return measured if dataset_id == "local_jsonl:unused_perfect" else unavailable

    with (
        patch(
            "training.trainer.create_block_dataset_for_run", return_value=unavailable
        ),
        patch(
            "training.trainer.create_block_dataset_for_dataset_id",
            side_effect=probe_dataset,
        ),
    ):
        trainer.train()

    records = _records(writer)
    baseline = next(row for row in records if "baseline/val_tokens" in row)
    assert baseline == {
        "step": 0,
        "tokens_seen": 0,
        "baseline/val_loss": None,
        "baseline/val_tokens": 0.0,
        "baseline/val_ppl": None,
        "baseline/val_status": status,
    }
    evals = [row for row in records if "ood_tokens_empty" in row]
    assert [row["step"] for row in evals] == [0, 1]
    for row in evals:
        assert row["ood_tokens_empty"] == 0
        assert row["ood_loss_empty"] is None
        assert row["ood_ppl_empty"] is None
        assert row["ood_status_empty"] == status
        assert row["ood_tokens_perfect"] == 1
        assert row["ood_loss_perfect"] == 0.0
        assert row["ood_ppl_perfect"] == 1.0
        assert "ood_status_perfect" not in row

    periodic = evals[-1]
    for prefix in ("sft_val", "val", "control"):
        assert periodic[f"{prefix}_tokens"] == 0
        assert periodic[f"{prefix}_loss"] is None
        assert periodic[f"{prefix}_ppl"] is None
        assert periodic[f"{prefix}_status"] == status

    events = [row for row in records if row.get("event") == "nonfinite_loss_skipped"]
    assert [(row["phase"], row["step"]) for row in events] == (
        [("validation", 0), ("ood", 0), ("validation", 1), ("control", 1), ("ood", 1)]
        if has_unmeasured_targets
        else []
    )


def test_training_missing_loss_still_raises_without_nonfinite_event(
    tmp_path: Path,
) -> None:
    trainer, _, writer = _make_trainer(tmp_path, [None], [_block([-100, 2, 3, 4])])

    with pytest.raises(RuntimeError, match="Model did not return loss"):
        trainer.train()

    assert not any(
        row.get("event") == "nonfinite_loss_skipped" for row in _records(writer)
    )


def test_training_fails_after_a_bounded_run_of_nonfinite_batches(
    tmp_path: Path,
) -> None:
    """Skipped batches advance no stop criterion, so an endless run of them must fail."""
    trainer, model, writer = _make_trainer(
        tmp_path, itertools.repeat(float("nan")), [_block([-100, 2, 3, 4])]
    )

    with pytest.raises(RuntimeError, match="non-finite for 100 consecutive batches"):
        trainer.train()

    events = [
        row for row in _records(writer) if row.get("event") == "nonfinite_loss_skipped"
    ]
    assert len(events) == 100
    assert model.forward_calls == 100
    assert model.weight.item() == 1.0


def test_a_finite_batch_resets_the_nonfinite_run(tmp_path: Path) -> None:
    """Ninety-nine skips, one finite batch, ninety-nine more skips: no failure."""
    nan = float("nan")
    losses = [*[nan] * 99, 2.0, *[nan] * 99, 4.0]
    # One epoch of 200 blocks: an epoch boundary would flush a partial window.
    blocks = [_block([-100, 2, 3, 4])] * 200
    trainer, model, writer = _make_trainer(tmp_path, losses, blocks)

    trainer.train()

    steps = [row for row in _records(writer) if "train_loss_raw" in row]
    assert [row["step"] for row in steps] == [1]
    assert model.forward_calls == 200
