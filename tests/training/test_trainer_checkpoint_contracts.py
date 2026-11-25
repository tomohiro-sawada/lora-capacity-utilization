"""Trainer checkpoint contracts that resume relies on.

Each test drives the real trainer on a tiny CPU model and inspects the run
directory: which checkpoint the resume alias names, what a preemption writes,
and where the data cursor points.
"""

from __future__ import annotations

import dataclasses
import json
import signal
from pathlib import Path

import pytest
import torch
from torch.utils.data import DataLoader, IterableDataset
from transformers import GPTNeoXForCausalLM

from data.causal_lm_block_dataset import CausalLmBlockDataset
from data.document_packing import DocumentBlockBuilder
from data.document_source import DatasetDocumentSource
from training import preemption
from training.data_cursor import skip_blocks_from_state_dict
from training.preemption import TrainingPreempted
from training.restart_state import load_restart_state
from training.run_artifact_writer import RunArtifactWriter
from training.run_config import RunConfig
from training.run_paths import RunPaths
from training.trainer import CausalLmTrainer, _collate_blocks

DOCUMENTS = ["ab", "cd", "ef", "xy", "zz", "ww", "qr", "st"]


class _InMemoryDocumentSource(DatasetDocumentSource):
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


class _BlocksWithoutTargets(IterableDataset):
    """Yield the base blocks, masking every label of the selected block indexes."""

    def __init__(self, base: IterableDataset, masked: set[int]) -> None:
        self._base = base
        self._masked = masked

    def __iter__(self):
        for index, block in enumerate(self._base):
            if index in self._masked:
                block = {**block, "labels": [-100] * len(block["labels"])}
            yield block


def _config(**overrides) -> RunConfig:
    settings = dict(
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
        max_tokens_to_train=100_000,
        max_optimizer_steps=3,
        checkpoint_every_optimizer_steps=1,
        eval_every_optimizer_steps=None,
        max_validation_batches=None,
        random_seed=123,
    )
    settings.update(overrides)
    config = RunConfig(**settings)
    config.validate()
    return config


def _block_dataset(tokenizer, *, resume_skip_blocks: int = 0) -> CausalLmBlockDataset:
    builder = DocumentBlockBuilder(
        tokenizer=tokenizer,
        context_length_tokens=4,
        append_eos_to_each_document=True,
        pack_documents_into_blocks=False,
    )
    return CausalLmBlockDataset(
        _InMemoryDocumentSource(DOCUMENTS),
        builder,
        split_name="train",
        resume_skip_blocks=resume_skip_blocks,
    )


def _trainer(
    tmp_path: Path,
    tiny_neox_model,
    tokenizer,
    config: RunConfig,
    *,
    uid: str = "run",
    dataset: IterableDataset | None = None,
    model: GPTNeoXForCausalLM | None = None,
) -> tuple[CausalLmTrainer, RunPaths]:
    paths = RunPaths(output_root=tmp_path / "artifacts", run_uid=uid, pretty_name=uid)
    paths.mkdirs()
    if model is None:
        model = GPTNeoXForCausalLM(tiny_neox_model.config).to(torch.device("cpu"))
        model.load_state_dict(tiny_neox_model.state_dict(), strict=True)
    loader = DataLoader(
        dataset if dataset is not None else _block_dataset(tokenizer),
        batch_size=2,
        collate_fn=_collate_blocks,
    )
    trainer = CausalLmTrainer(
        model=model,
        train_dataloader=loader,
        optimizer=torch.optim.AdamW(model.parameters(), lr=1e-3),
        config=config,
        artifact_writer=RunArtifactWriter(paths),
        tokenizer=tokenizer,
    )
    return trainer, paths


def _step_dirs(paths: RunPaths) -> list[str]:
    return sorted(p.name for p in (paths.checkpoints_dir / "step").iterdir())


def _restart_state(paths: RunPaths, step: int):
    return load_restart_state(paths.step_checkpoint_dir(step) / "restart_state.pt")


def _step_losses(paths: RunPaths) -> dict[int, float]:
    rows = [
        json.loads(line)
        for line in (paths.metrics_dir / "train.jsonl").read_text().splitlines()
        if line
    ]
    return {
        row["step"]: row["train_loss_raw"]
        for row in rows
        if "train_loss_raw" in row and "lr" in row
    }


@pytest.fixture
def request_preemption_after_step(monkeypatch):
    """Raise the preemption flag once the given optimizer step has been logged."""
    preemption.reset_preemption_flag()
    append_metrics = RunArtifactWriter.append_metrics

    def arm(step: int) -> None:
        def append_then_signal(self, record):
            append_metrics(self, record)
            if record.get("step") == step and "train_loss_raw" in record:
                preemption._handler(signal.SIGTERM, None)

        monkeypatch.setattr(RunArtifactWriter, "append_metrics", append_then_signal)

    yield arm
    preemption.reset_preemption_flag()


def test_final_checkpoint_is_promoted_off_the_alias_cadence(
    tiny_neox_model, fake_tokenizer_for_neox, tmp_path
):
    """The last checkpoint of a run is the one to resume from, whatever the cadence."""
    config = _config(
        checkpoint_every_optimizer_steps=100,
        resume_checkpoint_every_optimizer_steps=100,
    )
    trainer, paths = _trainer(
        tmp_path, tiny_neox_model, fake_tokenizer_for_neox, config
    )

    trainer.train()

    assert _step_dirs(paths) == ["000003"]
    alias = paths.checkpoints_dir / "resume" / "latest"
    assert alias.resolve() == paths.step_checkpoint_dir(3).resolve()


def test_last_periodic_checkpoint_is_promoted_off_the_alias_cadence(
    tiny_neox_model, fake_tokenizer_for_neox, tmp_path
):
    """The run ends on a periodic checkpoint that the alias cadence skipped."""
    config = _config(
        checkpoint_every_optimizer_steps=1,
        resume_checkpoint_every_optimizer_steps=100,
    )
    trainer, paths = _trainer(
        tmp_path, tiny_neox_model, fake_tokenizer_for_neox, config
    )

    trainer.train()

    assert _step_dirs(paths) == ["000001", "000002", "000003"]
    alias = paths.checkpoints_dir / "resume" / "latest"
    assert alias.resolve() == paths.step_checkpoint_dir(3).resolve()


def test_preemption_between_checkpoints_writes_and_promotes_one(
    tiny_neox_model, fake_tokenizer_for_neox, tmp_path, request_preemption_after_step
):
    config = _config(
        max_optimizer_steps=4,
        checkpoint_every_optimizer_steps=100,
        resume_checkpoint_every_optimizer_steps=100,
    )
    trainer, paths = _trainer(
        tmp_path, tiny_neox_model, fake_tokenizer_for_neox, config
    )
    request_preemption_after_step(2)

    with pytest.raises(TrainingPreempted):
        trainer.train()

    assert _step_dirs(paths) == ["000002"]
    checkpoint = paths.step_checkpoint_dir(2)
    assert json.loads((checkpoint / "meta.json").read_text())["preemption"] is True
    assert load_restart_state(checkpoint / "restart_state.pt").step == 2
    alias = paths.checkpoints_dir / "resume" / "latest"
    assert alias.resolve() == checkpoint.resolve()


def test_preemption_at_a_checkpoint_step_does_not_rewrite_it(
    tiny_neox_model,
    fake_tokenizer_for_neox,
    tmp_path,
    monkeypatch,
    request_preemption_after_step,
):
    """A complete periodic checkpoint must not be reopened by the preemption save."""
    config = _config(
        max_optimizer_steps=4,
        checkpoint_every_optimizer_steps=1,
        resume_checkpoint_every_optimizer_steps=100,
    )
    trainer, paths = _trainer(
        tmp_path, tiny_neox_model, fake_tokenizer_for_neox, config
    )
    saved_steps: list[int] = []
    save_checkpoint = RunArtifactWriter.save_checkpoint

    def record_save(self, *, step, **kwargs):
        saved_steps.append(step)
        return save_checkpoint(self, step=step, **kwargs)

    monkeypatch.setattr(RunArtifactWriter, "save_checkpoint", record_save)
    request_preemption_after_step(2)

    with pytest.raises(TrainingPreempted):
        trainer.train()

    assert saved_steps == [1, 2]
    checkpoint = paths.step_checkpoint_dir(2)
    assert "preemption" not in json.loads((checkpoint / "meta.json").read_text())
    assert load_restart_state(checkpoint / "restart_state.pt").step == 2
    # The alias cadence skipped this checkpoint; the preemption still names it.
    alias = paths.checkpoints_dir / "resume" / "latest"
    assert alias.resolve() == checkpoint.resolve()
    events = [
        json.loads(line)
        for line in (paths.metrics_dir / "train.jsonl").read_text().splitlines()
        if line
    ]
    assert [e["step"] for e in events if e.get("event") == "preemption_checkpoint"] == [
        2
    ]


def test_data_cursor_counts_batches_that_had_no_targets(
    tiny_neox_model, fake_tokenizer_for_neox, tmp_path
):
    """The cursor is the number of blocks pulled, so resume skips exactly those.

    The second micro-batch (blocks 2 and 3) has no supervised target and takes
    no optimizer step. Step 2 therefore ends after six blocks were pulled.
    """
    dataset = _BlocksWithoutTargets(_block_dataset(fake_tokenizer_for_neox), {2, 3})
    config = _config(max_optimizer_steps=2)
    trainer, paths = _trainer(
        tmp_path, tiny_neox_model, fake_tokenizer_for_neox, config, dataset=dataset
    )

    trainer.train()

    cursors = {
        step: skip_blocks_from_state_dict(
            load_restart_state(
                paths.step_checkpoint_dir(step) / "restart_state.pt"
            ).data_cursor_state
        )
        for step in (1, 2)
    }
    assert cursors == {1: 2, 2: 6}


def test_restart_state_appears_only_when_fully_written(tmp_path, monkeypatch):
    """Resume reads the presence of restart_state.pt as a complete checkpoint.

    A save that dies midway must leave neither a partial new file nor a damaged
    earlier one.
    """
    import random

    from training import restart_state

    state = restart_state.TrainerRestartState(
        step=1,
        tokens_seen=8,
        completed_epochs=0,
        microbatches_consumed_total=1,
        optimizer_state_dict={},
        lr_scheduler_state_dict=None,
        ema_value=None,
        last_checkpointed_step=1,
        python_rng_state=random.getstate(),
        torch_rng_state=torch.get_rng_state(),
        cuda_rng_state_all=None,
    )
    existing = tmp_path / "step_1" / "restart_state.pt"
    restart_state.save_restart_state(existing, state)
    complete = existing.read_bytes()

    def die_midway(obj, target, *args, **kwargs):
        Path(target).write_bytes(b"partial")
        raise RuntimeError("killed during save")

    monkeypatch.setattr(restart_state.torch, "save", die_midway)
    fresh = tmp_path / "step_2" / "restart_state.pt"
    for path in (existing, fresh):
        with pytest.raises(RuntimeError, match="killed during save"):
            restart_state.save_restart_state(path, state)
    assert existing.read_bytes() == complete
    assert not fresh.exists()


def test_data_cursor_is_a_position_within_the_current_epoch(
    tiny_neox_model, fake_tokenizer_for_neox, tmp_path
):
    """Eight blocks make four steps per epoch; steps 5 and 6 are in epoch two."""
    config = _config(
        max_optimizer_steps=6, max_epochs=3, epoch_boundary_behavior="count_and_stop"
    )
    trainer, paths = _trainer(
        tmp_path, tiny_neox_model, fake_tokenizer_for_neox, config
    )

    trainer.train()

    observed = {
        step: (
            _restart_state(paths, step).completed_epochs,
            skip_blocks_from_state_dict(_restart_state(paths, step).data_cursor_state),
        )
        for step in (4, 5, 6)
    }
    assert observed == {4: (0, 8), 5: (1, 2), 6: (1, 4)}


def test_resume_in_a_later_epoch_matches_the_uninterrupted_run(
    tiny_neox_model, fake_tokenizer_for_neox, tmp_path
):
    """Resume inside epoch two, cross into epoch three, and compare every step."""
    config = _config(
        max_optimizer_steps=10, max_epochs=6, epoch_boundary_behavior="count_and_stop"
    )
    reference, reference_paths = _trainer(
        tmp_path, tiny_neox_model, fake_tokenizer_for_neox, config, uid="reference"
    )
    reference.train()
    expected = _step_losses(reference_paths)
    assert sorted(expected) == list(range(1, 11))

    state = _restart_state(reference_paths, 5)
    resumed_model = GPTNeoXForCausalLM.from_pretrained(
        reference_paths.step_checkpoint_dir(5)
    ).to(torch.device("cpu"))
    resumed, resumed_paths = _trainer(
        tmp_path,
        tiny_neox_model,
        fake_tokenizer_for_neox,
        config,
        uid="resumed",
        model=resumed_model,
        dataset=_block_dataset(
            fake_tokenizer_for_neox,
            resume_skip_blocks=skip_blocks_from_state_dict(state.data_cursor_state),
        ),
    )
    resumed.train(resume_state=state)

    observed = _step_losses(resumed_paths)
    assert sorted(observed) == [6, 7, 8, 9, 10]
    for step, loss in observed.items():
        assert loss == pytest.approx(expected[step], rel=1e-6), step


def test_resume_without_a_stream_cursor_keeps_epoch_and_cursor_bookkeeping(
    tiny_neox_model, fake_tokenizer_for_neox, tmp_path
):
    """A restart state with no cursor replays the stream; its counters must not drift."""
    config = _config(
        max_optimizer_steps=10, max_epochs=6, epoch_boundary_behavior="count_and_stop"
    )
    reference, reference_paths = _trainer(
        tmp_path, tiny_neox_model, fake_tokenizer_for_neox, config, uid="reference"
    )
    reference.train()
    expected = _step_losses(reference_paths)

    def bookkeeping(paths: RunPaths) -> dict[int, tuple[int, int]]:
        return {
            step: (
                _restart_state(paths, step).completed_epochs,
                skip_blocks_from_state_dict(
                    _restart_state(paths, step).data_cursor_state
                ),
            )
            for step in range(6, 11)
        }

    # Eight blocks make four steps per epoch: step 5 is the first of epoch two.
    assert bookkeeping(reference_paths) == {
        6: (1, 4),
        7: (1, 6),
        8: (1, 8),
        9: (2, 2),
        10: (2, 4),
    }
    state = dataclasses.replace(
        _restart_state(reference_paths, 5), data_cursor_state=None
    )
    resumed_model = GPTNeoXForCausalLM.from_pretrained(
        reference_paths.step_checkpoint_dir(5)
    ).to(torch.device("cpu"))
    resumed, resumed_paths = _trainer(
        tmp_path,
        tiny_neox_model,
        fake_tokenizer_for_neox,
        config,
        uid="resumed",
        model=resumed_model,
    )
    resumed.train(resume_state=state)

    observed = _step_losses(resumed_paths)
    assert sorted(observed) == [6, 7, 8, 9, 10]
    for step, loss in observed.items():
        assert loss == pytest.approx(expected[step], rel=1e-6), step
    assert bookkeeping(resumed_paths) == bookkeeping(reference_paths)


def test_dataset_pins_reach_the_control_and_probe_loaders(
    tiny_neox_model, fake_tokenizer_for_neox, tmp_path, monkeypatch
):
    """Evaluation streams are loaded at the same pinned revisions as training."""
    pins = {"openai/gsm8k": "a" * 40}
    config = _config(
        dataset_revisions=pins,
        control_dataset_id="openai/gsm8k",
        ood_eval_datasets={"gsm8k": "openai/gsm8k"},
    )
    trainer, _ = _trainer(tmp_path, tiny_neox_model, fake_tokenizer_for_neox, config)
    requested: list[tuple[str, dict | None]] = []

    def record(**kwargs):
        requested.append((kwargs["dataset_id"], kwargs["dataset_revisions"]))
        return _block_dataset(fake_tokenizer_for_neox)

    monkeypatch.setattr("training.trainer.create_block_dataset_for_dataset_id", record)

    trainer._control_loss_measurement(step=0)
    trainer.evaluate_ood_losses(step=0)

    assert requested == [("openai/gsm8k", pins), ("openai/gsm8k", pins)]
