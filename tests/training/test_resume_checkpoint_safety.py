"""Local checkpoint validation must precede model loading and artifact writes."""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path

import pytest
import torch

from scripts.training import materialize_lora_checkpoint, run_train
from training import checkpoint_materializer
from training.checkpoint_loader import apply_training_checkpoint_weights
from training.checkpoint_materializer import MaterializeError
from training.restart_state import TrainerRestartState, save_restart_state
from training.run_config import RunConfig
from training.run_paths import write_pretty_name_index


@pytest.fixture
def recipe() -> RunConfig:
    return RunConfig(
        base_model_id="org/model",
        fine_tuning_dataset_id="openai/gsm8k",
        dataset_split_name_train="train",
        dataset_split_name_validation="validation",
        context_length_tokens=8,
        trainable_parameter_policy="mlp_w_down_only",
        adaptation_method="lora",
        lora_rank=4,
        lora_alpha=8.0,
        lora_dropout=0.0,
    )


def _write_run(
    output: Path, recipe: RunConfig, *, legacy: bool = False, uid: str = "retained"
) -> tuple[Path, Path]:
    run = output / "runs" / uid
    config = run / ("config.json" if legacy else "config/resolved.json")
    config.parent.mkdir(parents=True)
    config.write_text(json.dumps(recipe.to_dict()), encoding="utf-8")
    meta = run / "meta" / "run.json"
    meta.parent.mkdir()
    meta.write_text(
        '{"status":"preempted","resume_count":0,"latest_resume_step":9}',
        encoding="utf-8",
    )
    return run, config


def _write_checkpoint(
    run: Path, *, legacy: bool = False, step: int = 1, weights: bool = True
) -> Path:
    layout = f"step_{step}" if legacy else f"step/{step:06}"
    checkpoint = run / "checkpoints" / layout
    checkpoint.mkdir(parents=True)
    (checkpoint / "adapter_config.json").write_text("{}", encoding="utf-8")
    if weights:
        # These tests stop before tensor loading, so only file presence is needed.
        (checkpoint / "adapter_model.safetensors").write_bytes(b"weights")
    (checkpoint / "meta.json").write_text(json.dumps({"step": step}), encoding="utf-8")
    save_restart_state(
        checkpoint / "restart_state.pt",
        TrainerRestartState(
            step=step,
            tokens_seen=8,
            completed_epochs=0,
            microbatches_consumed_total=1,
            optimizer_state_dict={},
            lr_scheduler_state_dict=None,
            ema_value=None,
            last_checkpointed_step=step,
            python_rng_state=random.getstate(),
            torch_rng_state=torch.get_rng_state(),
            cuda_rng_state_all=None,
        ),
    )
    return checkpoint


def _resume_cli(
    monkeypatch: pytest.MonkeyPatch, config: Path, output: Path, *selector: str
) -> None:
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_train.py",
            "--config",
            str(config),
            "--output_dir",
            str(output),
            "--run_id",
            "example",
            "--no-wandb",
            "--device",
            "cpu",
            *selector,
        ],
    )
    run_train.main()


def _files(root: Path) -> dict[Path, bytes]:
    return {path: path.read_bytes() for path in root.rglob("*") if path.is_file()}


@pytest.mark.parametrize("legacy", [False, True])
@pytest.mark.parametrize("by_index", [False, True])
def test_resume_cannot_read_another_root_and_write_a_matching_uid(
    tmp_path, monkeypatch, recipe, legacy, by_index
):
    source, config = _write_run(tmp_path / "source", recipe, legacy=legacy)
    checkpoint = _write_checkpoint(source, legacy=legacy)
    output = tmp_path / "destination"
    _write_run(output, recipe, legacy=legacy)
    if by_index:
        write_pretty_name_index(output, "example", "retained", source)
        selector = ["--resume-mode", "required"]
    else:
        selector = ["--resume-from-checkpoint", str(checkpoint)]
    before = _files(tmp_path)

    with pytest.raises(SystemExit, match="does not match the output run directory"):
        _resume_cli(monkeypatch, config, output, *selector)

    assert _files(tmp_path) == before


@pytest.mark.parametrize("explicit", [False, True])
def test_resume_does_not_follow_checkpoint_alias_to_another_run(
    tmp_path, monkeypatch, recipe, explicit
):
    output = tmp_path / "output"
    selected, config = _write_run(output, recipe)
    other, _ = _write_run(output, recipe, uid="other")
    checkpoint = _write_checkpoint(other)
    alias = selected / "checkpoints" / "resume" / "latest"
    alias.parent.mkdir(parents=True)
    alias.symlink_to(checkpoint, target_is_directory=True)
    selector = (
        ["--resume-from-checkpoint", str(alias)]
        if explicit
        else ["--resume-from-run-uid", "retained"]
    )
    before = _files(tmp_path)

    with pytest.raises(SystemExit, match="does not belong to run"):
        _resume_cli(monkeypatch, config, output, *selector)

    assert _files(tmp_path) == before


def _forbid_model_and_hub(monkeypatch: pytest.MonkeyPatch) -> None:
    from peft.utils import save_and_load

    def unexpected_load(*args, **kwargs):
        pytest.fail("incomplete checkpoint reached model loading or the Hub")

    monkeypatch.setattr(run_train, "create_tokenizer", unexpected_load)
    monkeypatch.setattr(run_train, "build_model_for_run", unexpected_load)
    monkeypatch.setattr(checkpoint_materializer, "create_causal_lm", unexpected_load)
    monkeypatch.setattr(save_and_load, "file_exists", unexpected_load)
    monkeypatch.setattr(save_and_load, "hf_hub_download", unexpected_load)


@pytest.mark.parametrize("by_index", [False, True])
def test_partial_adapter_resume_stops_before_writes_or_hub(
    tmp_path, monkeypatch, recipe, by_index
):
    output = tmp_path / "output"
    run, config = _write_run(output, recipe)
    checkpoint = _write_checkpoint(run, weights=False)
    _forbid_model_and_hub(monkeypatch)
    if by_index:
        write_pretty_name_index(output, "example", "retained", run)
        # Auto may start fresh when nothing was found. A partial checkpoint is
        # an invalid continuation and must never trigger that fallback.
        selector = ["--resume-mode", "auto"]
    else:
        selector = ["--resume-from-checkpoint", str(checkpoint)]
    before = _files(tmp_path)

    def cached_rank(**kwargs):
        assert kwargs["local_files_only"] is True
        return recipe.lora_rank

    monkeypatch.setattr(run_train, "resolve_single_lora_rank_cli_value", cached_rank)
    with pytest.raises(SystemExit, match="Missing local adapter weights"):
        _resume_cli(monkeypatch, config, output, *selector, "--lora-rank", "4")

    assert _files(tmp_path) == before


def test_partial_adapter_weight_loader_stops_before_peft(tmp_path, monkeypatch):
    _forbid_model_and_hub(monkeypatch)
    (tmp_path / "adapter_config.json").write_text("{}", encoding="utf-8")
    with pytest.raises(FileNotFoundError, match="Missing local adapter weights"):
        apply_training_checkpoint_weights(object(), tmp_path)


def test_dense_weight_loader_checks_all_indexed_shards(tmp_path):
    (tmp_path / "model.safetensors.index.json").write_text(
        '{"weight_map":{"first":"model-01.safetensors","second":"model-02.safetensors"}}',
        encoding="utf-8",
    )
    (tmp_path / "model-01.safetensors").write_bytes(b"weights")
    with pytest.raises(FileNotFoundError, match="model-02.safetensors"):
        apply_training_checkpoint_weights(object(), tmp_path)


@pytest.mark.parametrize("legacy", [False, True])
@pytest.mark.parametrize(
    "later_output", ["checkpoint", "interrupted_save", "metrics", None]
)
def test_resume_checks_later_checkpoints_in_both_layouts(
    tmp_path, monkeypatch, recipe, legacy, later_output
):
    """Only a later resumable checkpoint blocks continuing from an older step.

    The trainer logs metrics every optimizer step and checkpoints periodically,
    so a run killed between checkpoints has later metric rows, and a run killed
    during a save has a later step directory without a restart state. Both must
    stay resumable from the newest complete checkpoint.
    """
    output = tmp_path / "output"
    run, config = _write_run(output, recipe, legacy=legacy)
    checkpoint = _write_checkpoint(run, legacy=legacy)
    metrics = run / ("metrics.jsonl" if legacy else "metrics/train.jsonl")
    metrics.parent.mkdir(exist_ok=True)
    metrics.write_text('{"step":1}\n', encoding="utf-8")
    if later_output == "checkpoint":
        # A continued legacy run can contain both layouts in one directory.
        _write_checkpoint(run, legacy=not legacy, step=2)
    elif later_output == "interrupted_save":
        interrupted = _write_checkpoint(run, legacy=legacy, step=2)
        (interrupted / "restart_state.pt").unlink()
    elif later_output == "metrics":
        # The final line is torn, as after a kill during an append.
        metrics.write_text('{"step":1}\n{"step":2}\n{"step":3, "tok', encoding="utf-8")

    selector = ["--resume-from-checkpoint", str(checkpoint)]
    before = _files(tmp_path)
    if later_output == "checkpoint":
        with pytest.raises(SystemExit, match="later checkpoint at step 2"):
            _resume_cli(monkeypatch, config, output, *selector)
        assert _files(tmp_path) == before
        return

    class ReachedMetadataWriter(Exception):
        pass

    def reached_writer(paths, *args, **kwargs):
        assert paths.run_dir == run
        assert kwargs["is_resume"]
        raise ReachedMetadataWriter

    monkeypatch.setattr(run_train, "_write_run_metadata", reached_writer)
    # The interrupted-save case names its checkpoint explicitly. Automatic
    # selection past an interrupted save has its own test below.
    if not legacy and later_output != "interrupted_save":
        selector = ["--resume-mode", "required", "--resume-from-run-uid", "retained"]
    with pytest.raises(ReachedMetadataWriter):
        _resume_cli(monkeypatch, config, output, *selector)


def test_automatic_resume_takes_the_newest_complete_checkpoint(
    tmp_path, monkeypatch, recipe
):
    """A stale resume alias or an interrupted later save must not block resume.

    The alias is promoted on its own cadence, so a newer complete step
    checkpoint can exist. Automatic selection uses the newest step directory
    that holds a restart state.
    """
    from training.resume_resolver import resolve_latest_checkpoint_dir

    output = tmp_path / "output"
    run, config = _write_run(output, recipe)
    older = _write_checkpoint(run, step=1)
    newer = _write_checkpoint(run, step=2)
    interrupted = _write_checkpoint(run, step=3)
    (interrupted / "restart_state.pt").unlink()
    alias = run / "checkpoints" / "resume" / "latest"
    alias.parent.mkdir(parents=True)
    alias.symlink_to(older, target_is_directory=True)

    assert resolve_latest_checkpoint_dir(run) == newer.resolve()

    class ReachedMetadataWriter(Exception):
        pass

    def reached_writer(paths, *args, **kwargs):
        assert paths.run_dir == run
        assert kwargs["is_resume"]
        raise ReachedMetadataWriter

    monkeypatch.setattr(run_train, "_write_run_metadata", reached_writer)
    with pytest.raises(ReachedMetadataWriter):
        _resume_cli(
            monkeypatch,
            config,
            output,
            "--resume-mode",
            "required",
            "--resume-from-run-uid",
            "retained",
        )


def test_resume_rejects_mismatched_restart_step_before_writes(
    tmp_path, monkeypatch, recipe
):
    output = tmp_path / "output"
    run, config = _write_run(output, recipe)
    checkpoint = _write_checkpoint(run)
    other = _write_checkpoint(run, step=2)
    (checkpoint / "restart_state.pt").write_bytes(
        (other / "restart_state.pt").read_bytes()
    )
    _forbid_model_and_hub(monkeypatch)
    before = _files(tmp_path)

    with pytest.raises(
        SystemExit, match=r"Checkpoint step mismatch.*restart_state\.pt"
    ):
        _resume_cli(
            monkeypatch, config, output, "--resume-from-checkpoint", str(checkpoint)
        )

    assert _files(tmp_path) == before


@pytest.mark.parametrize("damage", ["truncated", "foreign"])
def test_corrupt_restart_state_is_a_resume_error_before_writes(
    tmp_path, monkeypatch, recipe, damage
):
    """A damaged restart state is reported as a failed resume, not a traceback."""
    output = tmp_path / "output"
    run, config = _write_run(output, recipe)
    checkpoint = _write_checkpoint(run)
    restart = checkpoint / "restart_state.pt"
    data = restart.read_bytes()
    restart.write_bytes(
        data[: len(data) // 2] if damage == "truncated" else b"not a checkpoint"
    )
    _forbid_model_and_hub(monkeypatch)
    before = _files(tmp_path)

    with pytest.raises(SystemExit, match=r"Resume failed: .*restart_state\.pt"):
        _resume_cli(
            monkeypatch, config, output, "--resume-from-checkpoint", str(checkpoint)
        )

    assert _files(tmp_path) == before


@pytest.mark.parametrize("legacy", [False, True])
@pytest.mark.parametrize("partial", [False, True])
def test_materializer_cli_validates_local_checkpoint_before_base_load_or_output(
    tmp_path, monkeypatch, recipe, legacy, partial
):
    output = tmp_path / "output"
    run, _ = _write_run(output, recipe, legacy=legacy)
    checkpoint = _write_checkpoint(run, legacy=legacy, weights=not partial)
    if partial:
        message = "Missing local adapter weights"
    else:
        newer = _write_checkpoint(run, legacy=legacy, step=2)
        (checkpoint / "restart_state.pt").write_bytes(
            (newer / "restart_state.pt").read_bytes()
        )
        message = r"Checkpoint step mismatch.*restart_state\.pt"
    _forbid_model_and_hub(monkeypatch)
    snapshot = tmp_path / "snapshot"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "materialize_lora_checkpoint.py",
            "--output-dir",
            str(output),
            "--run-uid",
            "retained",
            "--step",
            "1",
            "--out-dir",
            str(snapshot),
            "--device",
            "cpu",
        ],
    )

    with pytest.raises(MaterializeError, match=message):
        materialize_lora_checkpoint.main()

    assert not snapshot.exists()
