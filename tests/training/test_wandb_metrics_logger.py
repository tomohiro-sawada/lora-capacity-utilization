"""Tests for WandbMetricsLogger with a fake wandb module (no network)."""

from __future__ import annotations

import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

from training.metrics_logger import WandbMetricsLogger, WandbRunSpec
from training.run_config import RunConfig


@pytest.fixture
def fake_wandb_module():
    """Inject a minimal fake ``wandb`` that records init/log/save/finish calls."""
    fake = ModuleType("wandb")

    def _init(**kwargs):
        run = SimpleNamespace(summary={}, **kwargs)
        fake._last_init = kwargs
        fake._last_run = run
        return run

    def _log(data, step=None):
        if getattr(fake, "_log_should_raise", False):
            raise RuntimeError("fake_wandb_log_failure")
        fake._log_calls.append((dict(data), step))

    def _save(path):
        fake._save_paths.append(str(path))

    def _finish():
        fake._finished = True

    fake.init = _init
    fake.log = _log
    fake.save = _save
    fake.finish = _finish
    fake._log_calls = []
    fake._save_paths = []
    fake._finished = False
    fake._log_should_raise = False
    fake._last_run = None

    old = sys.modules.get("wandb")
    sys.modules["wandb"] = fake
    yield fake
    if old is None:
        del sys.modules["wandb"]
    else:
        sys.modules["wandb"] = old


def _minimal_run_config() -> RunConfig:
    return RunConfig(
        base_model_id="test/model",
        fine_tuning_dataset_id="openai/gsm8k",
        dataset_split_name_train="train",
        dataset_split_name_validation="validation",
        context_length_tokens=128,
        trainable_parameter_policy="mlp_w_down_only",
        adaptation_method="ff",
        lora_rank=None,
        lora_alpha=None,
        lora_dropout=None,
    )


def test_wandb_metrics_logger_maps_keys_and_passes_step(
    fake_wandb_module, tmp_path: Path
) -> None:
    """log_metrics maps train/val keys and calls wandb.log(..., step=...)."""
    run_dir = tmp_path / "run"
    (run_dir / "metrics").mkdir(parents=True)
    (run_dir / "external" / "wandb").mkdir(parents=True)
    metrics_path = run_dir / "metrics" / "train.jsonl"
    metrics_path.write_text('{"step":0}\n')

    config = _minimal_run_config()
    spec = WandbRunSpec(
        enabled=True,
        project="proj",
        entity=None,
        group="g",
        name="n",
        tags=["t"],
        mode="disabled",
        dir=run_dir / "external" / "wandb",
        run_uid="uid12345678",
        metrics_path=metrics_path,
    )

    logger = WandbMetricsLogger(
        spec=spec,
        project_root=tmp_path,
        run_id="pretty",
        run_uid="uid12345678",
        config=config,
        cli_args=["pytest"],
    )

    logger.log_metrics(
        {
            "step": 7,
            "train_loss_raw": 2.0,
            "train_loss_ema": 1.9,
            "tokens_seen": 100,
            "val_loss": 2.1,
            "val_tokens": 50,
            "control_loss": 3.0,
            "control_ppl": 20.0,
            "control_tokens": 10,
            "lr": 1e-4,
        }
    )

    assert fake_wandb_module._log_calls, "wandb.log should have been called"
    mapped, step = fake_wandb_module._log_calls[-1]
    assert step == 7
    assert mapped["train/loss_raw"] == 2.0
    assert mapped["train/loss_ema"] == 1.9
    assert mapped["val/loss"] == 2.1
    assert mapped["control/loss"] == 3.0
    assert mapped["raw/lr"] == 1e-4

    logger.finish()
    assert fake_wandb_module._finished
    assert any(
        metrics_path.as_posix() in p for p in fake_wandb_module._save_paths
    ) or any(str(metrics_path) in p for p in fake_wandb_module._save_paths)


def test_wandb_metrics_logger_maps_ood_keys(fake_wandb_module, tmp_path: Path) -> None:
    """log_metrics maps ood_loss_<cat> to ood/<cat>/loss and ppl."""
    run_dir = tmp_path / "run"
    (run_dir / "metrics").mkdir(parents=True)
    (run_dir / "external" / "wandb").mkdir(parents=True)
    metrics_path = run_dir / "metrics" / "train.jsonl"
    metrics_path.write_text('{"step":0}\n')

    config = _minimal_run_config()
    spec = WandbRunSpec(
        enabled=True,
        project="proj",
        entity=None,
        group="g",
        name="n",
        tags=["t"],
        mode="disabled",
        dir=run_dir / "external" / "wandb",
        run_uid="uid12345678",
        metrics_path=metrics_path,
    )

    logger = WandbMetricsLogger(
        spec=spec,
        project_root=tmp_path,
        run_id="pretty",
        run_uid="uid12345678",
        config=config,
        cli_args=["pytest"],
    )

    logger.log_metrics(
        {
            "step": 3,
            "ood_loss_github": 2.5,
            "ood_tokens_github": 100,
            "ood_ppl_github": 12.18,
            "ood_loss_empty": None,
            "ood_tokens_empty": 0,
            "ood_ppl_empty": None,
            "ood_status_empty": "zero_coverage",
            "val_loss": None,
            "val_tokens": 0,
            "val_status": "zero_coverage",
            "control_loss": None,
            "control_ppl": None,
            "control_tokens": 0,
            "control_status": "zero_coverage",
        }
    )

    mapped, step = fake_wandb_module._log_calls[-1]
    assert step == 3
    assert mapped["ood/github/loss"] == 2.5
    assert mapped["ood/github/tokens"] == 100
    assert mapped["ood/github/ppl"] == 12.18
    for prefix in ("ood/empty", "val", "control"):
        assert mapped[f"{prefix}/loss"] is None
        assert mapped[f"{prefix}/ppl"] is None
        assert mapped[f"{prefix}/tokens"] == 0
        assert mapped[f"{prefix}/status"] == "zero_coverage"


def test_wandb_metrics_logger_requires_enabled_spec() -> None:
    """Constructor rejects disabled spec."""
    config = _minimal_run_config()
    spec = WandbRunSpec(
        enabled=False,
        project="(disabled)",
        entity=None,
        group=None,
        name=None,
        tags=[],
        mode=None,
        dir=Path("/tmp"),
        metrics_path=None,
    )
    with pytest.raises(ValueError, match="enabled"):
        WandbMetricsLogger(
            spec=spec,
            project_root=Path("."),
            run_id="x",
            config=config,
            cli_args=[],
        )


def test_mark_run_failed_sets_wandb_summary(fake_wandb_module, tmp_path: Path) -> None:
    """mark_run_failed writes visibility keys into the W&B run summary."""
    run_dir = tmp_path / "run"
    (run_dir / "metrics").mkdir(parents=True)
    (run_dir / "external" / "wandb").mkdir(parents=True)
    metrics_path = run_dir / "metrics" / "train.jsonl"
    metrics_path.write_text('{"step":0}\n')

    config = _minimal_run_config()
    spec = WandbRunSpec(
        enabled=True,
        project="proj",
        entity=None,
        group="g",
        name="n",
        tags=["t"],
        mode="disabled",
        dir=run_dir / "external" / "wandb",
        run_uid="uid12345678",
        metrics_path=metrics_path,
    )

    logger = WandbMetricsLogger(
        spec=spec,
        project_root=tmp_path,
        run_id="pretty",
        run_uid="uid12345678",
        config=config,
        cli_args=["pytest"],
    )

    tb = "Traceback (most recent call last):\n  File x.py, line 1\nValueError: boom"
    exc = ValueError("boom")
    logger.mark_run_failed(phase="model_build", exc=exc, traceback_text=tb)

    summary = fake_wandb_module._last_run.summary
    assert summary["run/status"] == "failed"
    assert summary["run/failure_phase"] == "model_build"
    assert summary["run/error_type"] == "ValueError"
    assert summary["run/error_message"] == "boom"
    assert "ValueError: boom" in summary["run/traceback_tail"]

    logger.finish()


def test_wandb_log_failure_updates_summary_and_local_log(
    fake_wandb_module, tmp_path: Path
) -> None:
    """When wandb.log raises, count and last error are recorded; errors append to file."""
    run_dir = tmp_path / "run"
    (run_dir / "metrics").mkdir(parents=True)
    (run_dir / "external" / "wandb").mkdir(parents=True)
    metrics_path = run_dir / "metrics" / "train.jsonl"
    metrics_path.write_text('{"step":0}\n')

    config = _minimal_run_config()
    spec = WandbRunSpec(
        enabled=True,
        project="proj",
        entity=None,
        group="g",
        name="n",
        tags=["t"],
        mode="disabled",
        dir=run_dir / "external" / "wandb",
        run_uid="uid12345678",
        metrics_path=metrics_path,
    )

    fake_wandb_module._log_should_raise = True

    logger = WandbMetricsLogger(
        spec=spec,
        project_root=tmp_path,
        run_id="pretty",
        run_uid="uid12345678",
        config=config,
        cli_args=["pytest"],
    )

    logger.log_metrics({"step": 1, "train_loss_raw": 1.0})
    logger.log_metrics({"step": 2, "train_loss_raw": 1.1})

    summary = fake_wandb_module._last_run.summary
    assert summary["wandb/log_errors_total"] == 2
    assert "fake_wandb_log_failure" in summary["wandb/last_log_error"]

    err_file = run_dir / "logs" / "wandb_log_errors.txt"
    text = err_file.read_text(encoding="utf-8")
    assert text.count("[wandb_log_errors_total=") == 2
    assert "RuntimeError('fake_wandb_log_failure')" in text

    logger.finish()


def test_wandb_missing_extra_has_installation_guidance(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setitem(sys.modules, "wandb", None)
    spec = WandbRunSpec(
        enabled=True,
        project="test",
        entity=None,
        group=None,
        name="offline",
        tags=[],
        mode="disabled",
        dir=tmp_path / "wandb",
        run_uid=None,
        metrics_path=tmp_path / "train.jsonl",
    )

    with pytest.raises(RuntimeError, match="uv sync --locked --extra wandb"):
        WandbMetricsLogger(
            spec=spec,
            project_root=tmp_path,
            run_id="offline",
            config=_minimal_run_config(),
            cli_args=["pytest"],
        )
    assert not spec.dir.exists()
