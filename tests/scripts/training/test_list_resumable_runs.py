"""The resumable-run listing must include runs killed without a status update."""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path

import pytest
import torch

from scripts.training import list_resumable_runs
from training.restart_state import TrainerRestartState, save_restart_state


def _write_run(root: Path, uid: str, status: str, *, checkpoint: bool) -> None:
    run = root / "runs" / uid
    (run / "meta").mkdir(parents=True)
    (run / "meta" / "run.json").write_text(
        json.dumps({"run_uid": uid, "pretty_name": uid, "status": status}),
        encoding="utf-8",
    )
    if not checkpoint:
        return
    save_restart_state(
        run / "checkpoints" / "step" / "000500" / "restart_state.pt",
        TrainerRestartState(
            step=500,
            tokens_seen=8,
            completed_epochs=0,
            microbatches_consumed_total=1,
            optimizer_state_dict={},
            lr_scheduler_state_dict=None,
            ema_value=None,
            last_checkpointed_step=500,
            python_rng_state=random.getstate(),
            torch_rng_state=torch.get_rng_state(),
            cuda_rng_state_all=None,
        ),
    )


def test_listing_includes_a_running_run_that_has_a_checkpoint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A run killed between checkpoints keeps status ``running`` and can be resumed."""
    root = tmp_path / "training"
    _write_run(root, "killed", "running", checkpoint=True)
    _write_run(root, "starting", "running", checkpoint=False)
    _write_run(root, "finished", "success", checkpoint=True)
    _write_run(root, "preempted", "preempted", checkpoint=True)
    _write_run(root, "failed-early", "failed", checkpoint=False)
    monkeypatch.setattr(
        sys, "argv", ["list_resumable_runs.py", "--output-dir", str(root)]
    )

    assert list_resumable_runs.main() == 0

    lines = capsys.readouterr().out.splitlines()
    rows = {
        line.split()[1]: line.split()
        for line in lines[1:]
        if "/" in line or "(" in line
    }
    assert set(rows) == {"killed", "preempted", "failed-early"}
    assert rows["killed"][2:4] == ["running*", "500"]
    assert rows["preempted"][2:4] == ["preempted", "500"]
    assert rows["failed-early"][2] == "failed"
    assert any(line.startswith("* ") for line in lines)
