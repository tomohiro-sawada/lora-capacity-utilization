"""Tests for ``training.failure_capsule``."""

from __future__ import annotations

import json
from pathlib import Path

from training.failure_capsule import write_failure_capsule
from training.run_paths import RunPaths


def test_write_failure_capsule_writes_json_and_traceback(tmp_path: Path) -> None:
    output_root = tmp_path / "artifacts" / "training"
    run_paths = RunPaths(
        output_root=output_root,
        run_uid="testuid12345678",
        pretty_name="pretty_run",
    )
    run_paths.mkdirs()

    exc = ValueError("boom")
    write_failure_capsule(run_paths, exc=exc, phase="unit_test", extra={"k": 1})

    failure_json = run_paths.meta_dir / "failure.json"
    assert failure_json.is_file()
    data = json.loads(failure_json.read_text(encoding="utf-8"))
    assert data["error_type"] == "ValueError"
    assert data["error_message"] == "boom"
    assert data["phase"] == "unit_test"
    assert data["run_uid"] == "testuid12345678"
    assert data["pretty_name"] == "pretty_run"
    assert data["extra"] == {"k": 1}
    assert "traceback_tail" in data

    tb_path = run_paths.logs_dir / "traceback.txt"
    assert tb_path.is_file()
    text = tb_path.read_text(encoding="utf-8")
    assert "ValueError: boom" in text
