#!/usr/bin/env python3
"""Print runs under artifacts/training that may be resumed (meta status + checkpoint)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from training.resume_resolver import (  # noqa: E402
    RUN_STATUS_FAILED,
    RUN_STATUS_PREEMPTED,
    RUN_STATUS_RESUMING,
    RUN_STATUS_RUNNING,
    resolve_latest_checkpoint_dir,
)
from training.restart_state import load_restart_state  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Training artifacts root (default: <repo>/artifacts/training)",
    )
    args = parser.parse_args()
    output_root = args.output_dir or (PROJECT_ROOT / "artifacts" / "training")
    runs_dir = output_root / "runs"
    if not runs_dir.is_dir():
        print(f"No runs directory: {runs_dir}", file=sys.stderr)
        return 1

    rows: list[tuple[str, str, str, str, str, str]] = []
    for child in sorted(runs_dir.iterdir()):
        if not child.is_dir():
            continue
        meta_path = child / "meta" / "run.json"
        if not meta_path.is_file():
            continue
        with meta_path.open(encoding="utf-8") as f:
            meta = json.load(f)
        status = str(meta.get("status", ""))
        # A process killed without warning (SIGKILL, out of memory, node loss)
        # cannot update its status, so an interrupted run can still say running.
        unfinished = status in (RUN_STATUS_RUNNING, RUN_STATUS_RESUMING)
        if not unfinished and status not in (RUN_STATUS_FAILED, RUN_STATUS_PREEMPTED):
            continue
        pretty = str(meta.get("pretty_name", ""))
        uid = str(meta.get("run_uid", child.name))
        slurm = str(meta.get("slurm_job_id") or "")
        ckpt_dir = ""
        step_s = ""
        try:
            ckpt = resolve_latest_checkpoint_dir(child)
            ckpt_dir = str(ckpt)
            rs = load_restart_state(ckpt / "restart_state.pt")
            step_s = str(rs.step)
        except (OSError, TypeError, ValueError):
            if unfinished:
                continue
            ckpt_dir = "(no valid checkpoint)"
        if unfinished:
            status += "*"
        rows.append((pretty, uid, status, step_s, ckpt_dir, slurm))

    if not rows:
        print("(no failed, preempted or interrupted runs found)")
        return 0

    print(
        f"{'pretty_name':<40} {'run_uid':<28} {'status':<10} {'step':<6} "
        f"{'checkpoint_dir':<50} slurm_job_id"
    )
    for pretty, uid, status, step_s, ckpt_dir, slurm in rows:
        print(f"{pretty:<40} {uid:<28} {status:<10} {step_s:<6} {ckpt_dir:<50} {slurm}")
    if any(row[2].endswith("*") for row in rows):
        print(
            "* recorded as running with a usable checkpoint: either still running, "
            "or killed before it could update its status. Check before resuming."
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
