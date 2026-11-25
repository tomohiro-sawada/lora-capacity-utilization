#!/usr/bin/env python3
"""Resume training by re-invoking run_train with resume flags (operator helper)."""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Wrapper around scripts/training/run_train.py with --resume-mode required. "
            "Pass the same --config you used originally (must match resolved.json)."
        )
    )
    parser.add_argument(
        "--config",
        type=Path,
        required=True,
        help="Run config JSON (must be compatible with the run being resumed).",
    )
    parser.add_argument(
        "--run-uid",
        type=str,
        required=True,
        help="Existing run_uid under artifacts/training/runs/<uid>/",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Training artifacts root (default: <repo>/artifacts/training)",
    )
    parser.add_argument(
        "extra_args",
        nargs=argparse.REMAINDER,
        help="Additional args forwarded to run_train.py (e.g. --device cuda)",
    )
    args = parser.parse_args()

    run_train = PROJECT_ROOT / "scripts" / "training" / "run_train.py"
    out = args.output_dir or (PROJECT_ROOT / "artifacts" / "training")
    cmd = [
        shutil.which("uv") or "uv",
        "run",
        str(run_train),
        "--config",
        str(args.config),
        "--resume-mode",
        "required",
        "--resume-from-run-uid",
        args.run_uid,
        "--output_dir",
        str(out),
    ]
    # Allow `-- wandb` style remainder
    forwarded = list(args.extra_args)
    if forwarded and forwarded[0] == "--":
        forwarded = forwarded[1:]
    cmd.extend(forwarded)

    env = os.environ.copy()
    return subprocess.call(cmd, cwd=PROJECT_ROOT, env=env)


if __name__ == "__main__":
    raise SystemExit(main())
