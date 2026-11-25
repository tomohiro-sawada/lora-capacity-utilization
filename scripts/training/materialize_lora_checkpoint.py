#!/usr/bin/env python3
"""Materialize a Stage-1 LoRA checkpoint into a Stage-2 FF-loadable snapshot.

This script implements III.2 (LoRA trajectory → FF stage) as a clean two-stage
workflow:

1) Run Stage-1 LoRA training with checkpointing enabled.
2) Run this script to fold the adapter update into plain model weights.
3) Run Stage-2 training with adaptation_method=\"ff\" and base_model_id pointing
   at the materialized snapshot directory.
"""

# ruff: noqa: E402  — script sets sys.path before importing from src

from __future__ import annotations

import argparse
from pathlib import Path

import torch

import sys


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from training.checkpoint_materializer import (  # noqa: E402
    materialize_run_step_checkpoint_to_snapshot,
    resolve_run_dir,
    resolve_step_checkpoint_dir,
)


def _parse_dtype(value: str) -> torch.dtype | None:
    v = value.strip().lower()
    if v in ("none", "auto", ""):
        return None
    if v in ("float32", "fp32"):
        return torch.float32
    if v in ("float16", "fp16", "half"):
        return torch.float16
    if v in ("bfloat16", "bf16"):
        return torch.bfloat16
    raise ValueError(f"Unknown torch dtype: {value!r}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Materialize a LoRA run checkpoint into a full-weight HF snapshot."
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--run-uid",
        type=str,
        default=None,
        help="Run UID under output_dir/runs/<run_uid>/",
    )
    group.add_argument(
        "--pretty-name",
        type=str,
        default=None,
        help="Pretty name resolved via output_dir/index/by_pretty_name/",
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=(PROJECT_ROOT / "artifacts" / "training"),
        help="Training artifacts root (default: PROJECT_ROOT/artifacts/training).",
    )
    parser.add_argument(
        "--step",
        type=int,
        default=None,
        help="Step checkpoint to materialize (default: latest step checkpoint).",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        required=True,
        help="Output directory for the materialized snapshot (created if missing).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="Device for merge/materialization: auto|cpu|cuda|cuda:N",
    )
    parser.add_argument(
        "--device-map",
        type=str,
        default=None,
        help="Optional transformers device_map (e.g. auto, cpu). Omit for default loading.",
    )
    parser.add_argument(
        "--torch-dtype",
        type=str,
        default="none",
        help="Optional dtype for loading base model: none|float32|float16|bfloat16.",
    )
    args = parser.parse_args()

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    device_map = args.device_map
    if device_map is not None:
        dm = device_map.strip().lower()
        if dm in ("none", ""):
            device_map = None
        else:
            device_map = args.device_map

    torch_dtype = _parse_dtype(args.torch_dtype)

    run_dir = resolve_run_dir(
        output_root=args.output_dir,
        run_uid=args.run_uid,
        pretty_name=args.pretty_name,
    )
    step_num, ckpt_dir = resolve_step_checkpoint_dir(run_dir, step=args.step)

    materialize_run_step_checkpoint_to_snapshot(
        run_dir=run_dir,
        checkpoint_dir=ckpt_dir,
        step=step_num,
        out_dir=args.out_dir,
        device=device,
        torch_dtype=torch_dtype,
        device_map=device_map,
    )


if __name__ == "__main__":
    main()
