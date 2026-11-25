"""Writes training run outputs to artifacts/training/runs/<run_uid>/.

RunArtifactWriter is dependency-injected; RunPaths is passed at
construction so all config, metrics, and checkpoints live in one tree.

New layout (v2):
  run_dir/
    config/resolved.json
    metrics/train.jsonl
    checkpoints/step/000050/
    tokenizer/
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from transformers import PreTrainedTokenizerBase

from training.run_config import RunConfig
from training.run_paths import RunPaths, zero_pad_step
from training.metrics_logger import MetricsLogger, NoOpMetricsLogger


class RunArtifactWriter:
    """Writes config, metrics JSONL, and checkpoints under a run directory."""

    def __init__(
        self,
        run_paths: RunPaths | Path,
        *,
        metrics_logger: MetricsLogger | None = None,
    ) -> None:
        """Initialize writer for the given run paths.

        Args:
            run_paths: RunPaths instance or legacy Path for backward compat.
            metrics_logger: Optional secondary sink for metrics (e.g., WandB).
                Defaults to a no-op logger.
        """
        # Support both new RunPaths and legacy Path for backward compatibility
        if isinstance(run_paths, RunPaths):
            self._run_paths = run_paths
            self._root = run_paths.run_dir
            self._use_new_layout = True
        else:
            # Legacy: treat as run_output_dir
            self._run_paths = None
            self._root = Path(run_paths)
            self._use_new_layout = False
            self._root.mkdir(parents=True, exist_ok=True)

        # Setup paths based on layout
        if self._use_new_layout:
            self._checkpoints_dir = self._run_paths.checkpoints_dir
            self._metrics_path = self._run_paths.metrics_dir / "train.jsonl"
            self._config_path = self._run_paths.config_dir / "resolved.json"
            self._tokenizer_dir = self._run_paths.tokenizer_dir
        else:
            self._checkpoints_dir = self._root / "checkpoints"
            self._checkpoints_dir.mkdir(exist_ok=True)
            self._metrics_path = self._root / "metrics.jsonl"
            self._config_path = self._root / "config.json"
            self._tokenizer_dir = self._root / "tokenizer"

        self._metrics_logger = metrics_logger or NoOpMetricsLogger()

    def write_config(self, config: RunConfig) -> None:
        """Write config snapshot to config/resolved.json (or legacy config.json)."""
        self._config_path.parent.mkdir(parents=True, exist_ok=True)
        data = config.to_dict()
        with open(self._config_path, "w") as f:
            json.dump(data, f, indent=2)
        self._metrics_logger.log_file(self._config_path, name="config.json")

    def append_metrics(self, record: dict[str, Any]) -> None:
        """Append one JSON object per line to metrics/train.jsonl."""
        self._metrics_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self._metrics_path, "a") as f:
            f.write(json.dumps(record) + "\n")
        self._metrics_logger.log_metrics(record)

    def write_debug_dump(
        self,
        *,
        step: int,
        kind_suffix: str,
        payload: dict[str, Any],
    ) -> Path:
        """Write a JSON debug artifact under ``debug_dumps/step_<step>_<kind_suffix>.json``."""
        debug_dir = self._root / "debug_dumps"
        debug_dir.mkdir(parents=True, exist_ok=True)
        path = debug_dir / f"step_{step:06d}_{kind_suffix}.json"
        with open(path, "w") as f:
            json.dump(payload, f, indent=2)
        return path

    def write_sanity_generation(self, step: int, text: str) -> Path:
        """Write decoded generation under run_dir/samples/ and best-effort log to W&B.

        Args:
            step: Optimizer step (used in filename).
            text: Full decoded string (prompt + continuation or model output).

        Returns:
            Path to the written text file.
        """
        samples_dir = self._root / "samples"
        samples_dir.mkdir(parents=True, exist_ok=True)
        path = samples_dir / f"step_{step:06d}.txt"
        path.write_text(text, encoding="utf-8")
        self._metrics_logger.log_file(path, name=f"sanity/step_{step:06d}.txt")
        return path

    def write_tokenizer(self, tokenizer: PreTrainedTokenizerBase) -> None:
        """Save tokenizer once under run_dir/tokenizer."""
        self._tokenizer_dir.mkdir(parents=True, exist_ok=True)
        tokenizer.save_pretrained(self._tokenizer_dir)

    def save_checkpoint(
        self,
        step: int,
        model: Any,
        tokenizer: PreTrainedTokenizerBase,
        kind: str,
        metadata: dict[str, Any],
    ) -> Path:
        """Save model to checkpoints/step/000050/ (or legacy checkpoints/step_N/).

        kind is ignored for path layout; step is always used. Kept for API compat.

        FF: full model save_pretrained with safe_serialization=True.
        LoRA (PeftModel): adapter-only save_pretrained.

        NOTE: Tokenizer is no longer saved per checkpoint (saved once via write_tokenizer).

        Returns:
            Path to the checkpoint directory.
        """
        del kind  # Only step checkpoints are written
        if self._use_new_layout:
            checkpoint_dir = self._checkpoints_dir / "step" / zero_pad_step(step)
        else:
            checkpoint_dir = self._checkpoints_dir / f"step_{step}"

        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(checkpoint_dir, safe_serialization=True)

        # Write checkpoint metadata (kind is always "step" for new layout)
        ckpt_meta = {
            "step": step,
            "kind": "step",
            **metadata,
        }
        with (checkpoint_dir / "meta.json").open("w") as f:
            json.dump(ckpt_meta, f, indent=2)

        # Legacy: save tokenizer per checkpoint (for backward compat)
        if not self._use_new_layout:
            tokenizer.save_pretrained(checkpoint_dir)

        return checkpoint_dir

    @property
    def metrics_path(self) -> Path:
        """Path to metrics file (for WandB logger to find)."""
        return self._metrics_path

    def finish(self) -> None:
        """Finalize any secondary loggers (best-effort)."""
        self._metrics_logger.finish()
