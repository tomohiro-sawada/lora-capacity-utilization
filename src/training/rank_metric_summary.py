"""Aggregate per-module rank metrics into mean / median / max summaries.

Used for LoRA factor-based metrics and full-finetuning delta-weight metrics so
WandB / train.jsonl keys stay comparable across methods.
"""

from __future__ import annotations

import statistics
from typing import Final

_PREFIXES: Final[tuple[str, ...]] = ("erank", "nrank", "srank")


def append_rank_metric_summaries(metrics: dict[str, float]) -> dict[str, float]:
    """Return a copy of ``metrics`` with ``{prefix}_mean|median|max`` added per family.

    Per-module keys look like ``erank_<moduleKey>`` (and similarly ``nrank_``,
    ``srank_``). Keys that are already summaries (``erank_mean``, etc.) are
    ignored when collecting values for aggregation.

    Args:
        metrics: Flat dict of scalar floats (typically from rank penalties or FF logger).

    Returns:
        New dict including originals plus summary keys where at least one
        per-module value existed for that prefix.
    """
    out = dict(metrics)
    for prefix in _PREFIXES:
        summary_keys = {f"{prefix}_mean", f"{prefix}_median", f"{prefix}_max"}
        prefix_with_underscore = f"{prefix}_"
        vals: list[float] = []
        for key, value in metrics.items():
            if key in summary_keys:
                continue
            if not key.startswith(prefix_with_underscore):
                continue
            suffix = key[len(prefix_with_underscore) :]
            if suffix in ("mean", "median", "max"):
                continue
            vals.append(float(value))
        if not vals:
            continue
        out[f"{prefix}_mean"] = float(statistics.mean(vals))
        out[f"{prefix}_median"] = float(statistics.median(vals))
        out[f"{prefix}_max"] = float(max(vals))
    return out
