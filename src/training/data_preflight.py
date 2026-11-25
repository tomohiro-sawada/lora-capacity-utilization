"""Pre-flight checks that training data yields supervised tokens before long runs.

Catches schema mismatches (e.g. empty ``messages`` on prompt/target datasets) that
would otherwise cause silent no-op training: only ``tokens_seen`` / ``epoch_end``
events with no ``train_loss_*`` metrics.
"""

from __future__ import annotations

from typing import Any

from data.dataset_loader import create_block_dataset_for_run
from data.document_packing import LABEL_IGNORE_INDEX
from training.run_config import RunConfig


def count_supervised_targets_in_label_list(labels: list[int]) -> int:
    """Count positions that contribute to HF causal LM loss after the causal shift.

    Matches ``CausalLmTrainer`` semantics: ``labels[..., 1:] != ignore_index``.
    Sequences shorter than 2 tokens contribute zero supervised targets.
    """
    if len(labels) < 2:
        return 0
    return sum(1 for v in labels[1:] if v != LABEL_IGNORE_INDEX)


def validate_training_data_preflight(
    config: RunConfig,
    tokenizer: Any,
    *,
    cache_dir: str | None = None,
    min_blocks: int = 3,
    min_supervised_tokens_per_block: int = 1,
) -> dict[str, Any]:
    """Verify iterable blocks include supervised targets before starting training.

    Args:
        config: Validated run configuration.
        tokenizer: Tokenizer used for block construction.
        cache_dir: Optional HF dataset cache directory.
        min_blocks: Minimum blocks to scan (up to ``min_blocks * 3`` iterations).
        min_supervised_tokens_per_block: Warn if average supervised tokens/block is below this.

    Returns:
        Dict with keys ``passed`` (bool), ``errors`` (list[str]), ``warnings`` (list[str]),
        ``stats`` (block counts and token totals).

    Raises:
        Nothing; callers should check ``passed`` and handle errors.
    """
    errors: list[str] = []
    warnings: list[str] = []
    stats: dict[str, int] = {
        "blocks_checked": 0,
        "blocks_with_supervised_tokens": 0,
        "total_supervised_tokens": 0,
        "empty_blocks": 0,
    }

    try:
        dataset = create_block_dataset_for_run(
            config,
            tokenizer,
            **({"cache_dir": cache_dir} if cache_dir is not None else {}),
        )
    except Exception as e:
        return {
            "passed": False,
            "errors": [f"Failed to create dataset: {e}"],
            "warnings": [],
            "stats": stats,
        }

    for i, block in enumerate(dataset):
        if i >= min_blocks * 3:
            break
        stats["blocks_checked"] += 1
        n_tokens = count_supervised_targets_in_label_list(list(block["labels"]))
        if n_tokens > 0:
            stats["blocks_with_supervised_tokens"] += 1
            stats["total_supervised_tokens"] += n_tokens
        else:
            stats["empty_blocks"] += 1

    if stats["blocks_checked"] == 0:
        errors.append("Dataset yielded zero blocks - data loading may have failed")
    elif stats["blocks_checked"] < min_blocks:
        warnings.append(
            f"Dataset yielded only {stats['blocks_checked']} blocks (expected >= {min_blocks})"
        )

    if stats["blocks_with_supervised_tokens"] == 0:
        errors.append(
            "No blocks had supervised tokens (n_tokens > 0 after causal shift). "
            "Training will not log loss metrics. Check fine_tuning_dataset_id schema, "
            f"supervision_mode={config.supervision_mode!r}, and tokenizer alignment."
        )
    elif stats["blocks_with_supervised_tokens"] < min_blocks:
        warnings.append(
            f"Only {stats['blocks_with_supervised_tokens']} blocks had supervised tokens "
            f"(expected >= {min_blocks})"
        )

    avg_tokens = (
        stats["total_supervised_tokens"] / stats["blocks_with_supervised_tokens"]
        if stats["blocks_with_supervised_tokens"] > 0
        else 0
    )
    if 0 < avg_tokens < min_supervised_tokens_per_block:
        warnings.append(f"Average supervised tokens per block is low: {avg_tokens:.1f}")

    return {
        "passed": len(errors) == 0,
        "errors": errors,
        "warnings": warnings,
        "stats": stats,
    }


def format_preflight_failure_message(
    *,
    dataset_id: str,
    supervision_mode: str,
    result: dict[str, Any],
) -> str:
    """Human-readable message for logging or SystemExit."""
    err_lines = "\n".join(f"  - {e}" for e in result.get("errors", []))
    return (
        f"Training data preflight failed for dataset_id={dataset_id!r}, "
        f"supervision_mode={supervision_mode!r}.\n{err_lines}\n"
        "Common cause: Hub row schema does not match the document source "
        "(e.g. prompt/target vs chat messages)."
    )
