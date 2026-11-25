"""Pre-flight checks for OOD evaluation dataset ids.

Entries may be ``local_jsonl:`` / ``local_messages_jsonl:`` paths (existence and
non-emptiness checked)
or any built-in ``fine_tuning_dataset_id`` accepted by
:data:`data.dataset_id_validation.validate_fine_tuning_dataset_id` (e.g. ``openai/gsm8k``),
which are evaluated via :func:`data.dataset_loader.create_block_dataset_for_dataset_id`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from data.dataset_id_validation import validate_fine_tuning_dataset_id
from data.local_dataset_id_paths import resolve_local_dataset_path_for_dataset_id
from training.run_config import RunConfig


def _has_no_records(path: Path) -> bool:
    """True when a JSONL file contains no non-blank line."""
    with path.open(encoding="utf-8") as f:
        return not any(line.strip() for line in f)


def validate_ood_eval_preflight(config: RunConfig) -> dict[str, Any]:
    """Verify every local OOD dataset id resolves to a non-empty regular file.

    An empty probe would otherwise be evaluated on zero tokens and logged as
    loss 0 / perplexity 1, which reads like a measurement.

    Returns:
        Dict with keys ``passed`` (bool), ``errors`` (list[str]), ``warnings`` (list[str]),
        ``stats`` (counts).
    """
    errors: list[str] = []
    warnings: list[str] = []
    stats: dict[str, int] = {"categories_checked": 0, "paths_ok": 0}

    if not config.ood_eval_datasets:
        return {
            "passed": True,
            "errors": errors,
            "warnings": warnings,
            "stats": stats,
        }

    missing: list[tuple[str, str]] = []
    not_local: list[tuple[str, str]] = []
    not_files: list[tuple[str, str]] = []
    empty: list[tuple[str, str]] = []

    for category, dataset_id in config.ood_eval_datasets.items():
        stats["categories_checked"] += 1
        if dataset_id.startswith(("local_jsonl:", "local_messages_jsonl:")):
            path = resolve_local_dataset_path_for_dataset_id(dataset_id)
            if path is None:
                not_local.append((category, dataset_id))
                continue
            if not path.exists():
                missing.append((category, str(path)))
                continue
            if not path.is_file():
                not_files.append((category, str(path)))
                continue
            if _has_no_records(path):
                empty.append((category, str(path)))
                continue
            stats["paths_ok"] += 1
            continue
        try:
            validate_fine_tuning_dataset_id(dataset_id)
        except ValueError as exc:
            errors.append(
                f"ood_eval_datasets[{category!r}] invalid dataset id {dataset_id!r}: {exc}"
            )
            continue
        stats["paths_ok"] += 1

    for category, dataset_id in not_local:
        errors.append(
            f"ood_eval_datasets[{category!r}] must use local_jsonl:<path> or "
            f"local_messages_jsonl:<path> (got {dataset_id!r})"
        )

    for category, path_str in missing:
        errors.append(
            f"ood_eval_datasets[{category!r}] points to a missing file: {path_str}"
        )

    for category, path_str in not_files:
        errors.append(
            f"ood_eval_datasets[{category!r}] path exists but is not a regular file: "
            f"{path_str}"
        )

    for category, path_str in empty:
        errors.append(
            f"ood_eval_datasets[{category!r}] file contains no records: {path_str}"
        )

    return {
        "passed": len(errors) == 0,
        "errors": errors,
        "warnings": warnings,
        "stats": stats,
    }


def format_ood_preflight_failure_message(*, result: dict[str, Any]) -> str:
    """Human-readable message for logging or ``SystemExit``."""
    err_lines = "\n".join(f"  - {e}" for e in result.get("errors", []))
    return (
        "OOD evaluation preflight failed (missing, empty or invalid local paths).\n"
        f"{err_lines}\n"
        "Generate or fix the JSONL files, or remove ``ood_eval_datasets`` from the config."
    )
