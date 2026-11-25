"""Pre-flight probe of the raw training document stream (no model, no blocks).

Catches iterator failures that occur only after many documents or on a specific
shard—cases the block-level supervised-token preflight may miss.
"""

from __future__ import annotations

from typing import Any

from data.dataset_loader import create_document_source_for_dataset_id
from training.run_config import RunConfig


def validate_document_source_preflight(
    config: RunConfig,
    *,
    cache_dir: str | None = None,
    max_documents: int = 50,
) -> dict[str, Any]:
    """Yield up to ``max_documents`` serialized documents from the train split.

    Returns:
        Dict with ``passed``, ``errors``, ``warnings``, ``stats`` (``docs_yielded``, etc.).
    """
    errors: list[str] = []
    warnings: list[str] = []
    stats: dict[str, int] = {"docs_yielded": 0, "docs_non_empty": 0}

    try:
        source = create_document_source_for_dataset_id(
            config.fine_tuning_dataset_id,
            cache_dir=cache_dir,
            default_mix_interleave_seed=config.random_seed,
            dataset_revisions=config.dataset_revisions,
        )
    except Exception as exc:
        return {
            "passed": False,
            "errors": [f"Failed to create document source: {exc}"],
            "warnings": warnings,
            "stats": stats,
        }

    split = config.dataset_split_name_train
    doc_iter: Any
    try:
        doc_iter = source.iter_serialized_documents(split)
    except Exception:
        try:
            doc_iter = (
                doc.flat_text() for doc in source.iter_segmented_documents(split)
            )
        except Exception as exc:
            return {
                "passed": False,
                "errors": [
                    f"Document source has no iter_serialized_documents / "
                    f"iter_segmented_documents for split={split!r}: {exc}"
                ],
                "warnings": warnings,
                "stats": stats,
            }

    try:
        for _i, text in enumerate(doc_iter):
            if stats["docs_yielded"] >= max_documents:
                break
            stats["docs_yielded"] += 1
            if isinstance(text, str) and text.strip():
                stats["docs_non_empty"] += 1
    except Exception as exc:
        return {
            "passed": False,
            "errors": [
                f"Document stream raised while reading (split={split!r}, "
                f"after {stats['docs_yielded']} docs): {type(exc).__name__}: {exc}"
            ],
            "warnings": warnings,
            "stats": stats,
        }

    if stats["docs_yielded"] == 0:
        errors.append(
            f"Document source yielded zero documents in the first pass "
            f"(split={split!r}, max_documents={max_documents}). "
            "Training may hang or produce no loss."
        )
    elif stats["docs_non_empty"] == 0:
        warnings.append(
            f"Document source yielded {stats['docs_yielded']} documents but none had "
            "non-empty text after strip(); check schema vs. tokenizer pipeline."
        )

    return {
        "passed": len(errors) == 0,
        "errors": errors,
        "warnings": warnings,
        "stats": stats,
    }


def format_source_preflight_failure_message(*, result: dict[str, Any]) -> str:
    """Human-readable message for logging or ``SystemExit``."""
    err_lines = "\n".join(f"  - {e}" for e in result.get("errors", []))
    return (
        "Document-source preflight failed (training stream not readable).\n"
        f"{err_lines}\n"
        "Fix ``fine_tuning_dataset_id`` / Hub access / shard paths, or use "
        "``--skip-data-preflight`` only for debugging."
    )
