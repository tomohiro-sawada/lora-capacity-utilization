"""Per-dataset document sources for training.

Each source implements DatasetDocumentSource: load HF split, serialize
examples with the shared templates, and expose stratum for subsampling.

Imports are lazy so callers can use local sources without loading Hub providers.
"""

from __future__ import annotations

from importlib import import_module
from typing import Any

# Maps public symbol name -> (submodule, attribute). Loaded on first use.
_LAZY_EXPORTS: dict[str, str] = {
    "AyaLanguageDocumentSource": "data.datasets.aya_dataset",
    "Gsm8kDocumentSource": "data.datasets.gsm8k_dataset",
    "LocalJsonlDocumentSource": "data.datasets.local_jsonl_dataset",
    "LocalMessagesJsonlDocumentSource": "data.datasets.local_messages_jsonl_dataset",
    "Wmt19DocumentSource": "data.datasets.wmt19_dataset",
}

__all__ = list(_LAZY_EXPORTS.keys())


def __getattr__(name: str) -> Any:
    submod = _LAZY_EXPORTS.get(name)
    if submod is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    return getattr(import_module(submod), name)


def __dir__() -> list[str]:
    return sorted({*__all__, *globals().keys()})
