"""GSM8K document source for training.

Loads ``openai/gsm8k`` with config ``main``. Serializes ``question`` / ``answer``
with the Query/Response template.

Splits: ``train`` and ``test``. Requested ``validation`` maps to ``test``. Any
other split name raises; it never falls back to ``train``.
"""

from __future__ import annotations

from typing import Iterator

from datasets import load_dataset

from data.datasets.provenance import record_hub_dataset_load
from data.serialization import segment_gsm8k_example, serialize_gsm8k_example
from data.text_segments import SegmentedDocument


DATASET_ID = "openai/gsm8k"
CONFIG_NAME = "main"
TEMPLATE_VERSION = "v1"

_AVAILABLE_SPLITS = frozenset({"train", "test"})


def _resolve_split(split_name: str) -> str:
    if split_name == "validation":
        return "test"
    if split_name in _AVAILABLE_SPLITS:
        return split_name
    # Never substitute train: a mistyped held-out split must not read training data.
    raise ValueError(
        f"Unsupported split {split_name!r} for {DATASET_ID}; use 'train', 'test', "
        "or 'validation' (which maps to the source 'test' split)"
    )


class Gsm8kDocumentSource:
    """Document source for openai/gsm8k (main). No stratum."""

    def __init__(
        self, cache_dir: str | None = None, *, revision: str | None = None
    ) -> None:
        self._cache_dir = cache_dir
        self._revision = revision

    @property
    def dataset_id(self) -> str:
        return DATASET_ID

    @property
    def template_version(self) -> str:
        return TEMPLATE_VERSION

    def _load_split(self, split_name: str):
        hf_split = _resolve_split(split_name)
        kwargs = {"revision": self._revision} if self._revision is not None else {}
        ds = load_dataset(
            DATASET_ID,
            CONFIG_NAME,
            split=hf_split,
            cache_dir=self._cache_dir,
            verification_mode="no_checks",
            **kwargs,
        )
        record_hub_dataset_load(
            ds,
            dataset_id=self.dataset_id,
            repo_id=DATASET_ID,
            config_name=CONFIG_NAME,
            requested_split=split_name,
            source_split=hf_split,
            requested_revision=self._revision,
        )
        return ds

    def iter_serialized_documents(self, split_name: str) -> Iterator[str]:
        ds = self._load_split(split_name)
        for row in ds:
            yield serialize_gsm8k_example(dict(row))

    def iter_segmented_documents(self, split_name: str) -> Iterator[SegmentedDocument]:
        ds = self._load_split(split_name)
        for row in ds:
            yield segment_gsm8k_example(dict(row))

    def get_document_stratum(self, example: dict) -> None:
        del example
        return None
