"""Aya dataset (CohereLabs/aya_dataset) document source for training.

Loads the ``CohereLabs/aya_dataset`` default config and filters examples by
language (e.g. Hausa, Indonesian, Kurdish). Each row is prompt/target style
(``inputs`` / ``targets``, with fallbacks for ``prompt`` / ``completion``),
serialized with the same Query/Response template as GSM8K
so ``assistant_only`` supervision applies only to the target span.

Splits: ``train`` and ``test``. When ``validation`` is requested, we map to
``test``. Any other split name raises; it never falls back to ``train``. A
language can have no rows in ``test`` (Hausa has none), in which case that split
yields no documents.
"""

from __future__ import annotations

from typing import Any, Iterator

from datasets import load_dataset

from data.datasets.provenance import record_hub_dataset_load
from data.serialization import (
    segment_query_response,
    serialize_query_response,
)
from data.text_segments import SegmentedDocument


DATASET_ID_PREFIX = "CohereLabs/aya_dataset"
CONFIG_NAME = "default"
# Bump when row→document mapping changes (epoch token budget cache / provenance).
TEMPLATE_VERSION = "v2"

_AVAILABLE_SPLITS = frozenset({"train", "test"})


def _resolve_split(split_name: str) -> str:
    if split_name == "validation":
        return "test"
    if split_name in _AVAILABLE_SPLITS:
        return split_name
    # Never substitute train: a mistyped held-out split must not read training data.
    raise ValueError(
        f"Unsupported split {split_name!r} for {DATASET_ID_PREFIX}; use 'train', "
        "'test', or 'validation' (which maps to the source 'test' split)"
    )


def _extract_query_response(row: dict[str, Any]) -> tuple[str, str]:
    """Return (query, response) from an Aya default-config row.

    Hub schema uses ``inputs`` / ``targets``; some docs or mirrors use
    ``prompt`` / ``completion``.
    """
    if "inputs" in row and row["inputs"] is not None:
        query = str(row["inputs"])
    elif "prompt" in row and row["prompt"] is not None:
        query = str(row["prompt"])
    else:
        query = ""

    if "targets" in row and row["targets"] is not None:
        response = str(row["targets"])
    elif "completion" in row and row["completion"] is not None:
        response = str(row["completion"])
    else:
        response = ""

    return query, response


class AyaLanguageDocumentSource:
    """Document source for a single Aya language within the default config."""

    def __init__(
        self,
        language: str,
        cache_dir: str | None = None,
        *,
        revision: str | None = None,
    ) -> None:
        self._language = str(language)
        self._cache_dir = cache_dir
        self._revision = revision

    @property
    def dataset_id(self) -> str:
        return f"{DATASET_ID_PREFIX}:{self._language}"

    @property
    def template_version(self) -> str:
        return TEMPLATE_VERSION

    def _load_split(self, split_name: str):
        hf_split = _resolve_split(split_name)
        kwargs = {"revision": self._revision} if self._revision is not None else {}
        ds = load_dataset(
            DATASET_ID_PREFIX,
            CONFIG_NAME,
            split=hf_split,
            cache_dir=self._cache_dir,
            verification_mode="no_checks",
            **kwargs,
        )
        record_hub_dataset_load(
            ds,
            dataset_id=self.dataset_id,
            repo_id=DATASET_ID_PREFIX,
            config_name=CONFIG_NAME,
            requested_split=split_name,
            source_split=hf_split,
            requested_revision=self._revision,
        )
        return ds

    def iter_serialized_documents(self, split_name: str) -> Iterator[str]:
        ds = self._load_split(split_name)
        target = self._language.casefold()
        for row in ds:
            lang = str(row.get("language", "")).casefold()
            if lang != target:
                continue
            q, r = _extract_query_response(dict(row))
            yield serialize_query_response(q, r)

    def iter_segmented_documents(self, split_name: str) -> Iterator[SegmentedDocument]:
        ds = self._load_split(split_name)
        target = self._language.casefold()
        for row in ds:
            lang = str(row.get("language", "")).casefold()
            if lang != target:
                continue
            q, r = _extract_query_response(dict(row))
            yield segment_query_response(q, r)

    def get_document_stratum(self, example: dict) -> str | None:
        # Stratum is the language string so that fractional / future sampling
        # can respect per-language proportions.
        return str(example.get("language", self._language))
