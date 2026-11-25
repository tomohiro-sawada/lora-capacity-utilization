"""WMT19 translation document source for training.

Supports subsets ``cs-en``, ``fr-de``, and ``de-en`` from the ``wmt/wmt19``
dataset on Hugging Face. Serializes each row as a simple parallel text pair.

Splits: uses the HF ``train`` and ``validation`` splits as-is. Any other split
name (including ``test``, which this dataset does not serve) raises; it never
falls back to ``train``.
"""

from __future__ import annotations

from typing import Iterator

from datasets import load_dataset

from data.datasets.provenance import record_hub_dataset_load
from data.serialization import segment_parallel_src_tgt, serialize_wikitext_example
from data.text_segments import SegmentedDocument


DATASET_ID_PREFIX = "wmt/wmt19"
TEMPLATE_VERSION = "v1"

_SUPPORTED_SUBSETS = frozenset({"cs-en", "fr-de", "de-en"})
_AVAILABLE_SPLITS = frozenset({"train", "validation"})


def _resolve_split(split_name: str) -> str:
    if split_name in _AVAILABLE_SPLITS:
        return split_name
    # Never substitute train: a mistyped held-out split must not read training data.
    raise ValueError(
        f"Unsupported split {split_name!r} for {DATASET_ID_PREFIX}; "
        "use 'train' or 'validation'"
    )


def _parse_dataset_id(dataset_id: str) -> str:
    """Extract subset (e.g. cs-en) from canonical id ``wmt/wmt19:cs-en``."""
    if not dataset_id.startswith(f"{DATASET_ID_PREFIX}:"):
        raise ValueError(f"Unsupported WMT19 dataset id: {dataset_id!r}")
    subset = dataset_id.split(":", maxsplit=1)[1]
    if subset not in _SUPPORTED_SUBSETS:
        raise ValueError(
            f"Unsupported WMT19 subset {subset!r}; supported: {sorted(_SUPPORTED_SUBSETS)}"
        )
    return subset


class Wmt19DocumentSource:
    """Document source for wmt/wmt19 (selected language direction)."""

    def __init__(
        self, subset: str, cache_dir: str | None = None, *, revision: str | None = None
    ) -> None:
        if subset not in _SUPPORTED_SUBSETS:
            raise ValueError(
                f"Unsupported WMT19 subset {subset!r}; supported: {sorted(_SUPPORTED_SUBSETS)}"
            )
        self._subset = subset
        self._cache_dir = cache_dir
        self._revision = revision

    @property
    def dataset_id(self) -> str:
        return f"{DATASET_ID_PREFIX}:{self._subset}"

    @property
    def template_version(self) -> str:
        return TEMPLATE_VERSION

    def _load_split(self, split_name: str):
        hf_split = _resolve_split(split_name)
        kwargs = {"revision": self._revision} if self._revision is not None else {}
        ds = load_dataset(
            DATASET_ID_PREFIX,
            self._subset,
            split=hf_split,
            cache_dir=self._cache_dir,
            verification_mode="no_checks",
            **kwargs,
        )
        record_hub_dataset_load(
            ds,
            dataset_id=self.dataset_id,
            repo_id=DATASET_ID_PREFIX,
            config_name=self._subset,
            requested_split=split_name,
            source_split=hf_split,
            requested_revision=self._revision,
        )
        return ds

    def iter_serialized_documents(self, split_name: str) -> Iterator[str]:
        ds = self._load_split(split_name)
        # WMT19 rows use a `translation` dict with language keys.
        for row in ds:
            tr = dict(row.get("translation") or {})
            # Use the subset order as src-target.
            src_lang, tgt_lang = self._subset.split("-", maxsplit=1)
            src = tr.get(src_lang, "")
            tgt = tr.get(tgt_lang, "")
            # Text-only serialization: source and target joined by a blank line.
            example = {"text": f"{src}\n\n{tgt}"}
            yield serialize_wikitext_example(example)

    def iter_segmented_documents(self, split_name: str) -> Iterator[SegmentedDocument]:
        ds = self._load_split(split_name)
        for row in ds:
            tr = dict(row.get("translation") or {})
            src_lang, tgt_lang = self._subset.split("-", maxsplit=1)
            src = tr.get(src_lang, "")
            tgt = tr.get(tgt_lang, "")
            yield segment_parallel_src_tgt(src, tgt)

    def get_document_stratum(self, example: dict) -> str | None:
        del example
        # Homogeneous translation corpus; no explicit strata.
        return None
