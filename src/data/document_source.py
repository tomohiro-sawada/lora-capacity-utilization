"""Document source interface for training datasets.

A DatasetDocumentSource loads an HF dataset split, serializes each example
to a document string (with the shared section headers), and exposes a stratum
key for future stratified subsampling. Training consumes only this interface;
dataset field names stay confined to the implementations.
"""

from __future__ import annotations

from typing import Iterator, Protocol


class DatasetDocumentSource(Protocol):
    """Protocol for a dataset that yields serialized document strings.

    Implementations load Hugging Face datasets and serialize each row
    using the templates in ``data.serialization``.
    """

    @property
    def dataset_id(self) -> str:
        """Hugging Face dataset identifier (or config name) for logging."""
        ...

    @property
    def template_version(self) -> str:
        """Version string for the serialization template (bump on template change)."""
        ...

    def iter_serialized_documents(self, split_name: str) -> Iterator[str]:
        """Yield one serialized document string per example in the split.

        Args:
            split_name: Dataset split (e.g. "train", "validation", "test").

        Yields:
            Document strings, one per dataset row.
        """
        ...

    def get_document_stratum(self, example: dict) -> str | None:
        """Return the stratum key for an example, or None if no stratification.

        Used when subsampling/truncating to preserve stratum proportions.
        Sources without strata return None.
        """
        ...
