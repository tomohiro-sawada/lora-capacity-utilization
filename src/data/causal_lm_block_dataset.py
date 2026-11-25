"""PyTorch iterable dataset for causal LM fixed-length blocks.

Streams documents from a DatasetDocumentSource, builds blocks via
DocumentBlockBuilder, and yields dicts ready for the model forward pass.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from torch.utils.data import IterableDataset

from data.document_packing import DocumentBlockBuilder
from data.document_source import DatasetDocumentSource

if TYPE_CHECKING:
    pass


class CausalLmBlockDataset(IterableDataset[dict[str, Any]]):
    """Iterable dataset that yields fixed-length block dicts for causal LM.

    Uses a document source to stream serialized documents and a block
    builder to produce input_ids, attention_mask, and labels. Does not
    know dataset field names or model-specific logic.
    """

    def __init__(
        self,
        document_source: DatasetDocumentSource,
        block_builder: DocumentBlockBuilder,
        split_name: str = "train",
        *,
        resume_skip_blocks: int = 0,
    ) -> None:
        self._source = document_source
        self._builder = block_builder
        self._split_name = split_name
        self._resume_skip_blocks = max(0, int(resume_skip_blocks))

    def __iter__(self) -> Any:
        documents = self._source.iter_serialized_documents(self._split_name)
        blocks_iter = self._builder.iter_blocks_from_documents(documents)
        skip_n = self._resume_skip_blocks
        # The cursor is a position inside the interrupted epoch. Later passes
        # over this dataset start from the beginning.
        self._resume_skip_blocks = 0
        while skip_n > 0:
            try:
                next(blocks_iter)
            except StopIteration:
                break
            skip_n -= 1
        yield from blocks_iter
