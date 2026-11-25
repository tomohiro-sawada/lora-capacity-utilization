"""Iterable dataset: segmented documents -> blocks via ``SegmentBlockBuilder``."""

from __future__ import annotations

from collections.abc import Iterator
from typing import TYPE_CHECKING, Any

from torch.utils.data import IterableDataset

from data.segment_block_builder import SegmentBlockBuilder
from data.text_segments import SegmentedDocument, TextSegment

if TYPE_CHECKING:
    from data.document_source import DatasetDocumentSource


def iter_segmented_documents_from_source(
    source: DatasetDocumentSource,
    split_name: str,
) -> Iterator[SegmentedDocument]:
    """Yield one ``SegmentedDocument`` per example.

    If ``source`` implements ``iter_segmented_documents``, use it. Otherwise wrap
    each flat string as a single supervised span (plain-LM / WikiText-style).
    """
    iter_seg = getattr(source, "iter_segmented_documents", None)
    if callable(iter_seg):
        yield from iter_seg(split_name)
        return
    for text in source.iter_serialized_documents(split_name):
        yield SegmentedDocument(
            segments=[TextSegment(text, supervised=True)],
            supervise_final_eos=True,
        )


class CausalLmSegmentBlockDataset(IterableDataset[dict[str, Any]]):
    """Like ``CausalLmBlockDataset`` but streams ``SegmentedDocument`` rows."""

    def __init__(
        self,
        document_source: DatasetDocumentSource,
        block_builder: SegmentBlockBuilder,
        split_name: str = "train",
        *,
        resume_skip_blocks: int = 0,
    ) -> None:
        self._source = document_source
        self._builder = block_builder
        self._split_name = split_name
        self._resume_skip_blocks = max(0, int(resume_skip_blocks))

    def __iter__(self) -> Any:
        docs = iter_segmented_documents_from_source(self._source, self._split_name)
        blocks_iter = self._builder.iter_blocks_from_segmented_documents(docs)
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
