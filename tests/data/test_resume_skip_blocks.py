"""The resume cursor skips blocks in the interrupted epoch only."""

from __future__ import annotations

import pytest

from data.causal_lm_block_dataset import CausalLmBlockDataset
from data.causal_lm_segment_block_dataset import CausalLmSegmentBlockDataset


class _Source:
    def iter_serialized_documents(self, split_name: str):
        del split_name
        yield from ["a", "b", "c", "d"]


class _BlockPerDocument:
    """Stand-in builder: one block per document, labelled with the document."""

    def iter_blocks_from_documents(self, documents):
        for document in documents:
            yield {"document": document}

    iter_blocks_from_segmented_documents = iter_blocks_from_documents


@pytest.mark.parametrize(
    "dataset_class", [CausalLmBlockDataset, CausalLmSegmentBlockDataset]
)
def test_resume_skip_applies_to_the_first_pass_only(dataset_class, monkeypatch):
    if dataset_class is CausalLmSegmentBlockDataset:
        from data import causal_lm_segment_block_dataset as module

        monkeypatch.setattr(
            module,
            "iter_segmented_documents_from_source",
            lambda source, split_name: source.iter_serialized_documents(split_name),
        )
    dataset = dataset_class(
        _Source(), _BlockPerDocument(), split_name="train", resume_skip_blocks=3
    )

    first = [block["document"] for block in dataset]
    later = [[block["document"] for block in dataset] for _ in range(2)]

    assert first == ["d"]
    assert later == [["a", "b", "c", "d"]] * 2
