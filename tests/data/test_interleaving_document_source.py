"""Mixture interleaving over in-memory sources (no Hub I/O).

``mix:`` training streams are built on ``InterleavingDocumentSource``. These
tests cover its seeded order on the flat path and its segmented output through
the same block builder that assistant-only supervision uses.
"""

from __future__ import annotations

from collections.abc import Iterator
from itertools import islice

from data.document_source_wrappers import InterleavingDocumentSource
from data.segment_block_builder import SegmentBlockBuilder
from data.serialization import segment_tulu_v2_example
from data.text_segments import SegmentedDocument, TextSegment

from tests.data.conftest import _make_fake_tokenizer


class _FlatInMemorySource:
    """Yields preformatted document strings."""

    def __init__(self, documents: list[str], dataset_id: str) -> None:
        self._documents = documents
        self._dataset_id = dataset_id

    @property
    def dataset_id(self) -> str:
        return self._dataset_id

    @property
    def template_version(self) -> str:
        return "v1"

    def iter_serialized_documents(self, split_name: str) -> Iterator[str]:
        del split_name
        yield from self._documents

    def get_document_stratum(self, example: dict) -> None:
        del example
        return None


class _StaticSegmentSource:
    """Yields a fixed list of SegmentedDocument repeatedly."""

    def __init__(self, docs: list[SegmentedDocument], name: str) -> None:
        self._docs = docs
        self._name = name

    @property
    def dataset_id(self) -> str:
        return self._name

    @property
    def template_version(self) -> str:
        return "t"

    def iter_segmented_documents(self, split_name: str):
        del split_name
        while True:
            yield from self._docs

    def get_document_stratum(self, example: dict) -> str | None:
        del example
        return None


def test_interleaving_subset_sequence_is_deterministic() -> None:
    s1 = _FlatInMemorySource(["A\n"] * 500, "src_a")
    s2 = _FlatInMemorySource(["B\n"] * 500, "src_b")
    mix = InterleavingDocumentSource([s1, s2], seed=2025, recycle_exhausted=True)

    def take_prefix() -> list[str]:
        return [t.strip() for t in islice(mix.iter_serialized_documents("train"), 64)]

    a = take_prefix()
    b = take_prefix()
    assert a == b
    assert set(a) <= {"A", "B"}


def test_interleaving_with_segment_block_builder_produces_block_tensors() -> None:
    """Interleaved segmented and plain documents take the same block path."""
    doc_chat = segment_tulu_v2_example(
        {
            "messages": [
                {"role": "user", "content": "uu"},
                {"role": "assistant", "content": "aa"},
            ]
        }
    )
    s1 = _StaticSegmentSource([doc_chat], "a")
    s2 = _StaticSegmentSource(
        [SegmentedDocument([TextSegment("plain\n", supervised=True)], True)], "b"
    )
    mix = InterleavingDocumentSource([s1, s2], seed=0, recycle_exhausted=True)
    tok = _make_fake_tokenizer(pad_token_id=0, eos_token_id=1, token_offset=10)
    builder = SegmentBlockBuilder(
        tokenizer=tok,
        context_length_tokens=64,
        append_eos_to_each_document=True,
        pack_documents_into_blocks=False,
        pad_to_context_length=True,
    )
    for doc, _ in zip(mix.iter_segmented_documents("train"), range(12)):
        block = next(builder.iter_blocks_from_segmented_documents([doc]))
        assert "input_ids" in block and "labels" in block and "attention_mask" in block
        n = len(block["input_ids"])
        assert n == len(block["labels"]) == len(block["attention_mask"])


class _CountingEmptySource(_FlatInMemorySource):
    """A source with no documents for the split; counts how often it is opened."""

    def __init__(self, dataset_id: str, *, limit: int = 50) -> None:
        super().__init__([], dataset_id)
        self.opened = 0
        self._limit = limit

    def iter_serialized_documents(self, split_name: str) -> Iterator[str]:
        del split_name
        self.opened += 1
        # Fail instead of spinning if the mixture keeps reopening this source.
        assert self.opened <= self._limit, "empty source reopened without end"
        return iter(())


def test_mixture_whose_sources_are_all_empty_ends() -> None:
    """An evaluation split with no rows in any source must end, not spin."""
    sources = [_CountingEmptySource("first"), _CountingEmptySource("second")]
    mixture = InterleavingDocumentSource(sources, seed=0)

    assert list(mixture.iter_serialized_documents("validation")) == []


def test_empty_source_is_not_reopened_and_leaves_the_order_unchanged() -> None:
    """One empty source among others: same seeded order, opened twice at most.

    The expected order replays the documented rule independently: draw a
    source per step from the seeded generator, skip the empty one, and cycle
    through each remaining source's documents.
    """
    import random
    from itertools import cycle

    documents = {0: ["a1", "a2"], 2: ["b1", "b2", "b3"]}
    empty = _CountingEmptySource("empty")
    mixture = InterleavingDocumentSource(
        [
            _FlatInMemorySource(documents[0], "first"),
            empty,
            _FlatInMemorySource(documents[2], "third"),
        ],
        seed=11,
    )

    observed = list(islice(mixture.iter_serialized_documents("validation"), 40))

    rng = random.Random(11)
    cycles = {index: cycle(docs) for index, docs in documents.items()}
    expected: list[str] = []
    while len(expected) < 40:
        index = rng.choices(range(3), weights=[1 / 3] * 3, k=1)[0]
        if index in cycles:
            expected.append(next(cycles[index]))
    assert observed == expected
    assert empty.opened <= 2
