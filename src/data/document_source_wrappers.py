"""Small DatasetDocumentSource wrappers used by the training pipeline."""

from __future__ import annotations

import random
from itertools import islice
from typing import Iterator

from data.document_source import DatasetDocumentSource
from data.text_segments import SegmentedDocument, TextSegment


def _buffer_shuffled_segmented_documents(
    base: Iterator[SegmentedDocument],
    buffer_size: int,
    seed: int,
) -> Iterator[SegmentedDocument]:
    """Match ``datasets.iterable_dataset.BufferShuffledExamplesIterable`` swap policy.

    Streams without materializing the full dataset; yields a uniform-random sample
    from a fixed-size memory buffer when full.
    """
    rng = random.Random(int(seed))
    mem_buffer: list[SegmentedDocument] = []
    buf = int(buffer_size)
    if buf < 1:
        raise ValueError("buffer_size must be >= 1")
    for x in base:
        if len(mem_buffer) == buf:
            i = rng.randrange(buf)
            yield mem_buffer[i]
            mem_buffer[i] = x
        else:
            mem_buffer.append(x)
    rng.shuffle(mem_buffer)
    yield from mem_buffer


class BufferShuffledDocumentSource:
    """Shuffle a document stream with a bounded-memory swap buffer.

    ``IterableDataset`` training cannot rely on DataLoader shuffling; this wrapper
    decorrelates long-range row order for HF map-style sources while keeping peak
    memory proportional to ``buffer_size`` documents.
    """

    def __init__(
        self,
        base_source: DatasetDocumentSource,
        buffer_size: int,
        shuffle_seed: int,
    ) -> None:
        self._base_source = base_source
        self._buffer_size = int(buffer_size)
        if self._buffer_size < 1:
            raise ValueError(
                "buffer_size must be >= 1 when using BufferShuffledDocumentSource"
            )
        self._shuffle_seed = int(shuffle_seed)

    @property
    def dataset_id(self) -> str:
        return self._base_source.dataset_id

    @property
    def template_version(self) -> str:
        return (
            f"{self._base_source.template_version}|shuffle_buf_{self._buffer_size}_v1"
        )

    def iter_segmented_documents(self, split_name: str) -> Iterator[SegmentedDocument]:
        base_iter = getattr(self._base_source, "iter_segmented_documents", None)
        if callable(base_iter):
            yield from _buffer_shuffled_segmented_documents(
                base_iter(split_name), self._buffer_size, self._shuffle_seed
            )
            return
        flat_iter = (
            SegmentedDocument(
                [TextSegment(text, supervised=True)], supervise_final_eos=True
            )
            for text in self._base_source.iter_serialized_documents(split_name)
        )
        yield from _buffer_shuffled_segmented_documents(
            flat_iter, self._buffer_size, self._shuffle_seed
        )

    def iter_serialized_documents(self, split_name: str) -> Iterator[str]:
        for doc in self.iter_segmented_documents(split_name):
            yield doc.flat_text()

    def get_document_stratum(self, example: dict) -> str | None:
        return self._base_source.get_document_stratum(example)


class TakeNDocumentsDocumentSource:
    """Wrap a document source and expose only the first ``max_documents`` items."""

    def __init__(self, base_source: DatasetDocumentSource, max_documents: int) -> None:
        self._base_source = base_source
        self._max_documents = int(max_documents)

    @property
    def dataset_id(self) -> str:
        return self._base_source.dataset_id

    @property
    def template_version(self) -> str:
        return self._base_source.template_version

    def iter_serialized_documents(self, split_name: str) -> Iterator[str]:
        yield from islice(
            self._base_source.iter_serialized_documents(split_name),
            self._max_documents,
        )

    def iter_segmented_documents(self, split_name: str) -> Iterator[SegmentedDocument]:
        base_iter = getattr(self._base_source, "iter_segmented_documents", None)
        if callable(base_iter):
            yield from islice(base_iter(split_name), self._max_documents)
            return
        yield from islice(
            (
                SegmentedDocument([TextSegment(t, supervised=True)], True)
                for t in self._base_source.iter_serialized_documents(split_name)
            ),
            self._max_documents,
        )

    def get_document_stratum(self, example: dict) -> str | None:
        return self._base_source.get_document_stratum(example)


def _iter_segmented_or_flat_strings(
    source: DatasetDocumentSource,
    split_name: str,
) -> Iterator[SegmentedDocument]:
    """Yield segmented docs from ``iter_segmented_documents`` if present else wrap flat strings."""
    seg_iter = getattr(source, "iter_segmented_documents", None)
    if callable(seg_iter):
        yield from seg_iter(split_name)
        return
    for text in source.iter_serialized_documents(split_name):
        yield SegmentedDocument(
            [TextSegment(text, supervised=True)],
            supervise_final_eos=True,
        )


class InterleavingDocumentSource:
    """Interleave multiple ``DatasetDocumentSource`` streams with RNG subset choice.

    Each yielded document is drawn entirely from one child source (uniform or
    weighted). On child iterator exhaustion, the iterator is recreated when
    ``recycle_exhausted`` is True (default), matching infinite HF streaming.
    """

    def __init__(
        self,
        sources: list[DatasetDocumentSource],
        *,
        seed: int,
        weights: list[float] | None = None,
        recycle_exhausted: bool = True,
        dataset_id_override: str | None = None,
        template_version_override: str | None = None,
    ) -> None:
        if not sources:
            raise ValueError("InterleavingDocumentSource requires at least one source")
        self._sources = list(sources)
        self._seed = int(seed)
        self._weights = list(weights) if weights is not None else None
        self._recycle = bool(recycle_exhausted)
        self._dataset_id_override = dataset_id_override
        self._template_version_override = template_version_override
        if self._weights is not None:
            if len(self._weights) != len(self._sources):
                raise ValueError(
                    "weights length must match sources length: "
                    f"{len(self._weights)} != {len(self._sources)}"
                )
            if any(w <= 0 for w in self._weights):
                raise ValueError("weights must be positive when set")

    @property
    def dataset_id(self) -> str:
        if self._dataset_id_override:
            return self._dataset_id_override
        joined = "+".join(s.dataset_id for s in self._sources)
        return f"interleave[{joined}]"

    @property
    def template_version(self) -> str:
        if self._template_version_override:
            return self._template_version_override
        versions = sorted({s.template_version for s in self._sources})
        return "|".join(versions)

    def iter_segmented_documents(self, split_name: str) -> Iterator[SegmentedDocument]:
        rng = random.Random(self._seed)
        n = len(self._sources)
        weights = self._weights if self._weights is not None else [1.0] * n
        total_w = float(sum(weights))
        probs = [float(w) / total_w for w in weights]

        def make_iter(idx: int) -> Iterator[SegmentedDocument]:
            return iter(_iter_segmented_or_flat_strings(self._sources[idx], split_name))

        child_iters = [make_iter(i) for i in range(n)]
        # Children found to have no document for this split. The draw below is
        # still made for them, so the seeded order of the others is unchanged.
        empty: set[int] = set()

        while True:
            idx = rng.choices(range(n), weights=probs, k=1)[0]
            if idx in empty:
                continue
            try:
                yield next(child_iters[idx])
            except StopIteration:
                if not self._recycle:
                    return
                child_iters[idx] = make_iter(idx)
                try:
                    document = next(child_iters[idx])
                except StopIteration:
                    # Empty child for this split: do not reopen it, and end the
                    # stream once every child is known to be empty.
                    empty.add(idx)
                    if len(empty) == n:
                        return
                    continue
                yield document

    def iter_serialized_documents(self, split_name: str) -> Iterator[str]:
        for doc in self.iter_segmented_documents(split_name):
            yield doc.flat_text()

    def get_document_stratum(self, example: dict) -> str | None:
        del example
        return None


class FractionalDocumentSource:
    """Wrap a document source and expose an approximate fraction of documents.

    Keeps every ``step``-th document in the underlying iterator, where
    ``step = max(1, round(1 / fraction))``. This is deterministic given the
    base source order and avoids loading the dataset twice to count examples.

    Intended for coarse pilot runs (e.g. ~1% of the train split).
    """

    def __init__(self, base_source: DatasetDocumentSource, fraction: float) -> None:
        if not (0.0 < float(fraction) <= 1.0):
            raise ValueError(f"fraction must be in (0, 1], got {fraction}")
        self._base_source = base_source
        self._fraction = float(fraction)
        step = round(1.0 / self._fraction)
        self._step = max(1, int(step))

    @property
    def dataset_id(self) -> str:
        return self._base_source.dataset_id

    @property
    def template_version(self) -> str:
        return self._base_source.template_version

    def iter_serialized_documents(self, split_name: str) -> Iterator[str]:
        for idx, doc in enumerate(
            self._base_source.iter_serialized_documents(split_name)
        ):
            if idx % self._step == 0:
                yield doc

    def iter_segmented_documents(self, split_name: str) -> Iterator[SegmentedDocument]:
        base_iter = getattr(self._base_source, "iter_segmented_documents", None)
        if callable(base_iter):
            for idx, doc in enumerate(base_iter(split_name)):
                if idx % self._step == 0:
                    yield doc
            return
        for idx, text in enumerate(
            self._base_source.iter_serialized_documents(split_name)
        ):
            if idx % self._step == 0:
                yield SegmentedDocument(
                    [TextSegment(text, supervised=True)],
                    supervise_final_eos=True,
                )

    def get_document_stratum(self, example: dict) -> str | None:
        return self._base_source.get_document_stratum(example)
