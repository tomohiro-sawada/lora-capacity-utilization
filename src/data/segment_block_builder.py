"""Build causal-LM blocks from segmented documents (assistant-only labels)."""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from typing import TYPE_CHECKING, Any

from data.document_packing import LABEL_IGNORE_INDEX
from data.text_segments import SegmentedDocument

if TYPE_CHECKING:
    from transformers import PreTrainedTokenizerBase


class SegmentBlockBuilder:
    """Tokenize ``SegmentedDocument`` examples with per-token supervision flags.

    Mirrors ``DocumentBlockBuilder`` packing/padding options; labels use
    ``LABEL_IGNORE_INDEX`` for unsupervised spans and padding.
    """

    def __init__(
        self,
        tokenizer: PreTrainedTokenizerBase,
        context_length_tokens: int,
        append_eos_to_each_document: bool = True,
        pack_documents_into_blocks: bool = False,
        pad_to_context_length: bool = True,
    ) -> None:
        self._tokenizer = tokenizer
        self._context_length_tokens = context_length_tokens
        self._append_eos = append_eos_to_each_document
        self._pack = pack_documents_into_blocks
        self._pad_to_context_length = pad_to_context_length
        self._pad_token_id = getattr(
            tokenizer,
            "pad_token_id",
            None,
        ) or getattr(tokenizer, "eos_token_id", 0)
        self._eos_token_id = getattr(tokenizer, "eos_token_id", None)

    def iter_blocks_from_segmented_documents(
        self,
        documents: Iterable[SegmentedDocument],
    ) -> Iterator[dict[str, Any]]:
        """Yield block dicts with ``input_ids``, ``attention_mask``, ``labels``."""
        L = self._context_length_tokens
        pad_id = self._pad_token_id
        eos_id = self._eos_token_id

        def tokenize_document(doc: SegmentedDocument) -> tuple[list[int], list[int]]:
            ids: list[int] = []
            labels: list[int] = []
            for seg in doc.segments:
                piece = self._tokenizer.encode(
                    seg.text,
                    add_special_tokens=False,
                    truncation=False,
                )
                for tid in piece:
                    ids.append(tid)
                    labels.append(
                        tid if seg.supervised else LABEL_IGNORE_INDEX,
                    )
            if self._append_eos and eos_id is not None:
                ids.append(eos_id)
                labels.append(
                    eos_id if doc.supervise_final_eos else LABEL_IGNORE_INDEX,
                )
            return ids, labels

        if self._pack:
            buffer_ids: list[int] = []
            buffer_labels: list[int] = []
            for doc in documents:
                di, dl = tokenize_document(doc)
                buffer_ids.extend(di)
                buffer_labels.extend(dl)
                while len(buffer_ids) >= L:
                    ci = buffer_ids[:L]
                    cl = buffer_labels[:L]
                    del buffer_ids[:L]
                    del buffer_labels[:L]
                    yield self._make_block_from_pair(ci, cl, L, pad_id)
            if buffer_ids:
                yield self._make_block_from_pair(buffer_ids, buffer_labels, L, pad_id)
        else:
            for doc in documents:
                ids, labels = tokenize_document(doc)
                for start in range(0, len(ids), L):
                    chunk_ids = ids[start : start + L]
                    chunk_labels = labels[start : start + L]
                    yield self._make_block_from_pair(chunk_ids, chunk_labels, L, pad_id)

    def _make_block_from_pair(
        self,
        chunk_ids: list[int],
        chunk_labels: list[int],
        target_len: int,
        pad_id: int,
    ) -> dict[str, Any]:
        assert len(chunk_ids) == len(chunk_labels)
        L = target_len
        n = len(chunk_ids)
        if not self._pad_to_context_length:
            input_ids = chunk_ids[:L] if n > L else chunk_ids
            labels = chunk_labels[:L] if n > L else chunk_labels
            attention_mask = [1] * len(input_ids)
            return {
                "input_ids": input_ids,
                "attention_mask": attention_mask,
                "labels": labels,
            }
        if n >= L:
            return {
                "input_ids": chunk_ids[:L],
                "attention_mask": [1] * L,
                "labels": chunk_labels[:L],
            }
        padding_len = L - n
        return {
            "input_ids": chunk_ids + [pad_id] * padding_len,
            "attention_mask": [1] * n + [0] * padding_len,
            "labels": chunk_labels + [LABEL_IGNORE_INDEX] * padding_len,
        }
