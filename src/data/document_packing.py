"""Document packing and block construction for training.

DocumentBlockBuilder turns serialized document strings into causal-LM blocks.
When pad_to_context_length is True, each block has length context_length_tokens
with padding and loss masking. When False, blocks are variable-length (no
padding); the collator is responsible for padding at batch time.
Default: no cross-document packing.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from transformers import PreTrainedTokenizerBase

# Sentinel for "ignore this position in loss" (HF CausalLM convention)
LABEL_IGNORE_INDEX = -100


class DocumentBlockBuilder:
    """Builds causal-LM blocks from serialized documents.

    When pad_to_context_length is True, each block has length context_length_tokens;
    padding positions get attention_mask=0 and labels=-100. When False, blocks
    are variable-length (no padding); use a dynamic-padding collator at batch time.
    When pack_documents_into_blocks is False, each block is from at most one
    document (no cross-doc boundaries).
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

    def iter_blocks_from_documents(
        self,
        documents: Iterable[str],
    ) -> Iterator[dict[str, Any]]:
        """Yield one block dict per chunk.

        When pad_to_context_length is True: each block has length
        context_length_tokens; padding positions have attention_mask=0 and
        labels=-100. When False: blocks are variable-length (len <=
        context_length_tokens); no padding or -100; collator must pad.

        Each block has:
            input_ids: list[int]
            attention_mask: list[int] (1 for real token, 0 for pad if padded)
            labels: list[int] (same as input_ids except -100 for pad if padded)

        When pack_documents_into_blocks is False, each block is derived from
        exactly one document (one or more chunks from that document).
        """
        L = self._context_length_tokens
        pad_id = self._pad_token_id
        eos_id = self._eos_token_id

        def tokenize(doc: str) -> list[int]:
            ids = self._tokenizer.encode(
                doc,
                add_special_tokens=False,
                truncation=False,
            )
            if self._append_eos and eos_id is not None:
                ids = ids + [eos_id]
            return ids

        if self._pack:
            # Stream: maintain a buffer, yield full chunks as docs arrive.
            # Never materialize all tokens; cross-document context allowed.
            buffer: list[int] = []
            for doc in documents:
                buffer.extend(tokenize(doc))
                while len(buffer) >= L:
                    chunk = buffer[:L]
                    del buffer[:L]
                    yield self._make_block(chunk, L, pad_id)
            if buffer:
                yield self._make_block(buffer, L, pad_id)
        else:
            # One document at a time; chunk each document's tokens only
            for doc in documents:
                ids = tokenize(doc)
                for start in range(0, len(ids), L):
                    chunk = ids[start : start + L]
                    yield self._make_block(chunk, L, pad_id)

    def _make_block(
        self,
        chunk: list[int],
        target_len: int,
        pad_id: int,
    ) -> dict[str, Any]:
        """Build a single block: optionally pad to target_len; set attention_mask and labels."""
        L = target_len
        n = len(chunk)
        if not self._pad_to_context_length:
            # Variable-length: no padding; collator will pad at batch time.
            input_ids = chunk[:L] if n > L else chunk
            attention_mask = [1] * len(input_ids)
            labels = list(input_ids)
            return {
                "input_ids": input_ids,
                "attention_mask": attention_mask,
                "labels": labels,
            }
        if n >= L:
            input_ids = chunk[:L]
            attention_mask = [1] * L
            labels = list(input_ids)
        else:
            padding_len = L - n
            input_ids = chunk + [pad_id] * padding_len
            attention_mask = [1] * n + [0] * padding_len
            labels = list(chunk) + [LABEL_IGNORE_INDEX] * padding_len
        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
        }
