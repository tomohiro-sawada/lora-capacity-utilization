"""Collators for batching variable-length causal-LM blocks.

DynamicPaddingCollator pads each batch to the longest sequence in the batch
(or to a multiple of pad_to_multiple_of). Use with DocumentBlockBuilder when
pad_to_context_length is False.
"""

from __future__ import annotations

from typing import Any

import torch


def dynamic_padding_collate(
    batches: list[dict[str, Any]],
    pad_token_id: int,
    label_ignore_index: int = -100,
    pad_to_multiple_of: int | None = None,
) -> dict[str, torch.Tensor]:
    """Pad a list of block dicts to the batch max length and stack into tensors.

    Each block dict must have "input_ids", "attention_mask", and "labels" as
    lists of ints. Pads input_ids with pad_token_id, attention_mask with 0,
    labels with label_ignore_index. Returns stacked torch.long tensors of shape
    [batch_size, max_len].

    Args:
        batches: List of block dicts (variable-length sequences).
        pad_token_id: Token ID used for padding input_ids.
        label_ignore_index: Value used for padding labels (default -100).
        pad_to_multiple_of: If set, max_len is rounded up to a multiple of this
            (e.g. 8 for TensorCore-friendly sizes).

    Returns:
        Dict with "input_ids", "attention_mask", "labels" as torch.long tensors.
    """
    if not batches:
        raise ValueError("dynamic_padding_collate requires at least one block")
    lengths = [len(b["input_ids"]) for b in batches]
    max_len = max(lengths)
    if pad_to_multiple_of is not None and pad_to_multiple_of > 0:
        remainder = max_len % pad_to_multiple_of
        if remainder != 0:
            max_len += pad_to_multiple_of - remainder
    padded_input_ids: list[list[int]] = []
    padded_attention_mask: list[list[int]] = []
    padded_labels: list[list[int]] = []
    for b in batches:
        n = len(b["input_ids"])
        pad_len = max_len - n
        padded_input_ids.append(list(b["input_ids"]) + [pad_token_id] * pad_len)
        padded_attention_mask.append(list(b["attention_mask"]) + [0] * pad_len)
        padded_labels.append(list(b["labels"]) + [label_ignore_index] * pad_len)
    return {
        "input_ids": torch.tensor(padded_input_ids, dtype=torch.long),
        "attention_mask": torch.tensor(padded_attention_mask, dtype=torch.long),
        "labels": torch.tensor(padded_labels, dtype=torch.long),
    }


class DynamicPaddingCollator:
    """Callable that pads a batch of variable-length blocks to the batch max length."""

    def __init__(
        self,
        pad_token_id: int,
        label_ignore_index: int = -100,
        pad_to_multiple_of: int | None = None,
    ) -> None:
        self._pad_token_id = pad_token_id
        self._label_ignore_index = label_ignore_index
        self._pad_to_multiple_of = pad_to_multiple_of

    def __call__(self, batches: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        return dynamic_padding_collate(
            batches,
            pad_token_id=self._pad_token_id,
            label_ignore_index=self._label_ignore_index,
            pad_to_multiple_of=self._pad_to_multiple_of,
        )
