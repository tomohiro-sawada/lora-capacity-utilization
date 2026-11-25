"""Unit tests for DynamicPaddingCollator and dynamic_padding_collate."""

from __future__ import annotations

import pytest
import torch

from data.collators import (
    DynamicPaddingCollator,
    dynamic_padding_collate,
)
from data.document_packing import LABEL_IGNORE_INDEX


def test_dynamic_padding_collate_pads_to_batch_max():
    """Two examples with different lengths are padded to the batch max length."""
    batches = [
        {
            "input_ids": [1, 2, 3],
            "attention_mask": [1, 1, 1],
            "labels": [1, 2, 3],
        },
        {
            "input_ids": [4, 5],
            "attention_mask": [1, 1],
            "labels": [4, 5],
        },
    ]
    pad_token_id = 0
    out = dynamic_padding_collate(batches, pad_token_id=pad_token_id)
    assert out["input_ids"].shape == (2, 3)
    assert out["attention_mask"].shape == (2, 3)
    assert out["labels"].shape == (2, 3)
    # First row: no padding
    assert out["input_ids"][0].tolist() == [1, 2, 3]
    assert out["attention_mask"][0].tolist() == [1, 1, 1]
    assert out["labels"][0].tolist() == [1, 2, 3]
    # Second row: padded to length 3
    assert out["input_ids"][1].tolist() == [4, 5, pad_token_id]
    assert out["attention_mask"][1].tolist() == [1, 1, 0]
    assert out["labels"][1].tolist() == [4, 5, LABEL_IGNORE_INDEX]


def test_dynamic_padding_collate_pad_positions_ignore_index():
    """Pad positions have attention_mask=0, labels=-100, input_ids=pad_token_id."""
    batches = [
        {"input_ids": [10], "attention_mask": [1], "labels": [10]},
        {
            "input_ids": [20, 21, 22],
            "attention_mask": [1, 1, 1],
            "labels": [20, 21, 22],
        },
    ]
    pad_token_id = 99
    out = dynamic_padding_collate(
        batches, pad_token_id=pad_token_id, label_ignore_index=LABEL_IGNORE_INDEX
    )
    # First row padded to length 3
    assert out["input_ids"][0].tolist() == [10, pad_token_id, pad_token_id]
    assert out["attention_mask"][0].tolist() == [1, 0, 0]
    assert out["labels"][0].tolist() == [10, LABEL_IGNORE_INDEX, LABEL_IGNORE_INDEX]


def test_dynamic_padding_collate_pad_to_multiple_of():
    """When pad_to_multiple_of is set, max_len is rounded up."""
    batches = [
        {"input_ids": [1, 2], "attention_mask": [1, 1], "labels": [1, 2]},
        {"input_ids": [3], "attention_mask": [1], "labels": [3]},
    ]
    out = dynamic_padding_collate(batches, pad_token_id=0, pad_to_multiple_of=4)
    # max(lengths)=2, round up to 4
    assert out["input_ids"].shape == (2, 4)
    assert out["attention_mask"].shape == (2, 4)
    assert out["labels"].shape == (2, 4)


def test_dynamic_padding_collate_empty_raises():
    """Empty batch list raises ValueError."""
    with pytest.raises(ValueError, match="at least one"):
        dynamic_padding_collate([], pad_token_id=0)


def test_dynamic_padding_collator_callable():
    """DynamicPaddingCollator instance behaves like dynamic_padding_collate."""
    collator = DynamicPaddingCollator(
        pad_token_id=0, label_ignore_index=LABEL_IGNORE_INDEX
    )
    batches = [
        {"input_ids": [1, 2], "attention_mask": [1, 1], "labels": [1, 2]},
        {"input_ids": [3], "attention_mask": [1], "labels": [3]},
    ]
    out = collator(batches)
    assert isinstance(out["input_ids"], torch.Tensor)
    assert out["input_ids"].dtype == torch.long
    assert out["input_ids"].shape == (2, 2)
    assert out["labels"][1, 1].item() == LABEL_IGNORE_INDEX
