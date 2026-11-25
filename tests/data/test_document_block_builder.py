"""Unit tests for DocumentBlockBuilder (padding, EOS, no cross-doc mixing)."""

from __future__ import annotations

import pytest

from data.document_packing import LABEL_IGNORE_INDEX, DocumentBlockBuilder

from tests.data.conftest import _make_fake_tokenizer


# --- Fixtures ---


@pytest.fixture
def tokenizer():
    """Fake tokenizer: pad=0, eos=1, tokens = ord(c)+10."""
    return _make_fake_tokenizer(pad_token_id=0, eos_token_id=1, token_offset=10)


# --- Tests: padding and labels ---


def test_block_builder_pads_short_chunk_and_masks_labels(tokenizer):
    """Padding positions have attention_mask=0 and labels=-100."""
    builder = DocumentBlockBuilder(
        tokenizer=tokenizer,
        context_length_tokens=5,
        append_eos_to_each_document=True,
        pack_documents_into_blocks=False,
    )
    docs = ["x"]  # encodes to [ord('x')+10] = [127], then + EOS = [127, 1]
    blocks = list(builder.iter_blocks_from_documents(docs))
    assert len(blocks) == 1
    block = blocks[0]
    assert len(block["input_ids"]) == 5
    assert len(block["attention_mask"]) == 5
    assert len(block["labels"]) == 5
    # First 2 positions: content; last 3: pad
    assert block["attention_mask"][:2] == [1, 1]
    assert block["attention_mask"][2:] == [0, 0, 0]
    assert block["labels"][:2] == block["input_ids"][:2]
    assert block["labels"][2:] == [LABEL_IGNORE_INDEX] * 3


def test_block_builder_full_chunk_no_padding(tokenizer):
    """Exactly L tokens: no padding, all labels non-ignored."""
    builder = DocumentBlockBuilder(
        tokenizer=tokenizer,
        context_length_tokens=3,
        append_eos_to_each_document=True,
        pack_documents_into_blocks=False,
    )
    docs = ["ab"]  # [107, 108] + EOS = [107, 108, 1] -> length 3
    blocks = list(builder.iter_blocks_from_documents(docs))
    assert len(blocks) == 1
    block = blocks[0]
    assert block["input_ids"] == [107, 108, 1]
    assert block["attention_mask"] == [1, 1, 1]
    assert block["labels"] == [107, 108, 1]


# --- Tests: dynamic padding (unpadded chunks) ---


def test_block_builder_unpadded_short_chunk_variable_length(tokenizer):
    """With pad_to_context_length=False, short doc yields variable-length block; no padding or -100."""
    builder = DocumentBlockBuilder(
        tokenizer=tokenizer,
        context_length_tokens=5,
        append_eos_to_each_document=True,
        pack_documents_into_blocks=False,
        pad_to_context_length=False,
    )
    docs = ["x"]  # tokenizer: ord('x')+10=130, + EOS=1 -> [130, 1], 2 tokens
    blocks = list(builder.iter_blocks_from_documents(docs))
    assert len(blocks) == 1
    block = blocks[0]
    assert len(block["input_ids"]) == 2
    assert block["input_ids"][0] == ord("x") + 10
    assert block["input_ids"][1] == 1
    assert block["attention_mask"] == [1, 1]
    assert block["labels"] == block["input_ids"]
    assert LABEL_IGNORE_INDEX not in block["labels"]


def test_block_builder_unpadded_full_chunk_no_extra_padding(tokenizer):
    """With pad_to_context_length=False, exactly L tokens yields block of length L, all ones mask."""
    builder = DocumentBlockBuilder(
        tokenizer=tokenizer,
        context_length_tokens=3,
        append_eos_to_each_document=True,
        pack_documents_into_blocks=False,
        pad_to_context_length=False,
    )
    docs = ["ab"]  # [107, 108, 1]
    blocks = list(builder.iter_blocks_from_documents(docs))
    assert len(blocks) == 1
    block = blocks[0]
    assert len(block["input_ids"]) == 3
    assert block["attention_mask"] == [1, 1, 1]
    assert block["labels"] == [107, 108, 1]
    assert LABEL_IGNORE_INDEX not in block["labels"]


# --- Tests: EOS ---


def test_block_builder_appends_eos_when_enabled(tokenizer):
    """With append_eos_to_each_document=True, EOS (1) appears at end of content."""
    builder = DocumentBlockBuilder(
        tokenizer=tokenizer,
        context_length_tokens=5,
        append_eos_to_each_document=True,
        pack_documents_into_blocks=False,
    )
    docs = ["x"]
    blocks = list(builder.iter_blocks_from_documents(docs))
    assert blocks[0]["input_ids"][1] == 1  # eos_token_id


def test_block_builder_no_eos_when_disabled(tokenizer):
    """With append_eos_to_each_document=False, no EOS token added."""
    builder = DocumentBlockBuilder(
        tokenizer=tokenizer,
        context_length_tokens=5,
        append_eos_to_each_document=False,
        pack_documents_into_blocks=False,
    )
    docs = ["x"]  # [127] only
    blocks = list(builder.iter_blocks_from_documents(docs))
    assert 1 not in blocks[0]["input_ids"][:1]  # no EOS in content


# --- Tests: no cross-document mixing when pack=False ---


def test_block_builder_no_cross_document_mixing_when_pack_false(tokenizer):
    """With pack_documents_into_blocks=False, each block comes from one doc only."""
    # Fake tokenizer: ord(c)+10. Doc1 "AA" -> [75, 75] + EOS = [75, 75, 1]
    # Doc2 "ZZ" -> ord('Z')+10=100, so [100, 100] + EOS = [100, 100, 1]
    builder = DocumentBlockBuilder(
        tokenizer=tokenizer,
        context_length_tokens=3,
        append_eos_to_each_document=True,
        pack_documents_into_blocks=False,
    )
    docs = ["AA", "ZZ"]
    blocks = list(builder.iter_blocks_from_documents(docs))
    assert len(blocks) == 2
    first_ids = set(blocks[0]["input_ids"])
    second_ids = set(blocks[1]["input_ids"])
    # No token from doc2 (100) in first block; no token from doc1 (75) in second
    assert 100 not in first_ids or first_ids == {0}  # 0 is pad
    assert 75 not in second_ids or second_ids == {0}
    assert blocks[0]["input_ids"][:3] == [75, 75, 1]
    assert blocks[1]["input_ids"][:3] == [100, 100, 1]


def test_block_builder_pack_true_concatenates_then_chunks(tokenizer):
    """With pack_documents_into_blocks=True, docs are concatenated then chunked (regression)."""
    builder = DocumentBlockBuilder(
        tokenizer=tokenizer,
        context_length_tokens=3,
        append_eos_to_each_document=True,
        pack_documents_into_blocks=True,
    )
    docs = [
        "A",
        "Z",
    ]  # [75,1] + [100,1] = [75,1,100,1] -> blocks [75,1,100], [1, pad, pad]
    blocks = list(builder.iter_blocks_from_documents(docs))
    assert len(blocks) == 2
    assert blocks[0]["input_ids"][:3] == [75, 1, 100]
    assert blocks[1]["input_ids"][0] == 1
    assert blocks[1]["attention_mask"][1:] == [0, 0]


def test_block_builder_pack_true_streaming_from_generator(tokenizer):
    """pack=True works with a lazy iterator; does not require materializing all docs."""
    builder = DocumentBlockBuilder(
        tokenizer=tokenizer,
        context_length_tokens=3,
        append_eos_to_each_document=True,
        pack_documents_into_blocks=True,
    )

    def doc_gen():
        yield "A"
        yield "Z"

    blocks = list(builder.iter_blocks_from_documents(doc_gen()))
    assert len(blocks) == 2
    assert blocks[0]["input_ids"][:3] == [75, 1, 100]
    assert blocks[1]["input_ids"][0] == 1


# --- Tests: valid-label invariants (trainer skip-bad-batch) ---


def test_block_builder_empty_document_with_eos_yields_one_valid_label(tokenizer):
    """Empty string with append_eos=True yields one token (EOS), so at least one valid label."""
    builder = DocumentBlockBuilder(
        tokenizer=tokenizer,
        context_length_tokens=4,
        append_eos_to_each_document=True,
        pack_documents_into_blocks=False,
    )
    blocks = list(builder.iter_blocks_from_documents([""]))
    assert len(blocks) == 1
    num_valid = sum(1 for lab in blocks[0]["labels"] if lab != LABEL_IGNORE_INDEX)
    assert num_valid >= 1, "Empty doc with EOS must yield at least one valid label"


def test_block_builder_empty_document_without_eos_yields_no_blocks(tokenizer):
    """Empty string with append_eos=False yields 0 tokens -> no blocks (nothing to chunk).

    Trainer never sees such a batch; empty-supervision is handled by shift-aware
    skip logic for blocks that have zero valid targets after causal shift.
    """
    builder = DocumentBlockBuilder(
        tokenizer=tokenizer,
        context_length_tokens=4,
        append_eos_to_each_document=False,
        pack_documents_into_blocks=False,
    )
    blocks = list(builder.iter_blocks_from_documents([""]))
    assert len(blocks) == 0


def test_block_builder_non_empty_document_every_block_has_at_least_one_valid_label(
    tokenizer,
):
    """Non-empty document yields blocks that each have at least one non-ignore label."""
    builder = DocumentBlockBuilder(
        tokenizer=tokenizer,
        context_length_tokens=4,
        append_eos_to_each_document=True,
        pack_documents_into_blocks=False,
    )
    blocks = list(builder.iter_blocks_from_documents(["x", "ab"]))
    assert len(blocks) >= 1
    for block in blocks:
        num_valid = sum(1 for lab in block["labels"] if lab != LABEL_IGNORE_INDEX)
        assert num_valid >= 1, (
            "Every block from a non-empty doc must have at least one valid label"
        )
