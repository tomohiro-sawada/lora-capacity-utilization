"""E2E tests: EOS and padding labels, pack vs no-pack first block for single document."""

from __future__ import annotations

from data.document_packing import LABEL_IGNORE_INDEX, DocumentBlockBuilder

from tests.data.conftest import _make_fake_tokenizer


def test_eos_and_pad_positions_labels_ignore_index():
    """When padded, last positions are pad; labels at pad positions are ignore index."""
    # Use non-zero pad_token_id so "pad_token_id or eos_token_id" in builder uses pad_id
    tokenizer = _make_fake_tokenizer(pad_token_id=99, eos_token_id=1, token_offset=10)
    builder = DocumentBlockBuilder(
        tokenizer=tokenizer,
        context_length_tokens=6,
        append_eos_to_each_document=True,
        pack_documents_into_blocks=False,
        pad_to_context_length=True,
    )
    docs = ["ab"]  # [107, 108] + EOS = [107, 108, 1] -> 3 tokens; pad to 6
    blocks = list(builder.iter_blocks_from_documents(docs))
    assert len(blocks) == 1
    block = blocks[0]
    input_ids = block["input_ids"]
    labels = block["labels"]
    attention_mask = block["attention_mask"]
    pad_id = 99
    eos_id = 1
    # Content: [107, 108, 1]; then pad_id for positions 3, 4, 5
    assert len(input_ids) == 6
    assert input_ids[:3] == [107, 108, eos_id]
    assert input_ids[3:] == [pad_id, pad_id, pad_id]
    assert attention_mask[:3] == [1, 1, 1]
    assert attention_mask[3:] == [0, 0, 0]
    assert labels[:3] == [107, 108, eos_id]
    assert labels[3:] == [LABEL_IGNORE_INDEX, LABEL_IGNORE_INDEX, LABEL_IGNORE_INDEX]


def test_pack_vs_no_pack_first_block_identical_for_single_document():
    """One document long enough for one full block: first block identical in pack vs no-pack."""
    tokenizer = _make_fake_tokenizer(pad_token_id=99, eos_token_id=1, token_offset=10)
    L = 5
    # Document that yields exactly L tokens: 4 content + EOS
    doc = "abcd"  # 4 chars -> 4 tokens + EOS = 5
    docs = [doc]

    builder_no_pack = DocumentBlockBuilder(
        tokenizer=tokenizer,
        context_length_tokens=L,
        append_eos_to_each_document=True,
        pack_documents_into_blocks=False,
        pad_to_context_length=True,
    )
    blocks_no_pack = list(builder_no_pack.iter_blocks_from_documents(docs))
    assert len(blocks_no_pack) >= 1
    first_no_pack = blocks_no_pack[0]

    builder_pack = DocumentBlockBuilder(
        tokenizer=tokenizer,
        context_length_tokens=L,
        append_eos_to_each_document=True,
        pack_documents_into_blocks=True,
        pad_to_context_length=True,
    )
    blocks_pack = list(builder_pack.iter_blocks_from_documents(docs))
    assert len(blocks_pack) >= 1
    first_pack = blocks_pack[0]

    assert first_no_pack["input_ids"] == first_pack["input_ids"], (
        "First block input_ids should match for single document in pack vs no-pack"
    )
    assert first_no_pack["labels"] == first_pack["labels"], (
        "First block labels should match for single document in pack vs no-pack"
    )
    assert first_no_pack["attention_mask"] == first_pack["attention_mask"]
