"""E2E: SegmentBlockBuilder padding/EOS matches DocumentBlockBuilder when fully supervised."""

from __future__ import annotations

from data.document_packing import LABEL_IGNORE_INDEX, DocumentBlockBuilder
from data.segment_block_builder import SegmentBlockBuilder
from data.text_segments import SegmentedDocument, TextSegment

from tests.data.conftest import _make_fake_tokenizer


def test_fully_supervised_segment_block_matches_document_block():
    """One supervised span + EOS should match flat string tokenization in DocumentBlockBuilder."""
    tokenizer = _make_fake_tokenizer(pad_token_id=99, eos_token_id=1, token_offset=10)
    L = 6
    text = "ab"
    doc = SegmentedDocument(
        segments=[TextSegment(text, supervised=True)],
        supervise_final_eos=True,
    )
    seg_b = SegmentBlockBuilder(
        tokenizer=tokenizer,
        context_length_tokens=L,
        append_eos_to_each_document=True,
        pack_documents_into_blocks=False,
        pad_to_context_length=True,
    )
    doc_b = DocumentBlockBuilder(
        tokenizer=tokenizer,
        context_length_tokens=L,
        append_eos_to_each_document=True,
        pack_documents_into_blocks=False,
        pad_to_context_length=True,
    )
    seg_block = next(seg_b.iter_blocks_from_segmented_documents([doc]))
    doc_block = next(doc_b.iter_blocks_from_documents([text]))
    assert seg_block["input_ids"] == doc_block["input_ids"]
    assert seg_block["labels"] == doc_block["labels"]
    assert seg_block["attention_mask"] == doc_block["attention_mask"]


def test_segment_pad_positions_ignore_index():
    tokenizer = _make_fake_tokenizer(pad_token_id=99, eos_token_id=1, token_offset=10)
    doc = SegmentedDocument(
        segments=[TextSegment("ab", supervised=True)],
        supervise_final_eos=True,
    )
    builder = SegmentBlockBuilder(
        tokenizer=tokenizer,
        context_length_tokens=6,
        append_eos_to_each_document=True,
        pack_documents_into_blocks=False,
        pad_to_context_length=True,
    )
    block = next(builder.iter_blocks_from_segmented_documents([doc]))
    pad_id = 99
    eos_id = 1
    assert block["input_ids"][:3] == [ord("a") + 10, ord("b") + 10, eos_id]
    assert block["input_ids"][3:] == [pad_id, pad_id, pad_id]
    assert block["labels"][3:] == [
        LABEL_IGNORE_INDEX,
        LABEL_IGNORE_INDEX,
        LABEL_IGNORE_INDEX,
    ]
