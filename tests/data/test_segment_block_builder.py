"""Tests for ``SegmentBlockBuilder`` label masking."""

from __future__ import annotations

from data.document_packing import LABEL_IGNORE_INDEX
from data.segment_block_builder import SegmentBlockBuilder
from data.serialization import (
    segment_gsm8k_example,
    segment_parallel_src_tgt,
    segment_tulu_v2_example,
)
from data.text_segments import SegmentedDocument, TextSegment

from tests.data.conftest import _make_fake_tokenizer


def _supervised_positions(labels: list[int]) -> set[int]:
    return {i for i, v in enumerate(labels) if v != LABEL_IGNORE_INDEX}


def test_chat_masks_non_assistant_tokens() -> None:
    tok = _make_fake_tokenizer(pad_token_id=0, eos_token_id=1, token_offset=10)
    doc = segment_tulu_v2_example(
        {
            "messages": [
                {"role": "user", "content": "ab"},
                {"role": "assistant", "content": "cd"},
            ]
        }
    )
    builder = SegmentBlockBuilder(
        tokenizer=tok,
        context_length_tokens=256,
        append_eos_to_each_document=True,
        pack_documents_into_blocks=False,
        pad_to_context_length=True,
    )
    block = next(builder.iter_blocks_from_segmented_documents([doc]))
    ids = block["input_ids"]
    labels = block["labels"]
    assert len(ids) == len(labels)
    sup = _supervised_positions(labels)
    for i in sup:
        assert labels[i] == ids[i]
    assert sup, "expected some supervised tokens"
    assert min(sup) > 0, "prompt tokens at start should be masked"


def test_gsm8k_masks_query_only() -> None:
    tok = _make_fake_tokenizer(pad_token_id=0, eos_token_id=1, token_offset=10)
    doc = segment_gsm8k_example({"question": "qq", "answer": "aa"})
    builder = SegmentBlockBuilder(
        tokenizer=tok,
        context_length_tokens=256,
        append_eos_to_each_document=False,
        pack_documents_into_blocks=False,
        pad_to_context_length=False,
    )
    block = next(builder.iter_blocks_from_segmented_documents([doc]))
    flat = "".join(chr(t - 10) for t in block["input_ids"])
    assert "aa" in flat
    q_part = "### Query:\nqq\n\n### Response:\n"
    q_toks = len(tok.encode(q_part, add_special_tokens=False, truncation=False))
    for i in range(q_toks):
        assert block["labels"][i] == LABEL_IGNORE_INDEX


def test_assistant_only_epoch_budget_not_greater_than_full() -> None:
    """Same doc: assistant-only has no more supervised positions than full loss."""
    tok = _make_fake_tokenizer(pad_token_id=0, eos_token_id=1, token_offset=10)
    doc_seg = segment_tulu_v2_example(
        {
            "messages": [
                {"role": "user", "content": "xyz"},
                {"role": "assistant", "content": "uvw"},
            ]
        }
    )
    flat = doc_seg.flat_text()
    seg_builder = SegmentBlockBuilder(
        tokenizer=tok,
        context_length_tokens=128,
        append_eos_to_each_document=True,
        pack_documents_into_blocks=False,
        pad_to_context_length=True,
    )
    from data.document_packing import DocumentBlockBuilder

    doc_builder = DocumentBlockBuilder(
        tokenizer=tok,
        context_length_tokens=128,
        append_eos_to_each_document=True,
        pack_documents_into_blocks=False,
        pad_to_context_length=True,
    )
    seg_block = next(seg_builder.iter_blocks_from_segmented_documents([doc_seg]))
    doc_block = next(doc_builder.iter_blocks_from_documents([flat]))
    n_sup_seg = sum(1 for x in seg_block["labels"] if x != LABEL_IGNORE_INDEX)
    n_sup_doc = sum(1 for x in doc_block["labels"] if x != LABEL_IGNORE_INDEX)
    assert n_sup_seg <= n_sup_doc


def test_wmt_parallel_only_tgt_supervised() -> None:
    tok = _make_fake_tokenizer(pad_token_id=0, eos_token_id=1, token_offset=10)
    doc = segment_parallel_src_tgt("xy", "zw")
    builder = SegmentBlockBuilder(
        tokenizer=tok,
        context_length_tokens=64,
        append_eos_to_each_document=False,
        pack_documents_into_blocks=False,
        pad_to_context_length=False,
    )
    block = next(builder.iter_blocks_from_segmented_documents([doc]))
    src_toks = len(tok.encode("xy\n\n", add_special_tokens=False, truncation=False))
    for i in range(src_toks):
        assert block["labels"][i] == LABEL_IGNORE_INDEX
    for j in range(src_toks, len(block["labels"])):
        assert block["labels"][j] == block["input_ids"][j]


def test_eos_supervised_when_flag_true() -> None:
    tok = _make_fake_tokenizer(pad_token_id=0, eos_token_id=1, token_offset=10)
    doc = SegmentedDocument(
        segments=[TextSegment("ab", supervised=False)],
        supervise_final_eos=True,
    )
    b = SegmentBlockBuilder(
        tokenizer=tok,
        context_length_tokens=32,
        append_eos_to_each_document=True,
        pack_documents_into_blocks=False,
        pad_to_context_length=False,
    )
    block = next(b.iter_blocks_from_segmented_documents([doc]))
    assert block["input_ids"][-1] == 1
    assert block["labels"][-1] == 1
