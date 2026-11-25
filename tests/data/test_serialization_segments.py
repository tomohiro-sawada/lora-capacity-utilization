"""Segmented serializers must match flat ``serialize_*`` strings."""

from __future__ import annotations

from data.serialization import (
    segment_gsm8k_example,
    segment_parallel_src_tgt,
    segment_query_response,
    segment_tulu_v2_example,
    serialize_gsm8k_example,
    serialize_query_response,
    serialize_tulu_v2_example,
    serialize_wikitext_example,
)


def test_segment_tulu_matches_serialize() -> None:
    ex = {
        "messages": [
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "World"},
        ]
    }
    assert segment_tulu_v2_example(ex).flat_text() == serialize_tulu_v2_example(ex)


def test_segment_tulu_last_user_supervise_eos_false() -> None:
    ex = {"messages": [{"role": "user", "content": "only user"}]}
    doc = segment_tulu_v2_example(ex)
    assert doc.supervise_final_eos is False


def test_segment_tulu_last_assistant_supervise_eos_true() -> None:
    ex = {
        "messages": [
            {"role": "user", "content": "q"},
            {"role": "assistant", "content": "a"},
        ]
    }
    assert segment_tulu_v2_example(ex).supervise_final_eos is True


def test_serialize_query_response_matches_segment_flat_text() -> None:
    q, r = "What is 2+2?", "Four."
    assert serialize_query_response(q, r) == segment_query_response(q, r).flat_text()


def test_segment_gsm8k_matches_serialize() -> None:
    ex = {"question": "2+2?", "answer": "4"}
    assert segment_gsm8k_example(ex).flat_text() == serialize_gsm8k_example(ex)


def test_segment_parallel_matches_wmt_join() -> None:
    src, tgt = "ahoj", "hello"
    flat = serialize_wikitext_example({"text": f"{src}\n\n{tgt}"})
    assert segment_parallel_src_tgt(src, tgt).flat_text() == flat
