"""Unit tests for serialization functions (exact string formatting)."""

from __future__ import annotations


from data.serialization import (
    serialize_gsm8k_example,
    serialize_tulu_v2_example,
    serialize_wikitext_example,
)


# --- Tests for serialize_wikitext_example ---


def test_serialize_wikitext_example_returns_text_as_is():
    """WikiText uses text field as-is, no headers."""
    example = {"text": "Hello world.\nSecond paragraph."}
    result = serialize_wikitext_example(example)
    assert result == "Hello world.\nSecond paragraph."


def test_serialize_wikitext_example_handles_empty_text():
    """Empty text field yields empty string."""
    example = {"text": ""}
    result = serialize_wikitext_example(example)
    assert result == ""


# --- GSM8K (Query/Response) ---


def test_serialize_gsm8k_example_uses_query_response_template():
    example = {"question": "What is 2+2?", "answer": "4\n#### 4"}
    assert serialize_gsm8k_example(example) == (
        "### Query:\nWhat is 2+2?\n\n### Response:\n4\n#### 4\n"
    )


# --- Chat flattening (messages format) ---


def test_serialize_tulu_v2_example_openai_messages():
    example = {
        "messages": [
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "Hi there."},
        ]
    }
    assert serialize_tulu_v2_example(example) == (
        "### User:\nHello\n\n### Assistant:\nHi there.\n"
    )


def test_serialize_tulu_v2_example_system_role():
    example = {
        "messages": [
            {"role": "system", "content": "You are helpful."},
            {"role": "user", "content": "Hi"},
        ]
    }
    assert serialize_tulu_v2_example(example) == (
        "### System:\nYou are helpful.\n\n### User:\nHi\n"
    )
