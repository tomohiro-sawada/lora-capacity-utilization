"""Pytest config for tests/data: ensure src is on path so 'data' is src/data."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
_SRC = str(_PROJECT_ROOT / "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)


def _make_fake_tokenizer(
    pad_token_id: int = 0,
    eos_token_id: int = 1,
    token_offset: int = 10,
):
    """Minimal tokenizer for tests: one token per character (ord + offset)."""

    class FakeTokenizer:
        def __init__(self) -> None:
            self.pad_token_id = pad_token_id
            self.eos_token_id = eos_token_id

        def encode(
            self,
            text: str,
            add_special_tokens: bool = True,
            truncation: bool = True,
        ) -> list[int]:
            del add_special_tokens, truncation
            return [ord(c) + token_offset for c in text]

        def decode(self, ids: list[int]) -> str:
            return "".join(chr(i - token_offset) for i in ids if i >= token_offset)

    return FakeTokenizer()


@pytest.fixture
def fake_tokenizer():
    """Fake tokenizer: one token per char, pad=0, eos=1. No HF dependency."""
    return _make_fake_tokenizer()
