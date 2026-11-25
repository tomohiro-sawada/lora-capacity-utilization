"""Offline fixtures for integration tests (avoid Hugging Face hub downloads)."""

from __future__ import annotations

from pathlib import Path

import pytest


class _FakeTokenizerForNeox:
    """Offline fake tokenizer (same contract as ``tests/training/conftest._FakeTokenizerForNeox``)."""

    def __init__(self) -> None:
        self.pad_token_id = 0
        self.eos_token_id = 1
        self.name_or_path = "test"

    def __len__(self) -> int:
        return 256

    def encode(
        self,
        text: str,
        add_special_tokens: bool = True,
        truncation: bool = True,
    ) -> list[int]:
        del add_special_tokens, truncation
        return [2 + (ord(c) % 997) for c in text]

    def decode(self, ids: list[int]) -> str:
        return "".join(chr((i - 2) % 256) for i in ids if 2 <= i <= 998)

    def save_pretrained(self, path: str) -> None:
        Path(path).mkdir(parents=True, exist_ok=True)


@pytest.fixture
def fake_tokenizer_for_neox():
    """Fake tokenizer for pipeline preflight tests (no HF download)."""
    return _FakeTokenizerForNeox()
