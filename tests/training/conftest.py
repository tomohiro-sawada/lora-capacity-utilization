"""Pytest config for tests/training: ensure src is on path; fixtures for trainer smoke tests."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
_SRC = str(_PROJECT_ROOT / "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)
# ruff: noqa: E402  — conftest sets sys.path before importing from src

from transformers import (
    GPTNeoXConfig,
    GPTNeoXForCausalLM,
    LlamaConfig,
    LlamaForCausalLM,
)


def _make_tiny_neox_config() -> GPTNeoXConfig:
    """Minimal NeoX config for offline trainer tests."""
    return GPTNeoXConfig(
        vocab_size=256,
        hidden_size=16,
        num_hidden_layers=2,
        num_attention_heads=2,
        intermediate_size=64,
        max_position_embeddings=64,
    )


@pytest.fixture
def tiny_neox_config() -> GPTNeoXConfig:
    """Tiny NeoX config (no HF download)."""
    return _make_tiny_neox_config()


@pytest.fixture
def tiny_neox_model(tiny_neox_config: GPTNeoXConfig) -> GPTNeoXForCausalLM:
    """Tiny GPTNeoXForCausalLM from config (no download). Used by trainer smoke tests."""
    return GPTNeoXForCausalLM(tiny_neox_config)


class _FakeTokenizerForNeox:
    """Fake tokenizer compatible with tiny NeoX (vocab_size=256): ids in [0, 255]."""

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
        return [2 + (ord(c) % 997) for c in text]  # ids in [2, 998]

    def decode(self, ids: list[int]) -> str:
        return "".join(chr((i - 2) % 256) for i in ids if 2 <= i <= 998)

    def save_pretrained(self, path: str) -> None:
        Path(path).mkdir(parents=True, exist_ok=True)


@pytest.fixture
def fake_tokenizer_for_neox():
    """Fake tokenizer for trainer smoke tests (vocab in [0, 999])."""
    return _FakeTokenizerForNeox()


def _make_tiny_llama_config() -> LlamaConfig:
    """Match tests/model/conftest tiny Llama (vocab 128) for materialization tests."""
    return LlamaConfig(
        vocab_size=128,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=4,
        max_position_embeddings=64,
    )


@pytest.fixture
def tiny_llama_model() -> LlamaForCausalLM:
    """Tiny LlamaForCausalLM (no download)."""
    return LlamaForCausalLM(_make_tiny_llama_config())


class _FakeTokenizerForLlama:
    """Fake tokenizer compatible with tiny Llama (vocab_size=128)."""

    def __init__(self) -> None:
        self.pad_token_id = 0
        self.eos_token_id = 1
        self.name_or_path = "test"

    def __len__(self) -> int:
        return 128

    def encode(
        self,
        text: str,
        add_special_tokens: bool = True,
        truncation: bool = True,
    ) -> list[int]:
        del add_special_tokens, truncation
        return [2 + (ord(c) % 125) for c in text]

    def decode(self, ids: list[int]) -> str:
        return "".join(chr((i - 2) % 256) for i in ids if 2 <= i <= 126)

    def save_pretrained(self, path: str) -> None:
        Path(path).mkdir(parents=True, exist_ok=True)


@pytest.fixture
def fake_tokenizer_for_llama():
    """Fake tokenizer with ids in [0, 127] for tiny Llama."""
    return _FakeTokenizerForLlama()
