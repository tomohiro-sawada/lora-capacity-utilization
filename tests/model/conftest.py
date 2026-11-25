"""Pytest fixtures for model tests: tiny NeoX model (no download)."""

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
    Olmo2Config,
    Olmo2ForCausalLM,
    Qwen2Config,
    Qwen2ForCausalLM,
)


def _make_tiny_neox_config() -> GPTNeoXConfig:
    """Minimal NeoX config for offline tests."""
    return GPTNeoXConfig(
        vocab_size=1000,
        hidden_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        intermediate_size=128,
        max_position_embeddings=64,
    )


@pytest.fixture
def tiny_neox_config() -> GPTNeoXConfig:
    """Tiny NeoX config (no HF download)."""
    return _make_tiny_neox_config()


@pytest.fixture
def tiny_neox_model(tiny_neox_config: GPTNeoXConfig) -> GPTNeoXForCausalLM:
    """Tiny GPTNeoXForCausalLM from config (no download)."""
    return GPTNeoXForCausalLM(tiny_neox_config)


def _make_tiny_llama_config() -> LlamaConfig:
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
def tiny_llama_config() -> LlamaConfig:
    """Tiny Llama config (no HF download)."""
    return _make_tiny_llama_config()


@pytest.fixture
def tiny_llama_model(tiny_llama_config: LlamaConfig) -> LlamaForCausalLM:
    """Tiny LlamaForCausalLM from config (no download)."""
    return LlamaForCausalLM(tiny_llama_config)


def _make_tiny_qwen2_config() -> Qwen2Config:
    return Qwen2Config(
        vocab_size=128,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=4,
        max_position_embeddings=64,
    )


@pytest.fixture
def tiny_qwen2_model() -> Qwen2ForCausalLM:
    """Tiny Qwen2ForCausalLM from config (no download)."""
    return Qwen2ForCausalLM(_make_tiny_qwen2_config())


def _make_tiny_olmo2_config() -> Olmo2Config:
    return Olmo2Config(
        vocab_size=128,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=4,
        max_position_embeddings=64,
    )


@pytest.fixture
def tiny_olmo2_model() -> Olmo2ForCausalLM:
    """Tiny Olmo2ForCausalLM from config (no download)."""
    return Olmo2ForCausalLM(_make_tiny_olmo2_config())
