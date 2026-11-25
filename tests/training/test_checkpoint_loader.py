"""Tests for :mod:`training.checkpoint_loader` checkpoint layout handling."""

from __future__ import annotations

from pathlib import Path

import pytest
import safetensors.torch
import torch
from transformers import GPTNeoXForCausalLM, Qwen2Config, Qwen2ForCausalLM

from training.checkpoint_loader import apply_training_checkpoint_weights


def test_apply_training_checkpoint_weights_single_model_safetensors(
    tiny_neox_model: GPTNeoXForCausalLM,
    tmp_path: Path,
) -> None:
    """FF-style step dirs use one ``model.safetensors`` (no shard index); loader must accept it."""
    ckpt_dir = tmp_path / "step000"
    ckpt_dir.mkdir(parents=True)
    tiny_neox_model.save_pretrained(ckpt_dir, safe_serialization=True)

    reloaded = GPTNeoXForCausalLM(tiny_neox_model.config)
    emb_in = tiny_neox_model.get_input_embeddings()
    emb_re = reloaded.get_input_embeddings()
    reference = emb_in.weight.detach().clone()
    assert not torch.allclose(emb_re.weight, reference)

    apply_training_checkpoint_weights(
        reloaded,
        ckpt_dir,
        device=torch.device("cpu"),
    )
    assert torch.allclose(emb_re.weight, reference)


def test_apply_training_checkpoint_weights_allows_omitted_tied_lm_head(
    tmp_path: Path,
) -> None:
    """Qwen-style checkpoints omit ``lm_head.weight`` when embeddings are tied; loader must tie."""
    ckpt_dir = tmp_path / "qwen_mini"
    ckpt_dir.mkdir(parents=True)

    cfg = Qwen2Config(
        vocab_size=128,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=4,
        max_position_embeddings=128,
        tie_word_embeddings=True,
    )
    donor = Qwen2ForCausalLM(cfg)
    sd = donor.state_dict()
    del sd["lm_head.weight"]

    safetensors.torch.save_file(
        {k: v.contiguous().cpu() for k, v in sd.items()},
        ckpt_dir / "model.safetensors",
    )

    loaded = Qwen2ForCausalLM(cfg)
    apply_training_checkpoint_weights(loaded, ckpt_dir, device=torch.device("cpu"))

    tied = (
        loaded.lm_head.weight.data_ptr() == loaded.model.embed_tokens.weight.data_ptr()
    )
    assert tied


def test_apply_training_checkpoint_weights_rejects_unexpected_keys(
    tmp_path: Path,
    tiny_neox_model: GPTNeoXForCausalLM,
) -> None:
    """Single-file dense load stays strict-ish: bogus keys fail fast."""
    ckpt_dir = tmp_path / "bad_extra"
    ckpt_dir.mkdir(parents=True)

    sd = {k: v.cpu() for k, v in tiny_neox_model.state_dict().items()}
    sd["_totally_fake_param_for_test_.weight"] = torch.randn(
        (1, 1), dtype=torch.float32
    )

    safetensors.torch.save_file(
        {k: v.contiguous().cpu() for k, v in sd.items()},
        ckpt_dir / "model.safetensors",
    )

    reloaded = GPTNeoXForCausalLM(tiny_neox_model.config)
    with pytest.raises(RuntimeError, match="Unexpected keys"):
        apply_training_checkpoint_weights(
            reloaded,
            ckpt_dir,
            device=torch.device("cpu"),
        )
