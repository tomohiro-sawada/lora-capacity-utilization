"""LoRA → materialize → FF smoke test."""

from __future__ import annotations

import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import GPTNeoXForCausalLM, LlamaForCausalLM, PreTrainedTokenizerFast

from data.causal_lm_block_dataset import CausalLmBlockDataset
from data.document_packing import DocumentBlockBuilder
from data.document_source import DatasetDocumentSource
from model.model_factory import create_tokenizer
from model.trainable_parameter_policy import get_trainable_parameter_policy
from model.lora_factory import apply_lora_to_w_down
from training.checkpoint_materializer import (
    materialize_run_step_checkpoint_to_snapshot,
    resolve_step_checkpoint_dir,
)
from training.run_artifact_writer import RunArtifactWriter
from training.run_config import RunConfig
from training.run_paths import RunPaths
from training.trainer import CausalLmTrainer, _collate_blocks


class _InMemoryDocumentSource(DatasetDocumentSource):
    def __init__(self, documents: list[str]) -> None:
        self._documents = documents

    @property
    def dataset_id(self) -> str:
        return "test"

    @property
    def template_version(self) -> str:
        return "v1"

    def iter_serialized_documents(self, split_name: str):
        del split_name
        yield from self._documents

    def get_document_stratum(self, example: dict) -> None:
        del example
        return None


def _tiny_wordlevel_tokenizer_for_documents() -> PreTrainedTokenizerFast:
    """Real HF fast tokenizer (saves tokenizer.json) matching _InMemoryDocumentSource words."""
    words = ["ab", "cd", "ef", "xy", "zz", "ww"]
    vocab: dict[str, int] = {"<unk>": 0, "<|endoftext|>": 1}
    for i, w in enumerate(words, start=2):
        vocab[w] = i
    tokenizer_obj = Tokenizer(WordLevel(vocab, unk_token="<unk>"))
    tokenizer_obj.pre_tokenizer = Whitespace()
    return PreTrainedTokenizerFast(
        tokenizer_object=tokenizer_obj,
        unk_token="<unk>",
        eos_token="<|endoftext|>",
        pad_token="<unk>",
    )


def test_lora_checkpoint_materialize_allows_ff_stage(
    tiny_neox_model,
    fake_tokenizer_for_neox,
    tmp_path: Path,
) -> None:
    """Stage 1: LoRA checkpoint. Materialize. Stage 2: FF trains with fresh AdamW."""
    device = torch.device("cpu")

    # Save a base snapshot to disk so PEFT merge can reload it.
    base_dir = tmp_path / "base_snapshot"
    tiny_neox_model.save_pretrained(base_dir)

    # --- Stage 1: train LoRA briefly and checkpoint ---
    base = GPTNeoXForCausalLM(tiny_neox_model.config)
    base.load_state_dict(tiny_neox_model.state_dict())
    base = base.to(device)

    lora_model = apply_lora_to_w_down(
        base,
        lora_rank=4,
        lora_alpha=8.0,
        lora_dropout=0.0,
    ).to(device)

    config1 = RunConfig(
        base_model_id=str(base_dir),
        fine_tuning_dataset_id="local_jsonl:test",
        dataset_split_name_train="train",
        dataset_split_name_validation="validation",
        context_length_tokens=4,
        trainable_parameter_policy="mlp_w_down_only",
        adaptation_method="lora",
        lora_rank=4,
        lora_alpha=8.0,
        lora_dropout=0.0,
        micro_batch_size_sequences=2,
        gradient_accumulation_steps=1,
        learning_rate=1e-2,
        max_tokens_to_train=64,
        checkpoint_every_optimizer_steps=1,
        eval_every_optimizer_steps=None,
        max_validation_batches=None,
        random_seed=0,
    )
    config1.validate()

    source = _InMemoryDocumentSource(["ab", "cd", "ef", "xy", "zz", "ww"])
    builder = DocumentBlockBuilder(
        tokenizer=fake_tokenizer_for_neox,
        context_length_tokens=4,
        append_eos_to_each_document=True,
        pack_documents_into_blocks=False,
    )
    dataset = CausalLmBlockDataset(source, builder, split_name="train")
    loader = DataLoader(dataset, batch_size=2, collate_fn=_collate_blocks)

    output_root = tmp_path / "artifacts_training"
    run_paths = RunPaths(
        output_root=output_root, run_uid="run_stage1", pretty_name="stage1"
    )
    run_paths.mkdirs()
    writer1 = RunArtifactWriter(run_paths)
    optimizer1 = torch.optim.SGD(
        [p for p in lora_model.parameters() if p.requires_grad], lr=0.01
    )
    trainer1 = CausalLmTrainer(
        model=lora_model,
        train_dataloader=loader,
        optimizer=optimizer1,
        config=config1,
        artifact_writer=writer1,
        tokenizer=fake_tokenizer_for_neox,
    )
    trainer1.train()

    step1, ckpt_dir = resolve_step_checkpoint_dir(run_paths.run_dir, step=None)
    assert (ckpt_dir / "adapter_config.json").exists()

    # --- Materialize ---
    materialized_dir = tmp_path / "materialized_snapshot"
    materialize_run_step_checkpoint_to_snapshot(
        run_dir=run_paths.run_dir,
        checkpoint_dir=ckpt_dir,
        step=step1,
        out_dir=materialized_dir,
        device=device,
        torch_dtype=None,
        device_map=None,
    )
    assert (materialized_dir / "config.json").exists()
    assert not (materialized_dir / "adapter_config.json").exists()

    # --- Stage 2: FF from materialized snapshot with fresh AdamW state ---
    ff_model = GPTNeoXForCausalLM.from_pretrained(materialized_dir).to(device)
    policy = get_trainable_parameter_policy("mlp_w_down_only")
    policy.apply_to_model(ff_model)

    config2 = RunConfig(
        base_model_id=str(materialized_dir),
        fine_tuning_dataset_id="local_jsonl:test",
        dataset_split_name_train="train",
        dataset_split_name_validation="validation",
        context_length_tokens=4,
        trainable_parameter_policy="mlp_w_down_only",
        adaptation_method="ff",
        lora_rank=None,
        lora_alpha=None,
        lora_dropout=None,
        micro_batch_size_sequences=2,
        gradient_accumulation_steps=1,
        learning_rate=1e-3,
        warmup_steps=2,
        max_tokens_to_train=32,
        checkpoint_every_optimizer_steps=10,
        eval_every_optimizer_steps=None,
        max_validation_batches=None,
        random_seed=0,
    )
    config2.validate()

    run_paths2 = RunPaths(
        output_root=output_root, run_uid="run_stage2", pretty_name="stage2"
    )
    run_paths2.mkdirs()
    writer2 = RunArtifactWriter(run_paths2)
    optimizer2 = torch.optim.AdamW(
        [p for p in ff_model.parameters() if p.requires_grad], lr=1e-3
    )
    trainer2 = CausalLmTrainer(
        model=ff_model,
        train_dataloader=loader,
        optimizer=optimizer2,
        config=config2,
        artifact_writer=writer2,
        tokenizer=fake_tokenizer_for_neox,
    )
    trainer2.train()

    # Verify training produced finite metrics (EMA not NaN).
    metrics_path = run_paths2.metrics_dir / "train.jsonl"
    assert metrics_path.exists()
    last_line = metrics_path.read_text().strip().splitlines()[-1]
    assert last_line
    rec = json.loads(last_line)
    assert rec["train_loss_ema"] == rec["train_loss_ema"]  # not NaN
    assert rec["tokens_seen"] >= 1


def test_materialized_snapshot_has_tokenizer_at_root_and_create_tokenizer_loads(
    tiny_neox_model,
    tmp_path: Path,
) -> None:
    """Regression: III.2 Stage-2 uses base_model_id=snapshot root; tokenizer must load from root."""
    device = torch.device("cpu")
    real_tok = _tiny_wordlevel_tokenizer_for_documents()

    base_dir = tmp_path / "base_snapshot"
    tiny_neox_model.save_pretrained(base_dir)

    base = GPTNeoXForCausalLM(tiny_neox_model.config)
    base.load_state_dict(tiny_neox_model.state_dict())
    base = base.to(device)

    lora_model = apply_lora_to_w_down(
        base,
        lora_rank=4,
        lora_alpha=8.0,
        lora_dropout=0.0,
    ).to(device)

    config1 = RunConfig(
        base_model_id=str(base_dir),
        fine_tuning_dataset_id="local_jsonl:test",
        dataset_split_name_train="train",
        dataset_split_name_validation="validation",
        context_length_tokens=4,
        trainable_parameter_policy="mlp_w_down_only",
        adaptation_method="lora",
        lora_rank=4,
        lora_alpha=8.0,
        lora_dropout=0.0,
        micro_batch_size_sequences=2,
        gradient_accumulation_steps=1,
        learning_rate=1e-2,
        max_tokens_to_train=64,
        checkpoint_every_optimizer_steps=1,
        eval_every_optimizer_steps=None,
        max_validation_batches=None,
        random_seed=0,
    )
    config1.validate()

    source = _InMemoryDocumentSource(["ab", "cd", "ef", "xy", "zz", "ww"])
    builder = DocumentBlockBuilder(
        tokenizer=real_tok,
        context_length_tokens=4,
        append_eos_to_each_document=True,
        pack_documents_into_blocks=False,
    )
    dataset = CausalLmBlockDataset(source, builder, split_name="train")
    loader = DataLoader(dataset, batch_size=2, collate_fn=_collate_blocks)

    output_root = tmp_path / "artifacts_training"
    run_paths = RunPaths(
        output_root=output_root, run_uid="run_stage1_tok", pretty_name="stage1_tok"
    )
    run_paths.mkdirs()
    writer1 = RunArtifactWriter(run_paths)
    optimizer1 = torch.optim.SGD(
        [p for p in lora_model.parameters() if p.requires_grad], lr=0.01
    )
    trainer1 = CausalLmTrainer(
        model=lora_model,
        train_dataloader=loader,
        optimizer=optimizer1,
        config=config1,
        artifact_writer=writer1,
        tokenizer=real_tok,
    )
    trainer1.train()

    step1, ckpt_dir = resolve_step_checkpoint_dir(run_paths.run_dir, step=None)
    assert (ckpt_dir / "adapter_config.json").exists()
    assert (run_paths.run_dir / "tokenizer" / "tokenizer.json").exists()

    materialized_dir = tmp_path / "materialized_snapshot_tok"
    materialize_run_step_checkpoint_to_snapshot(
        run_dir=run_paths.run_dir,
        checkpoint_dir=ckpt_dir,
        step=step1,
        out_dir=materialized_dir,
        device=device,
        torch_dtype=None,
        device_map=None,
    )

    assert (materialized_dir / "config.json").exists()
    assert (materialized_dir / "tokenizer.json").exists()
    assert (materialized_dir / "tokenizer" / "tokenizer.json").exists()

    loaded = create_tokenizer(str(materialized_dir))
    assert len(loaded.encode("ab", add_special_tokens=False)) >= 1


def test_llama_lora_checkpoint_materialize_allows_ff_stage(
    tiny_llama_model,
    fake_tokenizer_for_llama,
    tmp_path: Path,
) -> None:
    """Llama: LoRA checkpoint → materialize → Stage-2 FF with AdamW (same pipeline as NeoX)."""
    device = torch.device("cpu")

    base_dir = tmp_path / "base_llama"
    tiny_llama_model.save_pretrained(base_dir)

    base = LlamaForCausalLM(tiny_llama_model.config)
    base.load_state_dict(tiny_llama_model.state_dict())
    base = base.to(device)

    lora_model = apply_lora_to_w_down(
        base,
        lora_rank=4,
        lora_alpha=8.0,
        lora_dropout=0.0,
    ).to(device)

    config1 = RunConfig(
        base_model_id=str(base_dir),
        fine_tuning_dataset_id="local_jsonl:test",
        dataset_split_name_train="train",
        dataset_split_name_validation="validation",
        context_length_tokens=4,
        trainable_parameter_policy="mlp_w_down_only",
        adaptation_method="lora",
        lora_rank=4,
        lora_alpha=8.0,
        lora_dropout=0.0,
        micro_batch_size_sequences=2,
        gradient_accumulation_steps=1,
        learning_rate=1e-2,
        max_tokens_to_train=64,
        checkpoint_every_optimizer_steps=1,
        eval_every_optimizer_steps=None,
        max_validation_batches=None,
        random_seed=0,
    )
    config1.validate()

    source = _InMemoryDocumentSource(["ab", "cd", "ef", "xy", "zz", "ww"])
    builder = DocumentBlockBuilder(
        tokenizer=fake_tokenizer_for_llama,
        context_length_tokens=4,
        append_eos_to_each_document=True,
        pack_documents_into_blocks=False,
    )
    dataset = CausalLmBlockDataset(source, builder, split_name="train")
    loader = DataLoader(dataset, batch_size=2, collate_fn=_collate_blocks)

    output_root = tmp_path / "artifacts_training_llama"
    run_paths = RunPaths(
        output_root=output_root, run_uid="run_stage1_llama", pretty_name="stage1_llama"
    )
    run_paths.mkdirs()
    writer1 = RunArtifactWriter(run_paths)
    optimizer1 = torch.optim.SGD(
        [p for p in lora_model.parameters() if p.requires_grad], lr=0.01
    )
    trainer1 = CausalLmTrainer(
        model=lora_model,
        train_dataloader=loader,
        optimizer=optimizer1,
        config=config1,
        artifact_writer=writer1,
        tokenizer=fake_tokenizer_for_llama,
    )
    trainer1.train()

    step1, ckpt_dir = resolve_step_checkpoint_dir(run_paths.run_dir, step=None)
    assert (ckpt_dir / "adapter_config.json").exists()

    materialized_dir = tmp_path / "materialized_llama"
    materialize_run_step_checkpoint_to_snapshot(
        run_dir=run_paths.run_dir,
        checkpoint_dir=ckpt_dir,
        step=step1,
        out_dir=materialized_dir,
        device=device,
        torch_dtype=None,
        device_map=None,
    )
    assert (materialized_dir / "config.json").exists()
    snap_cfg = json.loads(
        (materialized_dir / "config.json").read_text(encoding="utf-8")
    )
    assert snap_cfg.get("model_type") == "llama"

    ff_model = LlamaForCausalLM.from_pretrained(materialized_dir).to(device)
    policy = get_trainable_parameter_policy("mlp_w_down_only")
    policy.apply_to_model(ff_model)

    config2 = RunConfig(
        base_model_id=str(materialized_dir),
        fine_tuning_dataset_id="local_jsonl:test",
        dataset_split_name_train="train",
        dataset_split_name_validation="validation",
        context_length_tokens=4,
        trainable_parameter_policy="mlp_w_down_only",
        adaptation_method="ff",
        lora_rank=None,
        lora_alpha=None,
        lora_dropout=None,
        micro_batch_size_sequences=2,
        gradient_accumulation_steps=1,
        learning_rate=1e-3,
        warmup_steps=2,
        max_tokens_to_train=32,
        checkpoint_every_optimizer_steps=10,
        eval_every_optimizer_steps=None,
        max_validation_batches=None,
        random_seed=0,
    )
    config2.validate()

    run_paths2 = RunPaths(
        output_root=output_root, run_uid="run_stage2_llama", pretty_name="stage2_llama"
    )
    run_paths2.mkdirs()
    writer2 = RunArtifactWriter(run_paths2)
    optimizer2 = torch.optim.AdamW(
        [p for p in ff_model.parameters() if p.requires_grad], lr=1e-3
    )
    trainer2 = CausalLmTrainer(
        model=ff_model,
        train_dataloader=loader,
        optimizer=optimizer2,
        config=config2,
        artifact_writer=writer2,
        tokenizer=fake_tokenizer_for_llama,
    )
    trainer2.train()

    metrics_path = run_paths2.metrics_dir / "train.jsonl"
    assert metrics_path.exists()
    last_line = metrics_path.read_text().strip().splitlines()[-1]
    assert last_line
    rec = json.loads(last_line)
    assert rec["train_loss_ema"] == rec["train_loss_ema"]
    assert rec["tokens_seen"] >= 1


def test_materializing_pinned_lora_uses_the_pinned_base_and_tokenizer(
    tmp_path, monkeypatch
):
    from unittest.mock import Mock

    from peft import PeftModel

    from training import checkpoint_materializer

    revision = "a" * 40
    config = RunConfig(
        base_model_id="org/model",
        base_model_revision=revision,
        fine_tuning_dataset_id="openai/gsm8k",
        dataset_split_name_train="train",
        dataset_split_name_validation="validation",
        context_length_tokens=8,
        trainable_parameter_policy="mlp_w_down_only",
        adaptation_method="lora",
        lora_rank=2,
        lora_alpha=4.0,
        lora_dropout=0.0,
    )
    run_dir = tmp_path / "run"
    saved_config = run_dir / "config" / "resolved.json"
    saved_config.parent.mkdir(parents=True)
    saved_config.write_text(json.dumps(config.to_dict()), encoding="utf-8")
    checkpoint = run_dir / "checkpoints" / "step" / "000001"
    checkpoint.mkdir(parents=True)
    (checkpoint / "adapter_config.json").write_text("{}", encoding="utf-8")
    (checkpoint / "adapter_model.safetensors").write_bytes(b"mocked adapter")

    merged = Mock()
    load_base = Mock()
    load_adapter = Mock()
    load_adapter.return_value.merge_and_unload.return_value = merged
    load_tokenizer = Mock()
    monkeypatch.setattr(checkpoint_materializer, "create_causal_lm", load_base)
    monkeypatch.setattr(PeftModel, "from_pretrained", load_adapter)
    monkeypatch.setattr(checkpoint_materializer, "create_tokenizer", load_tokenizer)

    out = tmp_path / "merged"
    assert (
        materialize_run_step_checkpoint_to_snapshot(
            run_dir=run_dir,
            checkpoint_dir=checkpoint,
            step=1,
            out_dir=out,
            device=torch.device("cpu"),
        )
        == out
    )
    load_base.assert_called_once_with(
        "org/model", torch_dtype=None, device_map=None, revision=revision
    )
    load_tokenizer.assert_called_once_with("org/model", revision=revision)
    load_tokenizer.return_value.save_pretrained.assert_called_once_with(out)
    merged.save_pretrained.assert_called_once_with(out, safe_serialization=True)
    metadata = json.loads((out / "materialize_meta.json").read_text(encoding="utf-8"))
    assert metadata["base_model_revision"] == revision
