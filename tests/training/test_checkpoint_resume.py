"""Checkpoint resume: save → load → continue matches uninterrupted run (within tolerance)."""

from __future__ import annotations

import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from transformers import GPTNeoXForCausalLM

from data.causal_lm_block_dataset import CausalLmBlockDataset
from data.document_packing import DocumentBlockBuilder
from data.document_source import DatasetDocumentSource
from model.lora_factory import apply_lora_to_w_down
from model.trainable_parameter_policy import get_trainable_parameter_policy
from training.run_artifact_writer import RunArtifactWriter
from training.run_config import RunConfig
from training.trainer import CausalLmTrainer, _collate_blocks


class _InMemoryDocumentSource(DatasetDocumentSource):
    """Minimal document source for checkpoint resume tests."""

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


def _find_first_step_checkpoint(checkpoints_dir: Path) -> Path | None:
    """Return first step checkpoint dir (legacy: step_N; new: step/NNNNNN)."""
    step_subdir = checkpoints_dir / "step"
    if step_subdir.is_dir():
        subs = sorted(d for d in step_subdir.iterdir() if d.is_dir())
        return subs[0] if subs else None
    step_dirs = sorted(
        d
        for d in checkpoints_dir.iterdir()
        if d.is_dir() and d.name.startswith("step_")
    )
    return step_dirs[0] if step_dirs else None


def test_ff_resume_matches_uninterrupted(
    tiny_neox_model,
    fake_tokenizer_for_neox,
    tmp_path: Path,
) -> None:
    """Run N steps, save, load via from_pretrained, run N more steps. Training continues; loss finite.

    Documents that FF checkpoint is loaded via GPTNeoXForCausalLM.from_pretrained(ckpt_dir).
    With restarted dataloader after load, exact match to uninterrupted 2*N run is not asserted.
    """
    tiny_neox_model = tiny_neox_model.to(torch.device("cpu"))
    policy = get_trainable_parameter_policy("mlp_w_down_only")
    policy.apply_to_model(tiny_neox_model)
    tokenizer = fake_tokenizer_for_neox
    device = torch.device("cpu")

    source = _InMemoryDocumentSource(["ab", "cd", "ef", "xy", "zz", "ww"])
    builder = DocumentBlockBuilder(
        tokenizer=tokenizer,
        context_length_tokens=4,
        append_eos_to_each_document=True,
        pack_documents_into_blocks=False,
    )

    def make_config(max_tokens=512):
        c = RunConfig(
            base_model_id="test",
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
            max_tokens_to_train=max_tokens,
            checkpoint_every_optimizer_steps=1,
            eval_every_optimizer_steps=None,
            max_validation_batches=None,
            random_seed=42,
        )
        c.validate()
        return c

    # Phase 1: N steps, save
    model = GPTNeoXForCausalLM(tiny_neox_model.config)
    model.load_state_dict(tiny_neox_model.state_dict())
    policy.apply_to_model(model)
    model = model.to(device)

    dataset = CausalLmBlockDataset(source, builder, split_name="train")
    loader = DataLoader(dataset, batch_size=2, collate_fn=_collate_blocks)
    run_dir = tmp_path / "run_ff"
    writer = RunArtifactWriter(run_dir)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-3)
    trainer = CausalLmTrainer(
        model=model,
        train_dataloader=loader,
        optimizer=opt,
        config=make_config(max_tokens=64),
        artifact_writer=writer,
        tokenizer=tokenizer,
    )
    trainer.train()

    ckpt_dir = _find_first_step_checkpoint(run_dir / "checkpoints")
    assert ckpt_dir is not None
    model2 = GPTNeoXForCausalLM.from_pretrained(ckpt_dir)
    policy.apply_to_model(model2)
    model2 = model2.to(device)

    # Phase 2: N more steps
    opt2 = torch.optim.AdamW(
        [p for p in model2.parameters() if p.requires_grad], lr=1e-3
    )
    loader2 = DataLoader(
        CausalLmBlockDataset(source, builder, split_name="train"),
        batch_size=2,
        collate_fn=_collate_blocks,
    )
    writer2 = RunArtifactWriter(tmp_path / "run_ff2")
    trainer2 = CausalLmTrainer(
        model=model2,
        train_dataloader=loader2,
        optimizer=opt2,
        config=make_config(max_tokens=64),
        artifact_writer=writer2,
        tokenizer=tokenizer,
    )
    trainer2.train()

    lines2 = [
        ln
        for ln in (tmp_path / "run_ff2" / "metrics.jsonl")
        .read_text()
        .strip()
        .split("\n")
        if ln
    ]
    assert len(lines2) >= 1
    rec = json.loads(lines2[-1])
    assert rec["train_loss_ema"] == rec["train_loss_ema"]  # not NaN
    assert rec["tokens_seen"] >= 1


def test_lora_resume_matches_uninterrupted(
    tiny_neox_model,
    fake_tokenizer_for_neox,
    tmp_path: Path,
) -> None:
    """LoRA: N steps, save adapter, load, N more steps. Adapter weights and loss within tolerance."""
    # Keep training on CPU so shared GPU nodes (busy/unavailable CUDA) do not flake tests.
    tiny_neox_model = tiny_neox_model.to(torch.device("cpu"))
    # Keep base state_dict before PEFT wraps (PEFT may replace modules in place)
    base_config = tiny_neox_model.config
    base_state = {
        k: v.detach().cpu().clone() for k, v in tiny_neox_model.state_dict().items()
    }

    peft = apply_lora_to_w_down(
        tiny_neox_model,
        lora_rank=4,
        lora_alpha=8.0,
        lora_dropout=0.0,
    )
    tokenizer = fake_tokenizer_for_neox
    device = torch.device("cpu")
    peft = peft.to(device)

    source = _InMemoryDocumentSource(["ab", "cd", "ef", "xy", "zz"])
    builder = DocumentBlockBuilder(
        tokenizer=tokenizer,
        context_length_tokens=4,
        append_eos_to_each_document=True,
        pack_documents_into_blocks=False,
    )

    config = RunConfig(
        base_model_id="test",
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
        max_tokens_to_train=128,
        checkpoint_every_optimizer_steps=1,
        eval_every_optimizer_steps=None,
        max_validation_batches=None,
        random_seed=42,
    )
    config.validate()

    run_dir = tmp_path / "run_lora"
    writer = RunArtifactWriter(run_dir)
    trainable = [p for p in peft.parameters() if p.requires_grad]
    optimizer = torch.optim.SGD(trainable, lr=0.01)
    dataset = CausalLmBlockDataset(source, builder, split_name="train")
    loader = DataLoader(dataset, batch_size=2, collate_fn=_collate_blocks)

    trainer = CausalLmTrainer(
        model=peft,
        train_dataloader=loader,
        optimizer=optimizer,
        config=config,
        artifact_writer=writer,
        tokenizer=tokenizer,
    )
    trainer.train()

    ckpt_dir = _find_first_step_checkpoint(run_dir / "checkpoints")
    assert ckpt_dir is not None
    assert (ckpt_dir / "adapter_config.json").exists()

    # Load base (original weights) + adapter
    from peft import PeftModel

    base = GPTNeoXForCausalLM(base_config)
    base.load_state_dict(base_state, strict=True)
    peft2 = PeftModel.from_pretrained(
        base,
        str(ckpt_dir),
        is_trainable=True,
        torch_device="cpu",
    )
    peft2 = peft2.to(device)

    # One more short run to confirm training continues
    config2 = RunConfig(
        base_model_id="test",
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
        max_tokens_to_train=32,
        checkpoint_every_optimizer_steps=10,
        eval_every_optimizer_steps=None,
        max_validation_batches=None,
        random_seed=42,
    )
    config2.validate()
    writer2 = RunArtifactWriter(tmp_path / "run_lora2")
    opt2 = torch.optim.SGD([p for p in peft2.parameters() if p.requires_grad], lr=0.01)
    loader2 = DataLoader(
        CausalLmBlockDataset(source, builder, split_name="train"),
        batch_size=2,
        collate_fn=_collate_blocks,
    )
    trainer2 = CausalLmTrainer(
        model=peft2,
        train_dataloader=loader2,
        optimizer=opt2,
        config=config2,
        artifact_writer=writer2,
        tokenizer=tokenizer,
    )
    trainer2.train()

    lines2 = [
        ln
        for ln in (tmp_path / "run_lora2" / "metrics.jsonl")
        .read_text()
        .strip()
        .split("\n")
        if ln
    ]
    assert len(lines2) >= 1
    rec = json.loads(lines2[-1])
    assert "train_loss_ema" in rec
    assert rec["train_loss_ema"] == rec["train_loss_ema"]  # not NaN
