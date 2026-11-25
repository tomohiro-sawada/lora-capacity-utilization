"""Trainer-level tests: linear warmup LR matches LambdaLR + logged lr."""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path

import pytest
import torch
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader

from data.causal_lm_block_dataset import CausalLmBlockDataset
from data.document_packing import DocumentBlockBuilder
from data.document_source import DatasetDocumentSource
from model.trainable_parameter_policy import get_trainable_parameter_policy
from training.lr_schedule import linear_warmup_multiplier
from training.run_artifact_writer import RunArtifactWriter
from training.run_config import RunConfig
from training.trainer import CausalLmTrainer, _collate_blocks


class _InMemoryDocumentSource(DatasetDocumentSource):
    """Minimal document source for trainer integration tests."""

    def __init__(self, documents: list[str]) -> None:
        self._documents = documents

    @property
    def dataset_id(self) -> str:
        return "test"

    @property
    def template_version(self) -> str:
        return "v1"

    def iter_serialized_documents(self, split_name: str) -> Iterator[str]:
        del split_name
        yield from self._documents

    def get_document_stratum(self, example: dict) -> None:
        del example
        return None


def test_trainer_warmup_logged_lr_matches_schedule(
    tiny_neox_model,
    fake_tokenizer_for_neox,
    tmp_path: Path,
) -> None:
    """After each optimizer step, logged lr equals base_lr * linear_warmup_multiplier."""
    policy = get_trainable_parameter_policy("mlp_w_down_only")
    policy.apply_to_model(tiny_neox_model)
    model = tiny_neox_model.to(torch.device("cpu"))
    tokenizer = fake_tokenizer_for_neox

    source = _InMemoryDocumentSource(["ab", "cd", "ef", "gh", "ij", "kl"])
    builder = DocumentBlockBuilder(
        tokenizer=tokenizer,
        context_length_tokens=4,
        append_eos_to_each_document=True,
        pack_documents_into_blocks=False,
    )
    dataset = CausalLmBlockDataset(source, builder, split_name="train")
    train_loader = DataLoader(
        dataset,
        batch_size=2,
        collate_fn=_collate_blocks,
    )

    base_lr = 1e-3
    warmup_steps = 3
    config = RunConfig(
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
        gradient_accumulation_steps=2,
        learning_rate=base_lr,
        warmup_steps=warmup_steps,
        max_tokens_to_train=512,
        checkpoint_every_optimizer_steps=None,
        eval_every_optimizer_steps=None,
        max_validation_batches=None,
        random_seed=0,
    )
    config.validate()

    run_dir = tmp_path / "run_warmup"
    artifact_writer = RunArtifactWriter(run_dir)
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=base_lr)

    trainer = CausalLmTrainer(
        model=model,
        train_dataloader=train_loader,
        optimizer=optimizer,
        config=config,
        artifact_writer=artifact_writer,
        tokenizer=tokenizer,
    )
    trainer.train()

    # Reference: same LambdaLR + linear_warmup_multiplier as CausalLmTrainer (PyTorch
    # passes scheduler ``last_epoch`` into lr_lambda; match empirically).
    ref_param = torch.nn.Parameter(torch.zeros(1))
    ref_opt = torch.optim.AdamW([ref_param], lr=base_lr)

    def _lr_lambda(step: int) -> float:
        return linear_warmup_multiplier(step, warmup_steps)

    ref_sched = LambdaLR(ref_opt, _lr_lambda)
    expected_lr_after_step: dict[int, float] = {}
    for s in range(1, warmup_steps + 2):
        ref_opt.step()
        ref_sched.step()
        expected_lr_after_step[s] = ref_opt.param_groups[0]["lr"]

    metrics_path = run_dir / "metrics.jsonl"
    assert metrics_path.exists()
    lines = [ln for ln in metrics_path.read_text().strip().split("\n") if ln]
    by_step: dict[int, dict] = {}
    for ln in lines:
        rec = json.loads(ln)
        s = rec.get("step")
        # Prefer training rows; ``epoch_end`` and other events reuse ``step`` without ``lr``.
        if s is not None and "train_loss_raw" in rec:
            by_step[int(s)] = rec

    for step in range(1, warmup_steps + 1):
        assert step in by_step, f"Expected metrics for optimizer step {step}"
        logged_lr = by_step[step]["lr"]
        want = expected_lr_after_step[step]
        assert logged_lr == pytest.approx(want, rel=1e-5, abs=1e-9), (
            f"step={step}: expected lr={want}, got {logged_lr}"
        )

    # Past warmup, LR should match reference peak
    if warmup_steps + 1 in by_step:
        assert by_step[warmup_steps + 1]["lr"] == pytest.approx(
            expected_lr_after_step[warmup_steps + 1], rel=1e-5, abs=1e-9
        )
