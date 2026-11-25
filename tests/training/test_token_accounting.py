"""Token accounting: logged tokens_seen matches sum of supervised targets in consumed batches."""

from __future__ import annotations

import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from data.causal_lm_block_dataset import CausalLmBlockDataset
from data.document_packing import DocumentBlockBuilder
from data.document_source import DatasetDocumentSource
from model.trainable_parameter_policy import get_trainable_parameter_policy
from training.run_artifact_writer import RunArtifactWriter
from training.run_config import RunConfig
from training.trainer import CausalLmTrainer, _collate_blocks, _count_supervised_targets


class _InMemoryDocumentSource(DatasetDocumentSource):
    """Minimal document source for token accounting tests."""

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


def test_trainer_tokens_seen_matches_supervised_targets(
    tiny_neox_model,
    fake_tokenizer_for_neox,
    tmp_path: Path,
) -> None:
    """Logged tokens_seen equals the sum of supervised targets in batches that contributed to steps.

    Trainer skips batches with n_tokens==0 or non-finite loss; we simulate the same
    loop and sum _count_supervised_targets(labels) for each batch that was used.
    """
    policy = get_trainable_parameter_policy("mlp_w_down_only")
    policy.apply_to_model(tiny_neox_model)
    model = tiny_neox_model
    tokenizer = fake_tokenizer_for_neox
    model = model.to("cpu")

    source = _InMemoryDocumentSource(["ab", "cd", "ef", "xy"])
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
        gradient_accumulation_steps=1,
        max_tokens_to_train=100,
        checkpoint_every_optimizer_steps=10,
        eval_every_optimizer_steps=None,
        max_validation_batches=None,
        random_seed=42,
    )
    config.validate()

    run_dir = tmp_path / "run_tokens"
    artifact_writer = RunArtifactWriter(run_dir)
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=1e-4)

    trainer = CausalLmTrainer(
        model=model,
        train_dataloader=train_loader,
        optimizer=optimizer,
        config=config,
        artifact_writer=artifact_writer,
        tokenizer=tokenizer,
    )
    trainer.train()

    metrics_path = run_dir / "metrics.jsonl"
    assert metrics_path.exists()
    lines = [ln for ln in metrics_path.read_text().strip().split("\n") if ln]
    assert len(lines) >= 1
    last_record = json.loads(lines[-1])
    logged_tokens_seen = last_record["tokens_seen"]
    num_steps = last_record["step"]

    # Replay: same dataloader order (same seed), count supervised targets for each
    # batch that contributed to an optimizer step (skip n_tokens==0); match grad accum.
    manual_sum = 0
    steps_done = 0
    accum_micro = 0
    train_iter = iter(train_loader)
    grad_accum_steps = config.gradient_accumulation_steps

    while steps_done < num_steps:
        try:
            batch = next(train_iter)
        except StopIteration:
            train_iter = iter(train_loader)
            batch = next(train_iter)

        n_tokens = _count_supervised_targets(batch["labels"])
        if n_tokens == 0:
            continue
        manual_sum += n_tokens
        accum_micro += 1
        if accum_micro >= grad_accum_steps:
            steps_done += 1
            accum_micro = 0

    assert logged_tokens_seen == manual_sum, (
        f"tokens_seen in metrics ({logged_tokens_seen}) != manual sum of supervised "
        f"targets ({manual_sum}) over {num_steps} steps"
    )
