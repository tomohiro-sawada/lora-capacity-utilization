"""Trainer resume smoke test: restart-state resume continues step/tokens forward."""

from __future__ import annotations

import json
from pathlib import Path

import huggingface_hub
import pytest
import torch
from torch.utils.data import DataLoader
from transformers import GPTNeoXForCausalLM

from data.causal_lm_block_dataset import CausalLmBlockDataset
from data.document_packing import DocumentBlockBuilder
from data.document_source import DatasetDocumentSource
from training.resume_resolver import load_resume_bundle_for_run_dir
from training.run_artifact_writer import RunArtifactWriter
from training.run_config import RunConfig
from training.run_layout_compat import list_checkpoint_dirs
from training.run_paths import RunPaths
from training.trainer import CausalLmTrainer, _collate_blocks

pytestmark = pytest.mark.integration_slow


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


def _make_config(*, max_tokens: int) -> RunConfig:
    cfg = RunConfig(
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
        random_seed=123,
    )
    cfg.validate()
    return cfg


def test_trainer_resume_continues_from_restart_state(
    tiny_neox_model,
    fake_tokenizer_for_neox,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("HF_CHECKPOINT_REPO_ID", "test/unused-checkpoints")
    monkeypatch.setenv("HF_CHECKPOINT_KEEP_LOCAL", "0")
    monkeypatch.setenv("HF_CHECKPOINT_ARCHIVE_ROOT", "unused")

    def forbid_checkpoint_network(*args, **kwargs):
        pytest.fail("local checkpoint save and resume must not contact the Hub")

    monkeypatch.setattr(
        huggingface_hub.HfApi, "upload_folder", forbid_checkpoint_network
    )
    monkeypatch.setattr(huggingface_hub.HfApi, "upload_file", forbid_checkpoint_network)
    monkeypatch.setattr(
        huggingface_hub.HfApi, "list_repo_files", forbid_checkpoint_network
    )
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", forbid_checkpoint_network)

    device = torch.device("cpu")
    tokenizer = fake_tokenizer_for_neox
    source = _InMemoryDocumentSource(["ab", "cd", "ef", "xy", "zz", "ww"])
    builder = DocumentBlockBuilder(
        tokenizer=tokenizer,
        context_length_tokens=4,
        append_eos_to_each_document=True,
        pack_documents_into_blocks=False,
    )
    dataset = CausalLmBlockDataset(source, builder, split_name="train")
    loader = DataLoader(dataset, batch_size=2, collate_fn=_collate_blocks)

    run_paths_a = RunPaths(
        output_root=tmp_path / "artifacts",
        run_uid="resume_a",
        pretty_name="resume_a",
    )
    run_paths_a.mkdirs()
    model_a = GPTNeoXForCausalLM(tiny_neox_model.config).to(device)
    model_a.load_state_dict(tiny_neox_model.state_dict(), strict=True)
    opt_a = torch.optim.AdamW(model_a.parameters(), lr=1e-3)
    trainer_a = CausalLmTrainer(
        model=model_a,
        train_dataloader=loader,
        optimizer=opt_a,
        config=_make_config(max_tokens=64),
        artifact_writer=RunArtifactWriter(run_paths_a),
        tokenizer=tokenizer,
    )
    trainer_a.train()

    ckpts = list_checkpoint_dirs(run_paths_a.run_dir)
    assert len(ckpts) > 1, "periodic saves must retain older local checkpoints"
    oldest_checkpoint = ckpts[0][1]
    retained_files = {
        path: path.read_bytes()
        for path in oldest_checkpoint.rglob("*")
        if path.is_file()
    }
    assert oldest_checkpoint / "restart_state.pt" in retained_files
    bundle = load_resume_bundle_for_run_dir(run_paths_a.run_dir)
    assert bundle.checkpoint_dir == ckpts[-1][1].resolve()
    resume_state = bundle.restart_state
    resumed_model = GPTNeoXForCausalLM.from_pretrained(bundle.checkpoint_dir).to(device)
    run_paths_b = RunPaths(
        output_root=tmp_path / "artifacts",
        run_uid="resume_b",
        pretty_name="resume_b",
    )
    run_paths_b.mkdirs()
    opt_b = torch.optim.AdamW(resumed_model.parameters(), lr=1e-3)
    trainer_b = CausalLmTrainer(
        model=resumed_model,
        train_dataloader=loader,
        optimizer=opt_b,
        config=_make_config(max_tokens=96),
        artifact_writer=RunArtifactWriter(run_paths_b),
        tokenizer=tokenizer,
    )
    trainer_b.train(resume_state=resume_state)

    metrics_path = run_paths_b.metrics_dir / "train.jsonl"
    records = [
        json.loads(line) for line in metrics_path.read_text().splitlines() if line
    ]
    assert records
    assert records[0]["step"] >= resume_state.step
    assert records[-1]["tokens_seen"] >= resume_state.tokens_seen
    assert {path: path.read_bytes() for path in retained_files} == retained_files
    assert not (run_paths_a.meta_dir / "checkpoint_archive.json").exists()
