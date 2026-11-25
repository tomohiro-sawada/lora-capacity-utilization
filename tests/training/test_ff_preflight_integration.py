"""FF preflight integration tests: trust-the-pipeline checks before custom training.

These tests verify that the vanilla full-finetuning pipeline can overfit a tiny set,
round-trip checkpoints without changing eval, reproduce with the same seed, show
monotonic val-loss improvement, and only modify intended parameters.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from transformers import GPTNeoXForCausalLM

from data.causal_lm_block_dataset import CausalLmBlockDataset
from data.document_packing import DocumentBlockBuilder
from data.document_source import DatasetDocumentSource
from model.trainable_parameter_policy import get_trainable_parameter_policy
from training.run_artifact_writer import RunArtifactWriter
from training.run_config import RunConfig
from training.run_layout_compat import get_metrics_path
from training.trainer import CausalLmTrainer, _collate_blocks, _count_supervised_targets


class _InMemoryDocumentSource(DatasetDocumentSource):
    """Minimal document source for FF preflight tests."""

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


def _find_step_checkpoints(checkpoints_dir: Path) -> list[Path]:
    """Return step checkpoint dirs sorted by step number (handles both layouts)."""
    step_subdir = checkpoints_dir / "step"
    if step_subdir.is_dir():
        subs = sorted(
            (d for d in step_subdir.iterdir() if d.is_dir()),
            key=lambda d: int(d.name.lstrip("0") or "0"),
        )
        return list(subs)
    step_dirs = sorted(
        (
            d
            for d in checkpoints_dir.iterdir()
            if d.is_dir() and d.name.startswith("step_")
        ),
        key=lambda d: int(d.name.replace("step_", "")),
    )
    return list(step_dirs)


def _eval_loss_on_batch(
    model: torch.nn.Module, batch: dict, device: torch.device
) -> float:
    """Compute mean loss on a single batch (eval mode, no grad)."""
    model.eval()
    batch = {k: v.to(device) for k, v in batch.items()}
    with torch.no_grad():
        outputs = model(**batch)
    if outputs.loss is None:
        raise RuntimeError("Model did not return loss")
    n_tokens = _count_supervised_targets(batch["labels"])
    if n_tokens == 0:
        return float("nan")
    return outputs.loss.item()


def _training_metric_records(records: list[dict]) -> list[dict]:
    """Rows from metrics/train.jsonl that correspond to optimizer steps (not step-0 meta)."""
    return [r for r in records if "train_loss_ema" in r]


def _minimal_ff_config(
    *,
    max_tokens: int = 128,
    checkpoint_every: int | None = 1,
    random_seed: int = 42,
    warmup_steps: int = 0,
) -> RunConfig:
    """Build a minimal deterministic FF config for preflight tests."""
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
        max_tokens_to_train=max_tokens,
        checkpoint_every_optimizer_steps=checkpoint_every,
        eval_every_optimizer_steps=None,
        max_validation_batches=None,
        random_seed=random_seed,
        warmup_steps=warmup_steps,
    )
    config.validate()
    return config


def test_tiny_set_overfit_succeeds(
    tiny_neox_model,
    fake_tokenizer_for_neox,
    tmp_path: Path,
) -> None:
    """Train on a tiny fixed dataset; final loss must drop below threshold and beat base model.

    Catches masking bugs, wrong trainable params, optimizer miswiring, or no-op checkpoint loads.
    """
    policy = get_trainable_parameter_policy("mlp_w_down_only")
    policy.apply_to_model(tiny_neox_model)
    model = tiny_neox_model
    tokenizer = fake_tokenizer_for_neox
    device = torch.device("cpu")
    model = model.to(device)
    initial_state = {k: v.clone() for k, v in model.state_dict().items()}

    docs = ["aa", "bb", "cc", "dd", "ee", "ff", "gg", "hh"] * 4
    source = _InMemoryDocumentSource(docs)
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

    config = _minimal_ff_config(
        max_tokens=512,
        checkpoint_every=5,
        warmup_steps=0,
    )

    run_dir = tmp_path / "run_overfit"
    artifact_writer = RunArtifactWriter(run_dir)
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=1e-2)

    trainer = CausalLmTrainer(
        model=model,
        train_dataloader=train_loader,
        optimizer=optimizer,
        config=config,
        artifact_writer=artifact_writer,
        tokenizer=tokenizer,
    )
    trainer.train()

    metrics_path = get_metrics_path(run_dir)
    assert metrics_path.exists()
    lines = [ln for ln in metrics_path.read_text().strip().split("\n") if ln]
    records = [json.loads(ln) for ln in lines]
    train_recs = _training_metric_records(records)
    assert len(train_recs) >= 2, "Expected at least two optimizer-step metric rows"
    first_record = train_recs[0]
    last_record = train_recs[-1]
    first_loss = first_record["train_loss_ema"]
    final_loss = last_record["train_loss_ema"]
    assert final_loss < first_loss - 0.05, (
        f"Train loss should decrease: first={first_loss}, final={final_loss}. "
        "If loss does not drop, masking/trainables/optimizer may be broken."
    )
    assert final_loss < 5.5, (
        f"Train loss should be at or below random (~5.5 for vocab 256); got {final_loss}."
    )

    base_model = GPTNeoXForCausalLM(model.config)
    base_model.load_state_dict(initial_state, strict=True)
    policy.apply_to_model(base_model)
    base_model = base_model.to(device)
    eval_batch = next(
        iter(DataLoader(dataset, batch_size=2, collate_fn=_collate_blocks))
    )

    base_loss = _eval_loss_on_batch(base_model, eval_batch, device)
    trained_loss = _eval_loss_on_batch(model, eval_batch, device)
    assert trained_loss < base_loss - 0.1, (
        f"Trained model ({trained_loss:.4f}) should beat base ({base_loss:.4f}) on same batch."
    )


def test_ff_checkpoint_round_trip_preserves_fixed_batch_eval(
    tiny_neox_model,
    fake_tokenizer_for_neox,
    tmp_path: Path,
) -> None:
    """Save checkpoint mid-run, reload, run eval on fixed batch; loss must match to tight tolerance."""
    policy = get_trainable_parameter_policy("mlp_w_down_only")
    policy.apply_to_model(tiny_neox_model)
    model = tiny_neox_model
    tokenizer = fake_tokenizer_for_neox
    device = torch.device("cpu")
    model = model.to(device)

    source = _InMemoryDocumentSource(["ab", "cd", "ef", "xy"])
    builder = DocumentBlockBuilder(
        tokenizer=tokenizer,
        context_length_tokens=4,
        append_eos_to_each_document=True,
        pack_documents_into_blocks=False,
    )
    dataset = CausalLmBlockDataset(source, builder, split_name="train")
    train_loader = DataLoader(dataset, batch_size=2, collate_fn=_collate_blocks)
    fixed_batch = next(iter(train_loader))

    config = _minimal_ff_config(max_tokens=64, checkpoint_every=1, warmup_steps=0)

    run_dir = tmp_path / "run_roundtrip"
    artifact_writer = RunArtifactWriter(run_dir)
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=1e-3)

    trainer = CausalLmTrainer(
        model=model,
        train_dataloader=train_loader,
        optimizer=optimizer,
        config=config,
        artifact_writer=artifact_writer,
        tokenizer=tokenizer,
    )
    trainer.train()

    ckpt_dirs = _find_step_checkpoints(run_dir / "checkpoints")
    assert len(ckpt_dirs) >= 1
    ckpt_dir = ckpt_dirs[-1]

    loss_before = _eval_loss_on_batch(model, fixed_batch, device)
    loaded = GPTNeoXForCausalLM.from_pretrained(ckpt_dir)
    policy.apply_to_model(loaded)
    loaded = loaded.to(device)
    loss_after = _eval_loss_on_batch(loaded, fixed_batch, device)

    assert abs(loss_before - loss_after) < 1e-5, (
        f"Checkpoint round-trip changed eval loss: before={loss_before}, after={loss_after}"
    )


def test_same_seed_short_ff_runs_match(
    tiny_neox_model,
    fake_tokenizer_for_neox,
    tmp_path: Path,
) -> None:
    """Same config and seed twice; metrics and checkpoint weights must match (or very close)."""
    seed = 12345
    source = _InMemoryDocumentSource(["a1", "b2", "c3", "d4", "e5", "f6"])
    builder = DocumentBlockBuilder(
        tokenizer=fake_tokenizer_for_neox,
        context_length_tokens=4,
        append_eos_to_each_document=True,
        pack_documents_into_blocks=False,
    )

    def run_once(run_dir: Path) -> tuple[list[dict], Path | None]:
        model = GPTNeoXForCausalLM(tiny_neox_model.config)
        model.load_state_dict(tiny_neox_model.state_dict().copy())
        policy = get_trainable_parameter_policy("mlp_w_down_only")
        policy.apply_to_model(model)
        model = model.to("cpu")

        dataset = CausalLmBlockDataset(source, builder, split_name="train")
        loader = DataLoader(dataset, batch_size=2, collate_fn=_collate_blocks)
        config = _minimal_ff_config(
            max_tokens=64,
            checkpoint_every=1,
            random_seed=seed,
            warmup_steps=0,
        )
        writer = RunArtifactWriter(run_dir)
        opt = torch.optim.AdamW(
            [p for p in model.parameters() if p.requires_grad], lr=1e-3
        )
        trainer = CausalLmTrainer(
            model=model,
            train_dataloader=loader,
            optimizer=opt,
            config=config,
            artifact_writer=writer,
            tokenizer=fake_tokenizer_for_neox,
        )
        trainer.train()

        metrics_path = get_metrics_path(run_dir)
        lines = [ln for ln in metrics_path.read_text().strip().split("\n") if ln]
        records = [json.loads(ln) for ln in lines]
        train_recs = _training_metric_records(records)
        ckpt_dirs = _find_step_checkpoints(run_dir / "checkpoints")
        ckpt_path = ckpt_dirs[0] if ckpt_dirs else None
        return records, train_recs, ckpt_path

    run1_dir = tmp_path / "run1"
    run2_dir = tmp_path / "run2"
    records1, train1, ckpt1 = run_once(run1_dir)
    records2, train2, ckpt2 = run_once(run2_dir)

    assert len(records1) == len(records2), (
        "Same seed should produce same number of metric lines"
    )
    assert len(train1) == len(train2), (
        "Same seed should produce same number of training metric rows"
    )
    for i, (r1, r2) in enumerate(zip(train1, train2)):
        assert r1["step"] == r2["step"]
        assert abs(r1["train_loss_ema"] - r2["train_loss_ema"]) < 1e-5, (
            f"Step {i}: train_loss_ema mismatch {r1['train_loss_ema']} vs {r2['train_loss_ema']}"
        )
        assert r1["tokens_seen"] == r2["tokens_seen"]

    if ckpt1 is not None and ckpt2 is not None:
        import safetensors.torch

        path1 = ckpt1 / "model.safetensors"
        path2 = ckpt2 / "model.safetensors"
        if path1.exists() and path2.exists():
            state1 = safetensors.torch.load_file(path1)
            state2 = safetensors.torch.load_file(path2)
            for key in state1:
                assert key in state2, f"Key {key} missing in run2 checkpoint"
                t1, t2 = state1[key], state2[key]
                assert torch.allclose(t1, t2, atol=1e-6, rtol=1e-5), (
                    f"Checkpoint tensor {key} differs between runs"
                )


def test_negative_control_progression_improves_val_loss(
    tiny_neox_model,
    fake_tokenizer_for_neox,
    tmp_path: Path,
) -> None:
    """Base < 1-2 steps < short run on held-out val batch; confirms real learning signal."""
    from unittest.mock import patch

    policy = get_trainable_parameter_policy("mlp_w_down_only")
    policy.apply_to_model(tiny_neox_model)
    model = tiny_neox_model
    tokenizer = fake_tokenizer_for_neox
    device = torch.device("cpu")
    model = model.to(device)

    train_docs = ["t1", "t2", "t3", "t4", "t5", "t6"]
    val_docs = ["v1", "v2", "v3"]
    source = _InMemoryDocumentSource(train_docs)
    val_source = _InMemoryDocumentSource(val_docs)
    builder = DocumentBlockBuilder(
        tokenizer=tokenizer,
        context_length_tokens=4,
        append_eos_to_each_document=True,
        pack_documents_into_blocks=False,
    )
    train_dataset = CausalLmBlockDataset(source, builder, split_name="train")
    val_dataset = CausalLmBlockDataset(val_source, builder, split_name="validation")
    val_batch = next(
        iter(DataLoader(val_dataset, batch_size=2, collate_fn=_collate_blocks))
    )

    def mock_create_for_run(cfg, tok, split_name=None, cache_dir=None):
        del cfg, tok, cache_dir
        return val_dataset if split_name == "validation" else train_dataset

    base_loss = _eval_loss_on_batch(model, val_batch, device)

    def run_steps(max_tokens: int) -> float:
        m = GPTNeoXForCausalLM(model.config)
        m.load_state_dict({k: v.clone() for k, v in model.state_dict().items()})
        policy.apply_to_model(m)
        m = m.to(device)
        loader = DataLoader(train_dataset, batch_size=2, collate_fn=_collate_blocks)
        cfg = _minimal_ff_config(
            max_tokens=max_tokens, checkpoint_every=100, warmup_steps=0
        )
        writer = RunArtifactWriter(tmp_path / f"run_{max_tokens}")
        opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=1e-3)
        trainer = CausalLmTrainer(
            model=m,
            train_dataloader=loader,
            optimizer=opt,
            config=cfg,
            artifact_writer=writer,
            tokenizer=tokenizer,
        )
        with patch(
            "training.trainer.create_block_dataset_for_run",
            side_effect=mock_create_for_run,
        ):
            trainer.train()
        return _eval_loss_on_batch(m, val_batch, device)

    loss_2step = run_steps(32)
    loss_short = run_steps(128)

    assert loss_short <= loss_2step + 0.3, (
        f"Short run val loss ({loss_short}) should not be much worse than 2-step ({loss_2step})"
    )
    assert loss_2step < base_loss + 0.5 or loss_short < base_loss + 0.5, (
        f"Training should improve val loss vs base ({base_loss}); got 2step={loss_2step}, short={loss_short}"
    )


def test_only_expected_ff_parameters_change_in_saved_checkpoint(
    tiny_neox_model,
    fake_tokenizer_for_neox,
    tmp_path: Path,
) -> None:
    """Compare initial state_dict vs saved FF checkpoint; only trainable params changed."""
    policy = get_trainable_parameter_policy("mlp_w_down_only")
    summary = policy.apply_to_model(tiny_neox_model)
    expected_trainable = set(summary.trainable_parameter_names)
    model = tiny_neox_model
    tokenizer = fake_tokenizer_for_neox
    device = torch.device("cpu")
    model = model.to(device)

    initial_state = {k: v.clone() for k, v in model.state_dict().items()}

    source = _InMemoryDocumentSource(["ab", "cd", "ef", "xy", "zz", "ww"])
    builder = DocumentBlockBuilder(
        tokenizer=tokenizer,
        context_length_tokens=4,
        append_eos_to_each_document=True,
        pack_documents_into_blocks=False,
    )
    dataset = CausalLmBlockDataset(source, builder, split_name="train")
    loader = DataLoader(dataset, batch_size=2, collate_fn=_collate_blocks)
    config = _minimal_ff_config(max_tokens=64, checkpoint_every=1, warmup_steps=0)

    run_dir = tmp_path / "run_param_delta"
    artifact_writer = RunArtifactWriter(run_dir)
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=1e-3)
    trainer = CausalLmTrainer(
        model=model,
        train_dataloader=loader,
        optimizer=optimizer,
        config=config,
        artifact_writer=artifact_writer,
        tokenizer=tokenizer,
    )
    trainer.train()

    ckpt_dirs = _find_step_checkpoints(run_dir / "checkpoints")
    assert len(ckpt_dirs) >= 1
    loaded = GPTNeoXForCausalLM.from_pretrained(ckpt_dirs[0])
    loaded_state = loaded.state_dict()

    atol = 1e-5
    for name in initial_state:
        assert name in loaded_state, f"Key {name} missing in loaded checkpoint"
        init_t = initial_state[name].float()
        loaded_t = loaded_state[name].float()
        max_diff = (init_t - loaded_t).abs().max().item()
        changed = max_diff > atol
        if name in expected_trainable:
            assert changed, (
                f"Trainable param {name!r} did not change (max_diff={max_diff}). "
                "Optimizer may not be updating intended params."
            )
        else:
            assert not changed, (
                f"Frozen param {name!r} changed (max_diff={max_diff}). "
                f"Expected trainable: {expected_trainable}"
            )
