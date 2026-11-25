#!/usr/bin/env python3
"""Capture and compare end-to-end training behavior on tiny offline fixtures.

Purpose: a refactor of the training path must not change what a run computes.
``capture`` builds a tiny random Qwen2 snapshot, a tiny tokenizer and local JSONL
inputs in a fresh directory, then drives the real entrypoint
(``scripts/training/run_train.py::main``) for standard LoRA with the Rényi-2
penalty, its zero-weight control and dense fine-tuning. Nothing is mocked: model/tokenizer loading, ``build_model_for_run``,
the mixture stream, masking, the objective, checkpoints and resume all run as
they would for a real config. ``compare`` diffs two captures exactly.

Run ``capture`` on the pre-change and post-change source trees in the same
environment and compare the two files. This establishes wiring/numerical parity
on tiny CPU fixtures only; it is not paper reproduction and says nothing about
production weights, datasets, or GPU numerics.

All fixture inputs are addressed by paths relative to the capture directory,
because mixture child shuffle seeds are derived from the child dataset-id string;
absolute paths would make two captures incomparable.
"""
# ruff: noqa: E402  — sys.path is extended before importing project modules

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import os
import shutil
import sys
from pathlib import Path
from typing import Any
from unittest.mock import patch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
for _p in (str(PROJECT_ROOT), str(PROJECT_ROOT / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import torch

MODEL_DIR = "model/tiny-qwen2"
MODEL_DIR_BF16 = "model/tiny-qwen2-bf16"
HIDDEN = 16  # min(in, out) of down_proj: the maximal LoRA rank, like r=896 on 0.5B
MIX_ID = (
    "mix:local_messages_jsonl:data/math_train.jsonl"
    "|local_messages_jsonl:data/translate_train.jsonl"
    "|local_messages_jsonl:data/instruct_train.jsonl"
    "::weights=0.45,0.10,0.45::seed=0::shuffle_buffer=8"
)
SINGLE_ID = "local_messages_jsonl:data/instruct_train.jsonl"

# Run-record fields that legitimately differ between two executions.
VOLATILE_KEYS = frozenset(
    {
        "created_at",
        "updated_at",
        "finished_at",
        "started_at",
        "hostname",
        "timestamp",
        "time",
        "wall_time_s",
        "elapsed_s",
        "git_commit",
        "git_branch",
        "git_is_dirty",
        "python_version",
        "torch_version",
        "cuda_version",
        "run_dir",
        "latest_checkpoint_dir",
        "checkpoint_dir",
    }
)

_WORDS = (
    "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu xi "
    "omicron pi rho sigma tau upsilon phi chi psi omega one two three four five "
    "six seven eight nine ten add subtract total answer equals translate into "
    "hausa czech english write explain river mountain market teacher student"
).split()


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _tensor_digest(t: torch.Tensor) -> dict[str, Any]:
    """Exact content hash plus shape/dtype; float tensors are hashed as stored."""
    c = t.detach().cpu().contiguous()
    if c.dtype == torch.bfloat16:
        raw = c.view(torch.int16).numpy().tobytes()
    else:
        raw = c.numpy().tobytes()
    return {"shape": list(c.shape), "dtype": str(c.dtype), "sha256": _sha256_bytes(raw)}


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")


def _sentence(seed: int, n: int) -> str:
    return " ".join(_WORDS[(seed * 7 + i * 3) % len(_WORDS)] for i in range(n))


def _messages_rows(domain: int, count: int, offset: int = 0) -> list[dict[str, Any]]:
    rows = []
    for i in range(count):
        k = domain * 101 + offset + i
        rows.append(
            {
                "messages": [
                    {"role": "user", "content": _sentence(k, 4 + (k % 5))},
                    {"role": "assistant", "content": _sentence(k + 13, 3 + (k % 7))},
                ]
            }
        )
    return rows


def build_fixtures(root: Path) -> None:
    """Write the tiny model snapshots, tokenizer and local datasets under ``root``."""
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM

    data = root / "data"
    _write_jsonl(data / "math_train.jsonl", _messages_rows(1, 24))
    _write_jsonl(data / "translate_train.jsonl", _messages_rows(2, 24))
    _write_jsonl(data / "instruct_train.jsonl", _messages_rows(3, 24))
    _write_jsonl(data / "math_heldout.jsonl", _messages_rows(1, 8, offset=500))
    _write_jsonl(data / "translate_heldout.jsonl", _messages_rows(2, 8, offset=500))
    _write_jsonl(
        data / "ref_wiki.jsonl",
        [{"text": _sentence(900 + i, 9 + (i % 6))} for i in range(10)],
    )
    _write_jsonl(
        data / "ref_starcoder.jsonl",
        [{"text": _sentence(700 + i, 11 + (i % 4))} for i in range(10)],
    )

    specials = ["<pad>", "<eos>", "<unk>"]
    punct = ["#", ":", "###", "User", "Assistant", "System"]
    vocab = {tok: i for i, tok in enumerate(specials + punct + sorted(set(_WORDS)))}
    tok = Tokenizer(models.WordLevel(vocab=vocab, unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    fast = PreTrainedTokenizerFast(
        tokenizer_object=tok,
        eos_token="<eos>",
        pad_token="<pad>",
        unk_token="<unk>",
    )

    cfg = Qwen2Config(
        vocab_size=len(vocab),
        hidden_size=HIDDEN,
        intermediate_size=2 * HIDDEN,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=2,
        max_position_embeddings=64,
        bos_token_id=None,
        eos_token_id=vocab["<eos>"],
        pad_token_id=vocab["<pad>"],
        tie_word_embeddings=False,
    )
    torch.manual_seed(20261111)
    model = Qwen2ForCausalLM(cfg)
    model.save_pretrained(root / MODEL_DIR)
    fast.save_pretrained(root / MODEL_DIR)
    # Qwen2.5 checkpoints are stored in bfloat16; this copy probes loader/adapter dtypes.
    model.to(torch.bfloat16).save_pretrained(root / MODEL_DIR_BF16)
    fast.save_pretrained(root / MODEL_DIR_BF16)


def _base_config() -> dict[str, Any]:
    """Tiny analogue of the mixture recipe: packed assistant-only blocks, token budget."""
    return {
        "base_model_id": MODEL_DIR,
        "fine_tuning_dataset_id": MIX_ID,
        "dataset_split_name_train": "train",
        "dataset_split_name_validation": "validation",
        "context_length_tokens": 24,
        "pack_documents_into_blocks": True,
        "batch_padding": "dynamic",
        "supervision_mode": "assistant_only",
        "objective_name": "sft",
        "trainable_parameter_policy": "mlp_w_down_only",
        "adaptation_method": "lora",
        "adapter_type": "standard_lora",
        "lora_rank": HIDDEN,
        "lora_alpha": float(2 * HIDDEN),
        "lora_dropout": 0.0,
        "micro_batch_size_sequences": 1,
        "gradient_accumulation_steps": 2,
        "learning_rate": 1e-3,
        "warmup_steps": 3,
        "lr_schedule_type": "linear_warmup",
        "max_tokens_to_train": 260,
        "optimizer_name": "adamw",
        "weight_decay": 0.01,
        "eval_every_optimizer_steps": 4,
        "max_validation_batches": 3,
        "checkpoint_every_optimizer_steps": 5,
        "loss_ema_beta": 0.99,
        "rank_penalty_type": "none",
        "rank_penalty_weight": 0.0,
        "record_rank_metrics": True,
        "rank_metric_every_optimizer_steps": 2,
        "rank_penalty_eps": 1e-8,
        "rank_penalty_reduction": "sum",
        "random_seed": 0,
        "ood_eval_datasets": {
            "gsm8k": "local_messages_jsonl:data/math_heldout.jsonl",
            "wmt_cs_en": "local_messages_jsonl:data/translate_heldout.jsonl",
            "ref_wiki": "local_jsonl:data/ref_wiki.jsonl",
            "ref_starcoder": "local_jsonl:data/ref_starcoder.jsonl",
        },
        "ood_max_batches": 3,
    }


def case_configs() -> dict[str, dict[str, Any]]:
    """Standard LoRA with active penalties, zero-weight controls, and dense runs."""
    base = _base_config()

    def derive(**overrides: Any) -> dict[str, Any]:
        out = dict(base)
        out.update(overrides)
        return out

    entropy = {
        "rank_penalty_type": "entropy",
        "rank_penalty_weight": 0.1,
        "rank_penalty_warmup_steps": 4,
        "rank_penalty_schedule_type": "linear",
        "rank_penalty_start_step": 0,
    }
    single_task = {
        "fine_tuning_dataset_id": SINGLE_ID,
        "max_tokens_to_train": 0,
        "max_epochs": 1,
        "epoch_boundary_behavior": "count_and_stop",
        "ood_eval_datasets": {
            "ref_wiki": "local_jsonl:data/ref_wiki.jsonl",
            "ref_starcoder": "local_jsonl:data/ref_starcoder.jsonl",
        },
    }
    return {
        "mix_lora_control": derive(),
        "mix_lora_entropy_ramp_from_0": derive(**entropy),
        "mix_lora_entropy_late_start": derive(
            **{**entropy, "rank_penalty_start_step": 4}
        ),
        "mix_dense_ff": derive(
            adaptation_method="ff",
            lora_rank=None,
            lora_alpha=None,
            lora_dropout=None,
            learning_rate=3e-4,
            weight_decay=0.0,
            micro_batch_size_sequences=4,
            rank_metric_every_optimizer_steps=None,
        ),
        "single_lora_control": derive(**single_task),
        "single_dense_ff": derive(
            **single_task,
            adaptation_method="ff",
            lora_rank=None,
            lora_alpha=None,
            lora_dropout=None,
            rank_metric_every_optimizer_steps=None,
        ),
    }


def _scrub(obj: Any) -> Any:
    """Drop fields that differ between executions of identical computations."""
    if isinstance(obj, dict):
        return {k: _scrub(v) for k, v in obj.items() if k not in VOLATILE_KEYS}
    if isinstance(obj, list):
        return [_scrub(v) for v in obj]
    return obj


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _run_entrypoint(argv: list[str]) -> None:
    import scripts.training.run_train as run_train

    with patch.object(sys, "argv", ["run_train.py", *argv]):
        run_train.main()


def _load_config(path: Path):
    import scripts.training.run_train as run_train

    cfg = run_train._load_config_from_json(path)
    cfg.validate()
    return cfg


def _initial_state(config_path: Path) -> dict[str, Any]:
    """Seed and build exactly as the entrypoint does, then describe trainables/groups."""
    from model.model_factory import build_model_for_run
    from training.optimizer_factory import create_optimizer
    from training.seed_control import set_global_seed

    config = _load_config(config_path)
    set_global_seed(config.random_seed, seed_cuda=False)
    model = build_model_for_run(config, device_map="cpu")
    trainables = {
        name: _tensor_digest(p)
        for name, p in model.named_parameters()
        if p.requires_grad
    }
    frozen_dtypes = sorted(
        {str(p.dtype) for _n, p in model.named_parameters() if not p.requires_grad}
    )
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = create_optimizer(
        config, trainable, named_params=model.named_parameters()
    )
    by_id = {id(p): n for n, p in model.named_parameters()}
    groups = [
        {
            "weight_decay": g["weight_decay"],
            "lr": g["lr"],
            "params": sorted(by_id[id(p)] for p in g["params"]),
        }
        for g in optimizer.param_groups
    ]
    return {
        "trainables": trainables,
        "trainable_count": sum(p.numel() for p in trainable),
        "frozen_dtypes": frozen_dtypes,
        "optimizer_param_groups": groups,
    }


def _first_batches(config_path: Path, n: int = 6) -> list[dict[str, Any]]:
    """Hash the first microbatches of the train stream as the entrypoint builds it."""
    from torch.utils.data import DataLoader

    from data.collators import DynamicPaddingCollator
    from data.dataset_loader import create_block_dataset_for_run
    from model.model_factory import create_tokenizer
    from training.run_config import model_revision_kwargs
    from training.trainer import _collate_blocks, _count_supervised_targets

    config = _load_config(config_path)
    # Same pinned tokenizer as the training entrypoint.
    tokenizer = create_tokenizer(
        config.base_model_id,
        **model_revision_kwargs(config.base_model_id, config.base_model_revision),
    )
    dataset = create_block_dataset_for_run(
        config, tokenizer, split_name=config.dataset_split_name_train
    )
    if config.batch_padding == "dynamic":
        pad_id = getattr(tokenizer, "pad_token_id", None) or getattr(
            tokenizer, "eos_token_id", 0
        )
        collate = DynamicPaddingCollator(pad_token_id=pad_id)
    else:
        collate = _collate_blocks
    loader = DataLoader(
        dataset, batch_size=config.micro_batch_size_sequences, collate_fn=collate
    )
    out = []
    for i, batch in enumerate(loader):
        if i >= n:
            break
        out.append(
            {
                "input_ids": _tensor_digest(batch["input_ids"]),
                "attention_mask": _tensor_digest(batch["attention_mask"]),
                "labels": _tensor_digest(batch["labels"]),
                "supervised_targets": int(_count_supervised_targets(batch["labels"])),
                "masked_labels": int((batch["labels"] == -100).sum().item()),
                "padding_positions": int((batch["attention_mask"] == 0).sum().item()),
            }
        )
    return out


def _final_state(config_path: Path, run_dir: Path) -> dict[str, Any]:
    """Reload the last step checkpoint into a fresh build and probe its predictions."""
    from model.lora_factor_views import iter_lora_factor_views
    from model.model_factory import build_model_for_run, create_tokenizer
    from training.checkpoint_loader import apply_training_checkpoint_weights
    from training.run_config import model_revision_kwargs
    from training.run_layout_compat import list_checkpoint_dirs
    from training.seed_control import set_global_seed

    config = _load_config(config_path)
    ckpts = list_checkpoint_dirs(run_dir)
    out: dict[str, Any] = {"checkpoints": [name for name, _ in ckpts]}
    if not ckpts:
        return out
    _name, ckpt_dir = ckpts[-1]
    set_global_seed(config.random_seed, seed_cuda=False)
    model = build_model_for_run(config, device_map="cpu")
    model = apply_training_checkpoint_weights(
        model, ckpt_dir, device=torch.device("cpu")
    )
    model.eval()
    out["reloaded_trainables"] = {
        name: _tensor_digest(p)
        for name, p in model.named_parameters()
        if "lora_" in name or "down_proj" in name
    }
    tokenizer = create_tokenizer(
        config.base_model_id,
        **model_revision_kwargs(config.base_model_id, config.base_model_revision),
    )
    probe = tokenizer(
        "### User:\nalpha beta gamma\n\n### Assistant:\ndelta epsilon zeta\n",
        return_tensors="pt",
    )
    with torch.no_grad():
        result = model(
            input_ids=probe["input_ids"],
            attention_mask=probe["attention_mask"],
            labels=probe["input_ids"],
        )
    out["probe_logits"] = _tensor_digest(result.logits.float())
    out["probe_loss"] = float(result.loss.item())
    if config.adaptation_method == "lora":
        updates = {}
        for view in iter_lora_factor_views(model):
            delta = float(view.scaling) * (view.lora_b.float() @ view.lora_a.float())
            svals = torch.linalg.svdvals(delta.detach())
            updates[view.base_weight_name] = {
                "delta": _tensor_digest(delta),
                "frobenius_norm": float(torch.linalg.norm(delta).item()),
                "spectral_norm": float(svals.max().item()),
            }
        out["effective_updates"] = updates
    return out


def _collect_run(out_root: Path, uid: str) -> dict[str, Any]:
    run_dir = out_root / "runs" / uid
    record: dict[str, Any] = {
        "meta_run": _scrub(json.loads((run_dir / "meta" / "run.json").read_text())),
        "resolved_config": json.loads(
            (run_dir / "config" / "resolved.json").read_text()
        ),
        "input_config": json.loads((run_dir / "config" / "input.json").read_text()),
        "metrics": _scrub(_read_jsonl(run_dir / "metrics" / "train.jsonl")),
    }
    index_path = out_root / "index" / "by_pretty_name" / f"{uid}.json"
    if index_path.exists():
        record["index"] = _scrub(json.loads(index_path.read_text()))
    return record


def _resume_comparison(
    out_root: Path, cfg_path: Path, source_uid: str
) -> dict[str, Any]:
    """Resume a copy of an uninterrupted run from its first checkpoint.

    The copy keeps only the earliest step checkpoint, so the resumed process must
    recompute every later update from restored optimizer/RNG/data-cursor state.
    Equality with the uninterrupted run is reported, not assumed.
    """
    from training.run_layout_compat import list_checkpoint_dirs

    src = out_root / "runs" / source_uid
    ckpts = list_checkpoint_dirs(src)
    if len(ckpts) < 2:
        return {"skipped": "needs at least two step checkpoints"}
    first_name, first_dir = ckpts[0]
    first_step = int(first_name.split("_")[1])
    uid = f"{source_uid}__resumed"
    dst = out_root / "runs" / uid
    (dst / "checkpoints" / "step").mkdir(parents=True)
    shutil.copytree(first_dir, dst / "checkpoints" / "step" / first_dir.name)
    shutil.copytree(src / "config", dst / "config")
    shutil.copytree(src / "meta", dst / "meta")
    if (src / "tokenizer").is_dir():
        shutil.copytree(src / "tokenizer", dst / "tokenizer")
    (dst / "metrics").mkdir()
    with (dst / "metrics" / "train.jsonl").open("w", encoding="utf-8") as f:
        for rec in _read_jsonl(src / "metrics" / "train.jsonl"):
            if int(rec.get("step", 0)) <= first_step:
                f.write(json.dumps(rec) + "\n")
    _run_entrypoint(
        [
            "--config",
            str(cfg_path),
            "--run_id",
            uid,
            "--output_dir",
            str(out_root),
            "--no-wandb",
            "--device",
            "cpu",
            "--resume-mode",
            "required",
            "--resume-from-run-uid",
            uid,
        ]
    )

    def later(run_uid: str) -> list[dict[str, Any]]:
        rows = _read_jsonl(out_root / "runs" / run_uid / "metrics" / "train.jsonl")
        return _scrub(
            [
                r
                for r in rows
                if int(r.get("step", 0)) > first_step and r.get("event") != "resume"
            ]
        )

    full, resumed = later(source_uid), later(uid)
    return {
        "resumed_from_step": first_step,
        "post_resume_metrics_identical": full == resumed,
        "post_resume_metric_records": len(resumed),
        "uninterrupted_metric_records": len(full),
        "final_state": _final_state(cfg_path, dst),
    }


def _dtype_probe() -> dict[str, Any]:
    """Loader and adapter dtypes for a bfloat16-stored snapshot with model_dtype unset."""
    from model.model_factory import build_model_for_run
    from training.run_config import RunConfig

    out: dict[str, Any] = {}
    for label, extra in (
        ("standard_lora", {}),
        (
            "dense_ff",
            {
                "adaptation_method": "ff",
                "lora_rank": None,
                "lora_alpha": None,
                "lora_dropout": None,
            },
        ),
    ):
        raw = {**_base_config(), "base_model_id": MODEL_DIR_BF16, **extra}
        known = RunConfig.__dataclass_fields__.keys()
        config = RunConfig(**{k: v for k, v in raw.items() if k in known})
        model = build_model_for_run(config, device_map="cpu")
        out[label] = {
            "trainable_dtypes": sorted(
                {str(p.dtype) for p in model.parameters() if p.requires_grad}
            ),
            "frozen_dtypes": sorted(
                {str(p.dtype) for p in model.parameters() if not p.requires_grad}
            ),
        }
    return out


def capture(out_dir: Path) -> Path:
    out_dir = out_dir.resolve()
    if out_dir.exists():
        raise SystemExit(f"refusing to reuse existing capture directory: {out_dir}")
    out_dir.mkdir(parents=True)
    os.environ.setdefault("WANDB_MODE", "disabled")
    os.environ.pop("WANDB_API_KEY", None)
    torch.set_num_threads(1)
    build_fixtures(out_dir)

    out_root = Path("artifacts/training")
    result: dict[str, Any] = {"cases": {}}
    with contextlib.chdir(out_dir):
        fixture_hashes = {
            str(p): _sha256_bytes(p.read_bytes())
            for p in sorted(Path("data").glob("*.jsonl"))
        }
        result["fixture_sha256"] = fixture_hashes
        result["dtype_probe_bf16_snapshot"] = _dtype_probe()
        for name, cfg in case_configs().items():
            cfg_path = Path("configs") / f"{name}.json"
            cfg_path.parent.mkdir(exist_ok=True)
            cfg_path.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
            print(f"capture: {name}", flush=True)
            case: dict[str, Any] = {
                "initial": _initial_state(cfg_path),
                "first_batches": _first_batches(cfg_path),
            }
            _run_entrypoint(
                [
                    "--config",
                    str(cfg_path),
                    "--run_id",
                    name,
                    "--run-uid",
                    name,
                    "--output_dir",
                    str(out_root),
                    "--no-wandb",
                    "--device",
                    "cpu",
                ]
            )
            case["run"] = _collect_run(out_root, name)
            case["final"] = _final_state(cfg_path, out_root / "runs" / name)
            if name == "mix_lora_entropy_ramp_from_0":
                case["resume"] = _resume_comparison(out_root, cfg_path, name)
            result["cases"][name] = case
    capture_path = out_dir / "capture.json"
    capture_path.write_text(
        json.dumps(result, indent=1, sort_keys=True), encoding="utf-8"
    )
    print(f"wrote {capture_path}")
    return capture_path


def _diff(
    a: Any,
    b: Any,
    path: str,
    out: list[str],
    limit: int = 200,
    *,
    ignore: list[str] | None = None,
) -> tuple[int, int]:
    """Scan all differences, returning (total, ignored) with bounded messages.

    Ignore substrings match difference paths only, not descriptions or values.
    The limit caps stored, unignored messages; it never stops traversal/counting.
    Missing keys and list-length mismatches each count as one difference.
    """
    total = ignored = 0

    def record(diff_path: str, description: str) -> None:
        nonlocal total, ignored
        total += 1
        if any(tok in diff_path for tok in (ignore or ())):
            ignored += 1
        elif len(out) < limit:
            out.append(f"{diff_path}: {description}")

    def walk(a: Any, b: Any, path: str) -> None:
        if isinstance(a, dict) and isinstance(b, dict):
            for k in sorted(set(a) | set(b)):
                if k not in a:
                    record(f"{path}/{k}", "only in second")
                elif k not in b:
                    record(f"{path}/{k}", "only in first")
                else:
                    walk(a[k], b[k], f"{path}/{k}")
        elif isinstance(a, list) and isinstance(b, list):
            if len(a) != len(b):
                record(path, f"length {len(a)} != {len(b)}")
            for i, (x, y) in enumerate(zip(a, b)):
                walk(x, y, f"{path}[{i}]")
        elif a != b:
            record(path, f"{a!r} != {b!r}")

    walk(a, b, path)
    return total, ignored


def compare(first: Path, second: Path, ignore: list[str]) -> int:
    """Compare fully with path-only ignores; display at most 200 differences."""
    a = json.loads(first.read_text(encoding="utf-8"))
    b = json.loads(second.read_text(encoding="utf-8"))
    diffs: list[str] = []
    total, ignored = _diff(a, b, "", diffs, ignore=ignore)
    for d in diffs:
        print(d)
    unignored = total - ignored
    print(
        f"{total} total difference(s); {ignored} ignored by --ignore; "
        f"{unignored} unignored; {len(diffs)} shown; "
        f"{unignored - len(diffs)} not shown; "
        f"{len(a.get('cases', {}))} vs {len(b.get('cases', {}))} cases"
    )
    return 1 if unignored else 0


def fingerprint(config_path: Path, batches: int, with_model: bool) -> dict[str, Any]:
    """Hash what a real config would feed the trainer, without training.

    Loads the config's tokenizer and data (and, with ``with_model``, its model),
    so it needs the same access as a real run. Use it to check that two source
    trees, or two machines, start from the same stream and initial state.
    """
    out: dict[str, Any] = {
        "config": str(config_path),
        "first_batches": _first_batches(config_path, n=batches),
    }
    if with_model:
        out["initial"] = _initial_state(config_path)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    cap = sub.add_parser("capture", help="run all tiny cases into a fresh directory")
    cap.add_argument("--out-dir", type=Path, required=True)
    cmp_ = sub.add_parser("compare", help="exact diff of two capture.json files")
    cmp_.add_argument("first", type=Path)
    cmp_.add_argument("second", type=Path)
    cmp_.add_argument(
        "--ignore",
        action="append",
        default=[],
        help=(
            "substring of a difference path only, never its values, to exclude "
            "(repeatable; report its use; all differences are counted, "
            "at most 200 unignored differences are shown)"
        ),
    )
    fp = sub.add_parser(
        "fingerprint",
        help="hash the first training microbatches (and initial state) of a real config",
    )
    fp.add_argument("--config", type=Path, required=True)
    fp.add_argument("--batches", type=int, default=16)
    fp.add_argument(
        "--with-model",
        action="store_true",
        help="also load the model and hash initial trainables and optimizer groups",
    )
    args = parser.parse_args()
    if args.command == "capture":
        capture(args.out_dir)
    elif args.command == "fingerprint":
        result = fingerprint(args.config, args.batches, args.with_model)
        print(json.dumps(result, indent=1, sort_keys=True))
    else:
        raise SystemExit(compare(args.first, args.second, args.ignore))


if __name__ == "__main__":
    main()
