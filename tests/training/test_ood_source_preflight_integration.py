"""Integration tests for OOD path preflight and document-source preflight."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from unittest.mock import patch


from data.local_dataset_id_paths import resolve_local_dataset_path_for_dataset_id
from training.ood_preflight import (
    format_ood_preflight_failure_message,
    validate_ood_eval_preflight,
)
from training.run_config import RunConfig
from training.source_preflight import (
    format_source_preflight_failure_message,
    validate_document_source_preflight,
)


def test_resolve_local_dataset_path_roundtrip(tmp_path: Path) -> None:
    p = tmp_path / "a.jsonl"
    p.write_text("{}\n")
    abs_id = f"local_jsonl:{p}"
    resolved = resolve_local_dataset_path_for_dataset_id(abs_id)
    assert resolved is not None
    assert resolved.resolve() == p.resolve()


def test_validate_ood_eval_preflight_accepts_builtin_hf_ids() -> None:
    cfg = RunConfig(
        base_model_id="EleutherAI/pythia-14m",
        fine_tuning_dataset_id="openai/gsm8k",
        dataset_split_name_train="train",
        dataset_split_name_validation="validation",
        context_length_tokens=32,
        trainable_parameter_policy="mlp_w_down_only",
        adaptation_method="ff",
        ood_eval_datasets={
            "gsm8k": "openai/gsm8k",
            "wmt_cs_en": "wmt/wmt19:cs-en",
        },
    )
    cfg.validate()
    result = validate_ood_eval_preflight(cfg)
    assert result["passed"]
    assert result["stats"]["paths_ok"] == 2


def test_validate_ood_eval_preflight_rejects_empty_probe(tmp_path: Path) -> None:
    """An empty required local reference probe must fail up front."""
    train_jsonl = tmp_path / "train.jsonl"
    train_jsonl.write_text('{"text": "' + "word " * 40 + '"}\n', encoding="utf-8")
    empty = tmp_path / "ref_wiki.jsonl"
    empty.write_text("\n  \n", encoding="utf-8")
    cfg = RunConfig(
        base_model_id="EleutherAI/pythia-14m",
        fine_tuning_dataset_id=f"local_jsonl:{train_jsonl}",
        dataset_split_name_train="train",
        dataset_split_name_validation="train",
        context_length_tokens=32,
        trainable_parameter_policy="mlp_w_down_only",
        adaptation_method="ff",
        ood_eval_datasets={
            "ref_wiki": f"local_jsonl:{empty}",
            "ref_ok": f"local_jsonl:{train_jsonl}",
        },
    )
    cfg.validate()
    result = validate_ood_eval_preflight(cfg)
    assert not result["passed"]
    assert result["stats"] == {"categories_checked": 2, "paths_ok": 1}
    assert len(result["errors"]) == 1
    assert "ref_wiki" in result["errors"][0]
    assert "no records" in result["errors"][0]


def test_validate_ood_eval_preflight_missing_file(tmp_path: Path) -> None:
    missing = tmp_path / "nope.jsonl"
    train_jsonl = tmp_path / "train.jsonl"
    train_jsonl.write_text(
        '{"text": "' + "word " * 40 + '"}\n',
        encoding="utf-8",
    )
    cfg = RunConfig(
        base_model_id="EleutherAI/pythia-14m",
        fine_tuning_dataset_id=f"local_jsonl:{train_jsonl}",
        dataset_split_name_train="train",
        dataset_split_name_validation="train",
        context_length_tokens=32,
        trainable_parameter_policy="mlp_w_down_only",
        adaptation_method="ff",
        ood_eval_datasets={"reddit_high": f"local_jsonl:{missing}"},
    )
    cfg.validate()
    result = validate_ood_eval_preflight(cfg)
    assert not result["passed"]
    assert any("missing" in e.lower() for e in result["errors"])
    msg = format_ood_preflight_failure_message(result=result)
    assert "reddit_high" in msg or str(missing) in msg


def test_validate_document_source_preflight_invalid_jsonl(tmp_path: Path) -> None:
    bad = tmp_path / "bad.jsonl"
    bad.write_text('{"text": "truncated', encoding="utf-8")
    cfg = RunConfig(
        base_model_id="EleutherAI/pythia-14m",
        fine_tuning_dataset_id=f"local_jsonl:{bad}",
        dataset_split_name_train="train",
        dataset_split_name_validation="train",
        context_length_tokens=32,
        trainable_parameter_policy="mlp_w_down_only",
        adaptation_method="ff",
    )
    cfg.validate()
    result = validate_document_source_preflight(cfg, cache_dir=None, max_documents=5)
    assert not result["passed"]
    assert result["errors"]
    assert format_source_preflight_failure_message(result=result)


def test_validate_document_source_preflight_passes_local_text(tmp_path: Path) -> None:
    j = tmp_path / "ok.jsonl"
    j.write_text('{"text": "' + "hello " * 30 + '"}\n', encoding="utf-8")
    cfg = RunConfig(
        base_model_id="EleutherAI/pythia-14m",
        fine_tuning_dataset_id=f"local_jsonl:{j}",
        dataset_split_name_train="train",
        dataset_split_name_validation="train",
        context_length_tokens=32,
        trainable_parameter_policy="mlp_w_down_only",
        adaptation_method="ff",
    )
    cfg.validate()
    result = validate_document_source_preflight(cfg, max_documents=3)
    assert result["passed"], result.get("errors")
    assert result["stats"]["docs_yielded"] >= 1


def test_run_train_main_preflight_only_exits_cleanly(
    tmp_path: Path, tiny_tokenizer_dir: Path
) -> None:
    """CLI ``--preflight-only`` must not create run artifacts or load the model."""
    import scripts.training.run_train as run_train_mod

    jsonl_path = tmp_path / "train.jsonl"
    jsonl_path.write_text(
        '{"text": "' + "word " * 50 + '"}\n',
        encoding="utf-8",
    )
    cfg = RunConfig(
        base_model_id=str(tiny_tokenizer_dir),
        fine_tuning_dataset_id=f"local_jsonl:{jsonl_path}",
        dataset_split_name_train="train",
        dataset_split_name_validation="train",
        context_length_tokens=64,
        trainable_parameter_policy="mlp_w_down_only",
        adaptation_method="ff",
        pack_documents_into_blocks=True,
        batch_padding="dynamic",
        supervision_mode="full",
        micro_batch_size_sequences=1,
        gradient_accumulation_steps=1,
        max_tokens_to_train=200,
        max_optimizer_steps=2,
        learning_rate=1e-4,
        warmup_steps=0,
    )
    cfg.validate()
    cfg_path = tmp_path / "run.json"
    cfg_path.write_text(json.dumps(cfg.to_dict(), indent=2), encoding="utf-8")

    argv = [
        "run_train",
        "--config",
        str(cfg_path),
        "--preflight-only",
    ]
    with patch.object(sys, "argv", argv):
        run_train_mod.main()
