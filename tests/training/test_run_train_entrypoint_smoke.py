"""Offline smoke tests for scripts.training.run_train main() wiring."""

from __future__ import annotations

import hashlib
import json
import sys
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

# Project root (parent of tests/)
_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))
if str(_PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT / "src"))

from data.causal_lm_block_dataset import CausalLmBlockDataset  # noqa: E402
from data.document_packing import DocumentBlockBuilder  # noqa: E402
from data.document_source import DatasetDocumentSource  # noqa: E402
from model.trainable_parameter_policy import get_trainable_parameter_policy  # noqa: E402
from training.run_config import RunConfig  # noqa: E402

import scripts.training.run_train as run_train  # noqa: E402


class _InMemoryDocumentSource(DatasetDocumentSource):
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


def _preflight_ok() -> dict:
    return {
        "passed": True,
        "errors": [],
        "warnings": [],
        "stats": {
            "blocks_checked": 3,
            "blocks_with_supervised_tokens": 3,
            "total_supervised_tokens": 12,
            "empty_blocks": 0,
        },
    }


def _minimal_ff_config_dict(tmp_path: Path) -> dict:
    """Build minimal FF config with an offline ``local_jsonl:`` train stream for preflight."""
    jsonl_path = tmp_path / "smoke_train.jsonl"
    jsonl_path.write_text(
        '{"text": "ab"}\n{"text": "cd"}\n{"text": "ef"}\n',
        encoding="utf-8",
    )
    fine_tuning_dataset_id = f"local_jsonl:{jsonl_path.resolve().as_posix()}"
    return {
        "base_model_id": "test",
        "fine_tuning_dataset_id": fine_tuning_dataset_id,
        "dataset_split_name_train": "train",
        "dataset_split_name_validation": "validation",
        "context_length_tokens": 4,
        "trainable_parameter_policy": "mlp_w_down_only",
        "adaptation_method": "ff",
        "lora_rank": None,
        "lora_alpha": None,
        "lora_dropout": None,
        "micro_batch_size_sequences": 2,
        "gradient_accumulation_steps": 1,
        "max_tokens_to_train": 64,
        "eval_every_optimizer_steps": None,
        "checkpoint_every_optimizer_steps": None,
        "random_seed": 0,
    }


def test_run_train_main_success_writes_new_layout_and_status(
    tiny_neox_model,
    fake_tokenizer_for_neox,
    tmp_path: Path,
) -> None:
    """Entry point runs without HF download; artifacts and index reflect success."""
    cfg_path = tmp_path / "cfg.json"
    cfg_path.write_text(json.dumps(_minimal_ff_config_dict(tmp_path)))

    source = _InMemoryDocumentSource(["ab", "cd", "ef"])
    builder = DocumentBlockBuilder(
        tokenizer=fake_tokenizer_for_neox,
        context_length_tokens=4,
        append_eos_to_each_document=True,
        pack_documents_into_blocks=False,
    )
    train_ds = CausalLmBlockDataset(source, builder, split_name="train")

    def fake_build_model(config: RunConfig, **kwargs):
        del kwargs
        from transformers import GPTNeoXForCausalLM

        m = GPTNeoXForCausalLM(tiny_neox_model.config)
        m.load_state_dict(tiny_neox_model.state_dict())
        policy = get_trainable_parameter_policy(config.trainable_parameter_policy)
        policy.apply_to_model(m)
        return m

    out_root = tmp_path / "artifacts" / "training"
    argv = [
        "run_train.py",
        "--config",
        str(cfg_path),
        "--run_id",
        "smoke_run",
        "--run-uid",
        "fixed_uid_smoke",
        "--output_dir",
        str(out_root),
        "--no-wandb",
        "--device",
        "cpu",
    ]

    with (
        patch.object(
            run_train, "create_tokenizer", return_value=fake_tokenizer_for_neox
        ),
        patch.object(run_train, "build_model_for_run", side_effect=fake_build_model),
        patch.object(run_train, "create_block_dataset_for_run", return_value=train_ds),
        patch.object(
            run_train,
            "validate_training_data_preflight",
            return_value=_preflight_ok(),
        ),
        patch.object(
            run_train,
            "get_or_compute_epoch_token_budget",
            return_value=(128, False, "unit-test-key"),
        ),
        patch.object(run_train, "_try_run_git", return_value="deadbeef"),
        patch.object(sys, "argv", argv),
    ):
        run_train.main()

    run_dir = out_root / "runs" / "fixed_uid_smoke"
    assert (run_dir / "meta" / "run.json").exists()
    assert (run_dir / "config" / "resolved.json").exists()
    assert (run_dir / "metrics" / "train.jsonl").exists()
    meta = json.loads((run_dir / "meta" / "run.json").read_text())
    assert meta.get("status") == "success"

    idx = out_root / "index" / "by_pretty_name" / "smoke_run.json"
    assert idx.exists()
    idx_data = json.loads(idx.read_text())
    assert idx_data.get("status") == "success"

    # Input identity: what was loaded, not just what the config named.
    inputs = json.loads((run_dir / "meta" / "inputs.json").read_text())
    assert inputs["base_model_id"] == "test"
    assert inputs["base_model_commit_hash"] is None  # locally constructed model
    assert inputs["trainable_parameter_dtypes"] == ["torch.float32"]
    train_file = tmp_path / "smoke_train.jsonl"
    recorded = inputs["local_inputs"]["fine_tuning_dataset_id"]
    assert recorded["path"] == str(train_file.resolve())
    assert recorded["sha256"] == hashlib.sha256(train_file.read_bytes()).hexdigest()
    assert inputs["package_versions"]["torch"]
    assert inputs["base_model_requested_revision"] is None
    assert inputs["tokenizer_revision_status"] == "unresolved"
    assert inputs["hub_datasets"] == []
    assert inputs["optimizer_groups"]


def test_run_train_main_marks_failed_on_exception(
    tiny_neox_model,
    fake_tokenizer_for_neox,
    tmp_path: Path,
) -> None:
    """On failure during training, meta and index are set to failed."""
    cfg_path = tmp_path / "cfg.json"
    cfg_path.write_text(json.dumps(_minimal_ff_config_dict(tmp_path)))

    source = _InMemoryDocumentSource(["ab", "cd", "ef"])
    builder = DocumentBlockBuilder(
        tokenizer=fake_tokenizer_for_neox,
        context_length_tokens=4,
        append_eos_to_each_document=True,
        pack_documents_into_blocks=False,
    )
    train_ds = CausalLmBlockDataset(source, builder, split_name="train")

    def fake_build_model(config: RunConfig, **kwargs):
        del kwargs
        from transformers import GPTNeoXForCausalLM

        m = GPTNeoXForCausalLM(tiny_neox_model.config)
        m.load_state_dict(tiny_neox_model.state_dict())
        policy = get_trainable_parameter_policy(config.trainable_parameter_policy)
        policy.apply_to_model(m)
        return m

    out_root = tmp_path / "artifacts" / "training_fail"
    argv = [
        "run_train.py",
        "--config",
        str(cfg_path),
        "--run_id",
        "fail_run",
        "--run-uid",
        "fixed_uid_fail",
        "--output_dir",
        str(out_root),
        "--no-wandb",
        "--device",
        "cpu",
    ]

    with (
        patch.object(
            run_train, "create_tokenizer", return_value=fake_tokenizer_for_neox
        ),
        patch.object(run_train, "build_model_for_run", side_effect=fake_build_model),
        patch.object(run_train, "create_block_dataset_for_run", return_value=train_ds),
        patch.object(
            run_train,
            "validate_training_data_preflight",
            return_value=_preflight_ok(),
        ),
        patch.object(
            run_train,
            "get_or_compute_epoch_token_budget",
            return_value=(128, False, "unit-test-key"),
        ),
        patch.object(run_train, "_try_run_git", return_value="deadbeef"),
        patch.object(
            run_train.CausalLmTrainer,
            "train",
            side_effect=RuntimeError("intentional failure for test"),
        ),
        patch.object(sys, "argv", argv),
    ):
        with pytest.raises(RuntimeError, match="intentional failure"):
            run_train.main()

    run_dir = out_root / "runs" / "fixed_uid_fail"
    meta = json.loads((run_dir / "meta" / "run.json").read_text())
    assert meta.get("status") == "failed"
    idx = out_root / "index" / "by_pretty_name" / "fail_run.json"
    assert json.loads(idx.read_text()).get("status") == "failed"


def test_run_train_main_marks_failed_on_early_setup_exception(
    tiny_neox_model,
    fake_tokenizer_for_neox,
    tmp_path: Path,
) -> None:
    """Early setup failures, such as model.to(device), must mark the run failed."""
    cfg_path = tmp_path / "cfg.json"
    cfg_path.write_text(json.dumps(_minimal_ff_config_dict(tmp_path)))

    def fake_build_model(config: RunConfig, **kwargs):
        del config, kwargs
        from transformers import GPTNeoXForCausalLM

        return GPTNeoXForCausalLM(tiny_neox_model.config)

    out_root = tmp_path / "artifacts" / "training_setup_fail"
    argv = [
        "run_train.py",
        "--config",
        str(cfg_path),
        "--run_id",
        "setup_fail_run",
        "--run-uid",
        "fixed_uid_setup_fail",
        "--output_dir",
        str(out_root),
        "--no-wandb",
        "--device",
        "cpu",
    ]

    with (
        patch.object(
            run_train, "create_tokenizer", return_value=fake_tokenizer_for_neox
        ),
        patch.object(run_train, "build_model_for_run", side_effect=fake_build_model),
        patch.object(
            run_train.torch.nn.Module,
            "to",
            side_effect=RuntimeError("device move failed"),
        ),
        patch.object(run_train, "_try_run_git", return_value="deadbeef"),
        patch.object(sys, "argv", argv),
    ):
        with pytest.raises(RuntimeError, match="device move failed"):
            run_train.main()

    run_dir = out_root / "runs" / "fixed_uid_setup_fail"
    meta = json.loads((run_dir / "meta" / "run.json").read_text())
    assert meta.get("status") == "failed"
    idx = out_root / "index" / "by_pretty_name" / "setup_fail_run.json"
    assert json.loads(idx.read_text()).get("status") == "failed"


def test_inherited_wandb_credentials_do_not_enable_external_logging(
    tiny_neox_model,
    fake_tokenizer_for_neox,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A WANDB_API_KEY in the environment must not upload without ``--wandb``.

    The default path must not import ``wandb`` at all. An importable stand-in
    is placed on the path so that any import would show up in ``sys.modules``
    whether or not the optional package is installed.
    """
    monkeypatch.setenv("WANDB_API_KEY", "inherited-secret")
    stand_in = tmp_path / "optional_packages" / "wandb"
    stand_in.mkdir(parents=True)
    (stand_in / "__init__.py").write_text("")
    monkeypatch.syspath_prepend(str(stand_in.parent))
    monkeypatch.delitem(sys.modules, "wandb", raising=False)
    cfg_path = tmp_path / "cfg.json"
    cfg_path.write_text(json.dumps(_minimal_ff_config_dict(tmp_path)))
    builder = DocumentBlockBuilder(
        tokenizer=fake_tokenizer_for_neox,
        context_length_tokens=4,
        append_eos_to_each_document=True,
        pack_documents_into_blocks=False,
    )
    train_ds = CausalLmBlockDataset(
        _InMemoryDocumentSource(["ab", "cd", "ef"]), builder, split_name="train"
    )

    def fake_build_model(config: RunConfig, **kwargs):
        del kwargs
        from transformers import GPTNeoXForCausalLM

        m = GPTNeoXForCausalLM(tiny_neox_model.config)
        m.load_state_dict(tiny_neox_model.state_dict())
        get_trainable_parameter_policy(
            config.trainable_parameter_policy
        ).apply_to_model(m)
        return m

    def fail_if_constructed(*args, **kwargs):
        raise AssertionError("external logging was enabled without --wandb")

    out_root = tmp_path / "artifacts" / "training"
    argv = [
        "run_train.py",
        "--config",
        str(cfg_path),
        "--run-uid",
        "no_wandb_by_default",
        "--output_dir",
        str(out_root),
        "--device",
        "cpu",
    ]
    with (
        patch.object(
            run_train, "create_tokenizer", return_value=fake_tokenizer_for_neox
        ),
        patch.object(run_train, "build_model_for_run", side_effect=fake_build_model),
        patch.object(run_train, "create_block_dataset_for_run", return_value=train_ds),
        patch.object(
            run_train,
            "validate_training_data_preflight",
            return_value=_preflight_ok(),
        ),
        patch.object(
            run_train,
            "get_or_compute_epoch_token_budget",
            return_value=(128, False, "unit-test-key"),
        ),
        patch.object(run_train, "_try_run_git", return_value="deadbeef"),
        patch.object(run_train, "resolve_wandb_run_spec", fail_if_constructed),
        patch.object(run_train, "WandbMetricsLogger", fail_if_constructed),
        patch.object(sys, "argv", argv),
    ):
        run_train.main()

    meta = json.loads(
        (out_root / "runs" / "no_wandb_by_default" / "meta" / "run.json").read_text()
    )
    assert meta.get("status") == "success"
    assert "wandb" not in sys.modules


@pytest.mark.parametrize("phase", ["ood_eval_preflight", "document_source_preflight"])
def test_preflight_system_exit_records_failure(tmp_path, monkeypatch, phase):
    payload = _minimal_ff_config_dict(tmp_path)
    if phase == "ood_eval_preflight":
        probe = tmp_path / "empty.jsonl"
        probe.write_text("\n  \n")
        payload["ood_eval_datasets"] = {"ref_wiki": f"local_jsonl:{probe}"}
    else:
        (tmp_path / "smoke_train.jsonl").write_text("not valid JSON\n")
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps(payload))
    output = tmp_path / "output"
    monkeypatch.setattr(run_train, "create_tokenizer", lambda _: object())
    monkeypatch.setattr(run_train, "_try_run_git", lambda *args: "test-source")
    monkeypatch.setattr(
        run_train,
        "build_model_for_run",
        lambda *args, **kwargs: pytest.fail("preflight must reject before model load"),
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_train.py",
            "--config",
            str(config_path),
            "--output_dir",
            str(output),
            "--run_id",
            "rejected",
            "--run-uid",
            "rejected",
            "--device",
            "cpu",
            "--no-wandb",
        ],
    )
    with pytest.raises(SystemExit):
        run_train.main()
    run_dir = output / "runs" / "rejected"
    assert json.loads((run_dir / "meta/run.json").read_text())["status"] == "failed"
    index = output / "index/by_pretty_name/rejected.json"
    assert json.loads(index.read_text())["status"] == "failed"
    failure = json.loads((run_dir / "meta/failure.json").read_text())
    assert failure["error_type"] == "SystemExit"
    assert failure["phase"] == phase
    assert (run_dir / "logs/traceback.txt").is_file()


@pytest.mark.parametrize("mode", ["auto", "required"])
@pytest.mark.parametrize("selector", ["--run-uid", "--resume-from-run-uid"])
def test_incompatible_resume_rejects_before_artifact_writes(
    tmp_path, monkeypatch, mode, selector
):
    payload = _minimal_ff_config_dict(tmp_path)
    original = RunConfig.from_dict(payload)
    paths = run_train.RunPaths(tmp_path / "output", "retained", "original")
    paths.mkdirs()
    (paths.config_dir / "input.json").write_text(json.dumps(payload))
    (paths.config_dir / "resolved.json").write_text(json.dumps(original.to_dict()))
    (paths.meta_dir / "run.json").write_text('{"status": "success"}\n')
    before = {p: p.read_bytes() for p in paths.run_dir.rglob("*") if p.is_file()}
    incoming = tmp_path / "incoming.json"
    incoming.write_text(json.dumps({**payload, "weight_decay": 0.2}))
    monkeypatch.setattr(
        run_train,
        "load_resume_bundle_for_run_dir",
        lambda *args, **kwargs: pytest.fail(
            "check compatibility before checkpoint load"
        ),
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_train.py",
            "--config",
            str(incoming),
            "--output_dir",
            str(paths.output_root),
            "--resume-mode",
            mode,
            selector,
            "retained",
            "--device",
            "cpu",
            "--no-wandb",
        ],
    )
    with pytest.raises(SystemExit, match="mismatch weight_decay"):
        run_train.main()
    assert {
        p: p.read_bytes() for p in paths.run_dir.rglob("*") if p.is_file()
    } == before
    assert not (paths.output_root / "index").exists()


def test_resume_metadata_preserves_originals_and_records_each_request(
    tmp_path, monkeypatch
):
    payload = _minimal_ff_config_dict(tmp_path)
    config = RunConfig.from_dict(payload)
    paths = run_train.RunPaths(tmp_path / "output", "retained", "original")
    paths.mkdirs()
    (paths.meta_dir / "run.json").write_text(
        '{"status":"preempted","resume_count":0,"created_at":"2026-01-01"}'
    )
    legacy = {**config.to_dict(), "dpo_beta": 0.1}
    (paths.config_dir / "input.json").write_text(json.dumps(legacy, indent=1))
    (paths.config_dir / "resolved.json").write_text(json.dumps(legacy, indent=2))
    original = {
        name: (paths.config_dir / name).read_bytes()
        for name in ("input.json", "resolved.json")
    }
    incoming = tmp_path / "incoming.json"
    config.checkpoint_every_optimizer_steps = 25
    incoming.write_text(json.dumps(config.to_dict()))
    monkeypatch.setattr(run_train, "_try_run_git", lambda *args: "test-source")
    for count in (1, 2):
        run_train._write_run_metadata(
            paths, config, incoming, is_resume=True, resume_increment=True
        )
        attempt = paths.config_dir / "resume" / f"{count:06d}"
        assert (attempt / "input.json").read_bytes() == incoming.read_bytes()
        assert json.loads((attempt / "resolved.json").read_text()) == config.to_dict()
        assert (
            json.loads((paths.meta_dir / "run.json").read_text())["resume_count"]
            == count
        )
    assert {
        name: (paths.config_dir / name).read_bytes() for name in original
    } == original


def test_resume_keeps_original_source_and_environment_records(tmp_path, monkeypatch):
    """A resume records its own source beside the attempt, not over the original."""
    payload = _minimal_ff_config_dict(tmp_path)
    config = RunConfig.from_dict(payload)
    paths = run_train.RunPaths(tmp_path / "output", "retained", "original")
    paths.mkdirs()
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps(config.to_dict()))
    monkeypatch.setattr(run_train, "_try_run_git", lambda *args: "original-source")
    run_train._write_run_metadata(paths, config, config_path)
    original = {
        name: (paths.meta_dir / name).read_bytes() for name in ("git.json", "env.json")
    }
    assert json.loads(original["git.json"])["commit"] == "original-source"

    monkeypatch.setattr(run_train, "_try_run_git", lambda *args: "later-source")
    for count in (1, 2):
        run_train._write_run_metadata(
            paths, config, config_path, is_resume=True, resume_increment=True
        )
        attempt = paths.meta_dir / "resume" / f"{count:06d}"
        assert (
            json.loads((attempt / "git.json").read_text())["commit"] == "later-source"
        )
        assert json.loads((attempt / "env.json").read_text())["python_version"]
    assert {name: (paths.meta_dir / name).read_bytes() for name in original} == original


@pytest.mark.parametrize("mode", ["off", "auto", "required"])
def test_existing_uid_never_falls_back_to_overwriting_a_run(
    tmp_path, monkeypatch, mode
):
    payload = _minimal_ff_config_dict(tmp_path)
    config = RunConfig.from_dict(payload)
    paths = run_train.RunPaths(tmp_path / "output", "retained", "original")
    paths.mkdirs()
    config_path = paths.config_dir / "resolved.json"
    config_path.write_text(json.dumps(config.to_dict()))
    meta_path = paths.meta_dir / "run.json"
    meta_path.write_text('{"status":"preempted"}')
    (paths.meta_dir / "checkpoint_archive.json").write_text(
        json.dumps(
            {
                "version": 1,
                "checkpoints": [
                    {
                        "checkpoint_name": "000020",
                        "remote_path": "unused/runs/retained/checkpoints/step/000020",
                    }
                ],
            }
        )
    )
    before = {p: p.read_bytes() for p in paths.run_dir.rglob("*") if p.is_file()}

    monkeypatch.setenv("HF_CHECKPOINT_REPO_ID", "test/unused-checkpoints")
    monkeypatch.setenv("HF_CHECKPOINT_KEEP_LOCAL", "0")
    monkeypatch.setenv("HF_CHECKPOINT_ARCHIVE_ROOT", "unused")

    from huggingface_hub import HfApi

    def forbid_checkpoint_network(*args, **kwargs):
        pytest.fail("resume must not try to restore a remote-only checkpoint")

    monkeypatch.setattr(HfApi, "list_repo_files", forbid_checkpoint_network)
    monkeypatch.setattr(
        run_train,
        "create_tokenizer",
        lambda *args: pytest.fail("must refuse before starting a fresh run"),
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_train.py",
            "--config",
            str(config_path),
            "--output_dir",
            str(paths.output_root),
            "--run-uid",
            "retained",
            "--resume-mode",
            mode,
            "--no-wandb",
            "--device",
            "cpu",
        ],
    )
    message = (
        "already has artifacts"
        if mode == "off"
        else "Resume failed: No local step checkpoints"
    )
    with pytest.raises(SystemExit, match=message):
        run_train.main()
    assert {
        p: p.read_bytes() for p in paths.run_dir.rglob("*") if p.is_file()
    } == before


@pytest.mark.parametrize("leftover", ["metrics/train.jsonl", "checkpoints/step/000002"])
def test_fresh_run_refuses_a_directory_that_holds_run_outputs(
    tmp_path, monkeypatch, leftover
):
    """A new run must not write into a directory that holds metrics or checkpoints."""
    payload = _minimal_ff_config_dict(tmp_path)
    config_path = tmp_path / "fresh.json"
    config_path.write_text(json.dumps(payload))
    paths = run_train.RunPaths(tmp_path / "output", "retained", "fresh")
    target = paths.run_dir / leftover
    if leftover.startswith("checkpoints"):
        target.mkdir(parents=True)
        (target / "meta.json").write_text('{"step": 2}')
    else:
        target.parent.mkdir(parents=True)
        target.write_text('{"step": 1}\n')
    before = {p: p.read_bytes() for p in paths.run_dir.rglob("*") if p.is_file()}
    monkeypatch.setattr(
        run_train,
        "create_tokenizer",
        lambda *args, **kwargs: pytest.fail("must refuse before starting a fresh run"),
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_train.py",
            "--config",
            str(config_path),
            "--output_dir",
            str(paths.output_root),
            "--run-uid",
            "retained",
            "--no-wandb",
            "--device",
            "cpu",
        ],
    )
    with pytest.raises(SystemExit, match="already has artifacts"):
        run_train.main()
    assert {
        p: p.read_bytes() for p in paths.run_dir.rglob("*") if p.is_file()
    } == before
    assert not (paths.output_root / "index").exists()


def test_one_epoch_resume_reuses_original_derived_budget(
    tmp_path, monkeypatch, tiny_neox_model, fake_tokenizer_for_neox
):
    payload = _minimal_ff_config_dict(tmp_path)
    payload.update(
        max_tokens_to_train=0,
        max_optimizer_steps=1,
        checkpoint_every_optimizer_steps=1,
    )
    config_path = tmp_path / "one_epoch.json"
    config_path.write_text(json.dumps(payload))
    builder = DocumentBlockBuilder(
        tokenizer=fake_tokenizer_for_neox,
        context_length_tokens=4,
        append_eos_to_each_document=True,
        pack_documents_into_blocks=False,
    )
    dataset = CausalLmBlockDataset(
        _InMemoryDocumentSource(["ab", "cd", "ef"]), builder, split_name="train"
    )

    def build_model(config, **kwargs):
        from transformers import GPTNeoXForCausalLM

        model = GPTNeoXForCausalLM(tiny_neox_model.config)
        model.load_state_dict(tiny_neox_model.state_dict())
        get_trainable_parameter_policy(
            config.trainable_parameter_policy
        ).apply_to_model(model)
        return model

    monkeypatch.setattr(
        run_train, "create_tokenizer", lambda _: fake_tokenizer_for_neox
    )
    monkeypatch.setattr(run_train, "build_model_for_run", build_model)
    monkeypatch.setattr(
        run_train, "create_block_dataset_for_run", lambda *args, **kwargs: dataset
    )
    monkeypatch.setattr(
        run_train, "validate_training_data_preflight", lambda *args: _preflight_ok()
    )
    monkeypatch.setattr(run_train, "_try_run_git", lambda *args: "test-source")
    output = tmp_path / "output"
    argv = [
        "run_train.py",
        "--config",
        str(config_path),
        "--output_dir",
        str(output),
        "--run_id",
        "one_epoch",
        "--run-uid",
        "one_epoch",
        "--train-one-epoch",
        "--device",
        "cpu",
        "--no-wandb",
    ]
    with patch.object(
        run_train,
        "get_or_compute_epoch_token_budget",
        return_value=(128, False, "test-key"),
    ) as budget:
        monkeypatch.setattr(sys, "argv", argv)
        run_train.main()
        run_dir = output / "runs/one_epoch"
        original = {
            name: (run_dir / "config" / name).read_bytes()
            for name in ("input.json", "resolved.json")
        }
        assert json.loads(original["input.json"])["max_tokens_to_train"] == 0
        assert json.loads(original["resolved.json"])["max_tokens_to_train"] == 128

        original_inputs = (run_dir / "meta/inputs.json").read_bytes()
        monkeypatch.setattr(sys, "argv", [*argv, "--resume-mode", "required"])
        run_train.main()
        assert (run_dir / "meta/inputs.json").read_bytes() == original_inputs
        resume_inputs = json.loads(
            (run_dir / "meta/resume/000001/inputs.json").read_text()
        )
        assert resume_inputs["base_model_id"] == "test"
        assert not (run_dir / "meta/inputs_resume.json").exists()
        assert budget.call_count == 1  # never recount a cursor-truncated stream

    assert {
        name: (run_dir / "config" / name).read_bytes() for name in original
    } == original
    attempt = run_dir / "config/resume/000001"
    assert json.loads((attempt / "input.json").read_text())["max_tokens_to_train"] == 0
    assert (
        json.loads((attempt / "resolved.json").read_text())["max_tokens_to_train"]
        == 128
    )
    meta = json.loads((run_dir / "meta/run.json").read_text())
    assert meta["status"] == "success" and meta["resume_count"] == 1


def test_resume_after_crash_between_checkpoints_replays_from_last_checkpoint(
    tmp_path, monkeypatch, tiny_neox_model, fake_tokenizer_for_neox
):
    """A run that dies between periodic checkpoints resumes from the newest one.

    Metrics are logged every optimizer step, so when the run dies its log
    already holds a step after the newest checkpoint. Resume must accept that
    state, train the lost step again and finish the run.
    """
    from training.run_artifact_writer import RunArtifactWriter

    payload = _minimal_ff_config_dict(tmp_path)
    payload.update(max_optimizer_steps=4, checkpoint_every_optimizer_steps=2)
    config_path = tmp_path / "crash.json"
    config_path.write_text(json.dumps(payload))
    builder = DocumentBlockBuilder(
        tokenizer=fake_tokenizer_for_neox,
        context_length_tokens=4,
        append_eos_to_each_document=True,
        pack_documents_into_blocks=False,
    )
    dataset = CausalLmBlockDataset(
        _InMemoryDocumentSource(["ab", "cd", "ef"]), builder, split_name="train"
    )

    def build_model(config, **kwargs):
        from transformers import GPTNeoXForCausalLM

        model = GPTNeoXForCausalLM(tiny_neox_model.config)
        model.load_state_dict(tiny_neox_model.state_dict())
        get_trainable_parameter_policy(
            config.trainable_parameter_policy
        ).apply_to_model(model)
        return model

    monkeypatch.setattr(
        run_train, "create_tokenizer", lambda _: fake_tokenizer_for_neox
    )
    monkeypatch.setattr(run_train, "build_model_for_run", build_model)
    monkeypatch.setattr(
        run_train, "create_block_dataset_for_run", lambda *args, **kwargs: dataset
    )
    monkeypatch.setattr(
        run_train, "validate_training_data_preflight", lambda *args: _preflight_ok()
    )
    monkeypatch.setattr(run_train, "_try_run_git", lambda *args: "test-source")
    output = tmp_path / "output"
    argv = [
        "run_train.py",
        "--config",
        str(config_path),
        "--output_dir",
        str(output),
        "--run_id",
        "crash",
        "--run-uid",
        "crash",
        "--device",
        "cpu",
        "--no-wandb",
    ]
    run_dir = output / "runs/crash"

    def train_rows() -> list[dict]:
        lines = (run_dir / "metrics/train.jsonl").read_text().splitlines()
        rows = [json.loads(line) for line in lines if line.strip()]
        return [row for row in rows if "train_loss_raw" in row and "lr" in row]

    def checkpoint_steps() -> list[str]:
        return sorted(p.name for p in (run_dir / "checkpoints/step").iterdir())

    append_metrics = RunArtifactWriter.append_metrics

    def die_after_logging_step_three(self, record):
        append_metrics(self, record)
        if record.get("step") == 3 and "train_loss_raw" in record:
            raise RuntimeError("simulated kill after step 3")

    with monkeypatch.context() as crash:
        crash.setattr(RunArtifactWriter, "append_metrics", die_after_logging_step_three)
        crash.setattr(sys, "argv", argv)
        with pytest.raises(RuntimeError, match="simulated kill"):
            run_train.main()

    assert json.loads((run_dir / "meta/run.json").read_text())["status"] == "failed"
    assert checkpoint_steps() == ["000002"]
    assert [row["step"] for row in train_rows()] == [1, 2, 3]

    monkeypatch.setattr(sys, "argv", [*argv, "--resume-mode", "required"])
    run_train.main()

    meta = json.loads((run_dir / "meta/run.json").read_text())
    assert meta["status"] == "success" and meta["resume_count"] == 1
    assert checkpoint_steps() == ["000002", "000004"]
    rows = train_rows()
    # Step 3 is trained again after the step-2 checkpoint, then the run finishes.
    assert [row["step"] for row in rows] == [1, 2, 3, 3, 4]
    # The restored state reproduces the lost step on this CPU fixture.
    for key in ("tokens_seen", "train_loss_raw", "train_loss_ema"):
        assert rows[3][key] == rows[2][key]


@pytest.mark.parametrize("original_budget", [0, 128])
def test_one_epoch_flag_cannot_introduce_or_reinterpret_a_budget(
    tmp_path, monkeypatch, original_budget
):
    payload = _minimal_ff_config_dict(tmp_path)
    payload.update(max_tokens_to_train=original_budget, max_optimizer_steps=1)
    paths = run_train.RunPaths(tmp_path / "output", "retained", "original")
    paths.mkdirs()
    (paths.config_dir / "input.json").write_text(json.dumps(payload))
    (paths.config_dir / "resolved.json").write_text(
        json.dumps(RunConfig.from_dict(payload).to_dict())
    )
    (paths.meta_dir / "run.json").write_text('{"status":"preempted"}')
    before = {p: p.read_bytes() for p in paths.run_dir.rglob("*") if p.is_file()}
    incoming = tmp_path / "incoming.json"
    incoming.write_text(json.dumps({**payload, "max_tokens_to_train": 0}))
    monkeypatch.setattr(
        run_train,
        "load_resume_bundle_for_run_dir",
        lambda *args, **kwargs: pytest.fail("must reject first"),
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_train.py",
            "--config",
            str(incoming),
            "--output_dir",
            str(paths.output_root),
            "--run-uid",
            "retained",
            "--resume-mode",
            "required",
            "--train-one-epoch",
            "--no-wandb",
        ],
    )
    with pytest.raises(SystemExit, match="Cannot derive a new one-epoch budget"):
        run_train.main()
    assert {
        p: p.read_bytes() for p in paths.run_dir.rglob("*") if p.is_file()
    } == before


class _ReachedFreshRun(Exception):
    pass


def _retained_one_epoch_attempt(tmp_path, monkeypatch):
    """A run directory left by an attempt that asked for a one-epoch budget."""
    payload = _minimal_ff_config_dict(tmp_path)
    payload.update(max_tokens_to_train=0, max_optimizer_steps=1)
    paths = run_train.RunPaths(tmp_path / "output", "retained", "original")
    paths.mkdirs()
    (paths.config_dir / "input.json").write_text(json.dumps(payload))
    (paths.config_dir / "resolved.json").write_text(
        json.dumps(RunConfig.from_dict(payload).to_dict())
    )
    (paths.meta_dir / "run.json").write_text('{"status":"failed"}')
    incoming = tmp_path / "incoming.json"
    incoming.write_text(json.dumps(payload))
    monkeypatch.setattr(
        run_train, "resolve_run_dir_from_index", lambda *args, **kwargs: paths.run_dir
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_train.py",
            "--config",
            str(incoming),
            "--output_dir",
            str(paths.output_root),
            "--resume-mode",
            "auto",
            "--train-one-epoch",
            "--no-wandb",
        ],
    )
    return paths


def test_automatic_resume_with_one_epoch_flag_starts_fresh_without_a_checkpoint(
    tmp_path, monkeypatch
):
    """An attempt that died during setup must not block the same command."""
    paths = _retained_one_epoch_attempt(tmp_path, monkeypatch)

    def no_checkpoint(*args, **kwargs):
        raise run_train.NoLocalResumeCheckpoint(f"no checkpoint in {paths.run_dir}")

    def reached_fresh_run():
        raise _ReachedFreshRun

    monkeypatch.setattr(run_train, "load_resume_bundle_for_run_dir", no_checkpoint)
    monkeypatch.setattr(run_train, "generate_run_uid", reached_fresh_run)

    with pytest.raises(_ReachedFreshRun):
        run_train.main()


def test_automatic_resume_with_one_epoch_flag_still_rejects_a_real_checkpoint(
    tmp_path, monkeypatch
):
    paths = _retained_one_epoch_attempt(tmp_path, monkeypatch)
    before = {p: p.read_bytes() for p in paths.run_dir.rglob("*") if p.is_file()}
    monkeypatch.setattr(
        run_train,
        "load_resume_bundle_for_run_dir",
        lambda *args, **kwargs: SimpleNamespace(step=1),
    )
    monkeypatch.setattr(
        run_train, "reject_later_checkpoints", lambda *args, **kwargs: None
    )

    with pytest.raises(SystemExit, match="Cannot derive a new one-epoch budget"):
        run_train.main()
    assert {
        p: p.read_bytes() for p in paths.run_dir.rglob("*") if p.is_file()
    } == before


@pytest.mark.parametrize(
    "settings",
    [
        {"max_tokens_to_train": 0},
        {
            "max_tokens_to_train": 0,
            "max_epochs": 1,
            "epoch_boundary_behavior": "count_and_stop",
            "fine_tuning_dataset_id": "mix:openai/gsm8k|wmt/wmt19:cs-en",
        },
    ],
    ids=["no_budget", "epoch_limit_on_an_endless_mixture"],
)
def test_config_without_a_reachable_stop_is_rejected_before_writes(
    tmp_path, monkeypatch, settings
):
    """Without a budget the trainer recycles its data and never returns."""
    payload = {**_minimal_ff_config_dict(tmp_path), **settings}
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps(payload))
    output = tmp_path / "output"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_train.py",
            "--config",
            str(config_path),
            "--output_dir",
            str(output),
            "--no-wandb",
        ],
    )

    with pytest.raises(SystemExit, match="no reachable stopping criterion"):
        run_train.main()
    assert not output.exists()


@pytest.mark.parametrize("cached_files_exist", [False, True])
def test_input_identity_observes_tokenizer_files_for_an_immutable_pin(
    tmp_path, monkeypatch, tiny_neox_model, fake_tokenizer_for_neox, cached_files_exist
) -> None:
    repo_id = "org/model"
    revision = "a" * 40
    config = RunConfig.from_dict(
        {
            **_minimal_ff_config_dict(tmp_path),
            "base_model_id": repo_id,
            "base_model_revision": revision,
        }
    )
    snapshot = tmp_path / "models--org--model" / "snapshots" / revision
    snapshot.mkdir(parents=True)

    def read_cache(repo, name, *, revision):
        assert (repo, revision) == (repo_id, config.base_model_revision)
        path = snapshot / name
        if cached_files_exist:
            path.write_text("{}")
            return str(path)
        return None

    monkeypatch.setattr("huggingface_hub.try_to_load_from_cache", read_cache)
    identity = run_train._input_identity(
        config, tiny_neox_model, fake_tokenizer_for_neox
    )
    assert identity["tokenizer_requested_revision"] == revision
    assert identity["tokenizer_commit_hash"] == (
        revision if cached_files_exist else None
    )
    assert identity["tokenizer_revision_status"] == (
        "resolved" if cached_files_exist else "unresolved"
    )
