"""Objective comparisons must seed model/adapter construction, not only the loop."""

from __future__ import annotations

import json
from pathlib import Path
import random
import sys

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.training import run_train  # noqa: E402


def test_entrypoint_pairs_initialization_across_objectives(
    fake_tokenizer_for_neox, monkeypatch, tmp_path
):
    class InitializationCaptured(RuntimeError):
        pass

    captured = []

    def capture_model_initialization(config, **kwargs):
        captured.append((torch.rand(8), np.random.random(8), random.random()))
        raise InitializationCaptured("stop before training")

    monkeypatch.setattr(
        run_train, "create_tokenizer", lambda *_: fake_tokenizer_for_neox
    )
    monkeypatch.setattr(run_train, "build_model_for_run", capture_model_initialization)
    monkeypatch.setattr(run_train, "_try_run_git", lambda *_: "test")
    cases = [
        (7, "none", 0.0),
        (7, "entropy", 0.1),
        (7, "entropy", 10.0),
        (9, "entropy", 0.1),
    ]
    for index, (seed, mode, weight) in enumerate(cases):
        torch.manual_seed(100 + index)
        np.random.seed(100 + index)
        random.seed(100 + index)
        config = {
            "base_model_id": "test",
            "fine_tuning_dataset_id": "local_jsonl:test",
            "dataset_split_name_train": "train",
            "dataset_split_name_validation": "validation",
            "context_length_tokens": 4,
            "trainable_parameter_policy": "mlp_w_down_only",
            "adaptation_method": "lora",
            "lora_rank": 4,
            "lora_alpha": 8.0,
            "lora_dropout": 0.0,
            "rank_penalty_type": mode,
            "rank_penalty_weight": weight,
            "random_seed": seed,
            "max_optimizer_steps": 1,
        }
        path = tmp_path / f"config-{index}.json"
        path.write_text(json.dumps(config))
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "run_train.py",
                "--config",
                str(path),
                "--output_dir",
                str(tmp_path / "runs"),
                "--run-uid",
                f"seed-test-{index}",
                "--device",
                "cpu",
                "--no-wandb",
                "--skip-data-preflight",
            ],
        )
        with pytest.raises(InitializationCaptured, match="stop before training"):
            run_train.main()

    for actual in captured[1:3]:
        torch.testing.assert_close(actual[0], captured[0][0], atol=0, rtol=0)
        np.testing.assert_array_equal(actual[1], captured[0][1])
        assert actual[2] == captured[0][2]
    assert not torch.equal(captured[0][0], captured[3][0])
    assert not np.array_equal(captured[0][1], captured[3][1])
    assert captured[0][2] != captured[3][2]
