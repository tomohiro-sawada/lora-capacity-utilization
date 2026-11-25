"""Contracts for the explicit paper configs under ``config/training/paper``.

Expected values are written from the paper's Appendix F and an inspection of
the archived mixture run configs, not derived from the JSON files or from
``RunConfig`` defaults. No model, tokenizer or dataset is loaded here.
"""
# ruff: noqa: E402  — sys.path is extended before importing the entrypoint

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import pytest

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import scripts.training.run_train as run_train
from training.objective_builder import effective_rank_penalty_weight
from training.run_config import RETIRED_FIELD_INERT_VALUES, RunConfig
from training.run_paths import (
    config_hash,
    index_by_config_hash_path,
    index_by_pretty_name_path,
    resolve_run_dir_from_index,
)

PAPER_DIR = _PROJECT_ROOT / "config" / "training" / "paper"

MIXTURE_ID = (
    "mix:openai/gsm8k|wmt/wmt19:cs-en|CohereLabs/aya_dataset:Hausa"
    "::weights=0.45,0.10,0.45::seed=0::shuffle_buffer=50000"
)
HAUSA_ID = "CohereLabs/aya_dataset:Hausa"
REFERENCE_PROBES = {
    "ref_wiki": (
        "local_jsonl:artifacts/datasets/reference/"
        "olmo_mix_1124_wiki_train_n2000_seed0.jsonl"
    ),
    "ref_starcoder": (
        "local_jsonl:artifacts/datasets/reference/"
        "olmo_mix_1124_starcoder_train_n2000_seed0.jsonl"
    ),
}

# Appendix F.1: shared 0.5B SFT protocol for standard LoRA at maximal rank.
# Section 4 / F.1: one million supervised target tokens, 20 evaluation batches.
RECIPE = {
    "base_model_id": "Qwen/Qwen2.5-0.5B",
    # Verified predecessor-validation inputs, independent of historical paper runs.
    "base_model_revision": "060db6499f32faf8b98477b0a26969ef7d8b9987",
    "dataset_revisions": {
        "openai/gsm8k": "740312add88f781978c0658806c59bc2815b9866",
        "wmt/wmt19": "c8a87a86736e7bf10c74c22e9033eba9146774e9",
        "CohereLabs/aya_dataset": "f9ea04583f02a8f86404ff6c58bf75fe637df8a2",
    },
    "fine_tuning_dataset_id": MIXTURE_ID,
    "objective_name": "sft",
    "supervision_mode": "assistant_only",
    "trainable_parameter_policy": "mlp_w_down_only",
    "context_length_tokens": 512,
    "pack_documents_into_blocks": True,
    "batch_padding": "dynamic",
    "adaptation_method": "lora",
    "adapter_type": "standard_lora",
    "lora_rank": 896,
    "lora_alpha": 1792.0,
    "lora_dropout": 0.0,
    "learning_rate": 1e-4,
    "weight_decay": 0.01,
    "micro_batch_size_sequences": 1,
    "gradient_accumulation_steps": 2,
    "warmup_steps": 20,
    "lr_schedule_type": "linear_warmup",
    "optimizer_name": "adamw",
    "max_tokens_to_train": 1_000_000,
    "max_optimizer_steps": None,
    "max_epochs": None,
    "eval_every_optimizer_steps": 100,
    "max_validation_batches": 20,
    "ood_max_batches": 20,
    "loss_ema_beta": 0.99,
    "rank_penalty_eps": 1e-8,
    "rank_penalty_reduction": "sum",
    "rank_metric_every_optimizer_steps": 10,
    "random_seed": 0,
    "max_grad_norm": None,
    "model_dtype": None,
    "enable_early_stopping": False,
    "record_rank_metrics": True,
    "rank_penalty_geometry_type": "none",
}
NO_PENALTY = {"rank_penalty_type": "none", "rank_penalty_weight": 0.0}


def _renyi2(weight: float, start: int, width: int) -> dict:
    return {
        "rank_penalty_type": "entropy",
        "rank_penalty_weight": weight,
        "rank_penalty_schedule_type": "linear",
        "rank_penalty_start_step": start,
        "rank_penalty_warmup_steps": width,
        "rank_penalty_initial_weight": None,
    }


# Mixture Rényi-2 rows: F.2 ramp from step 0 over 50 steps.
EXPECTED: dict[str, dict] = {
    "mixture_lora_control": {**RECIPE, **NO_PENALTY},
    "mixture_lora_renyi2_w0.01": {**RECIPE, **_renyi2(0.01, 0, 50)},
    "mixture_lora_renyi2_w0.1": {**RECIPE, **_renyi2(0.1, 0, 50)},
    "mixture_lora_renyi2_w1.0": {**RECIPE, **_renyi2(1.0, 0, 50)},
}


def _raw(name: str) -> dict:
    return json.loads((PAPER_DIR / f"{name}.json").read_text(encoding="utf-8"))


def _load(name: str) -> RunConfig:
    # The entrypoint's own loader: unknown fields fail, and no CLI override is applied.
    return run_train._load_config_from_json(PAPER_DIR / f"{name}.json")


def test_paper_directory_holds_exactly_the_documented_configs() -> None:
    assert {p.stem for p in PAPER_DIR.glob("*.json")} == set(EXPECTED)
    assert {p.name for p in (PAPER_DIR / "coverage").glob("*.json")} == {
        "mixture_lora.json"
    }


def test_treatments_change_only_the_penalty_mode_coefficient_and_ramp() -> None:
    name = "mixture_lora_control"
    control = _raw(name)
    for treatment in set(EXPECTED) - {name}:
        penalized = _raw(treatment)
        assert {key for key in control if control[key] != penalized[key]} == {
            "rank_penalty_type",
            "rank_penalty_weight",
            "rank_penalty_warmup_steps",
        }


@pytest.mark.parametrize("name", sorted(EXPECTED))
def test_paper_config_is_valid_and_fully_resolved(name: str) -> None:
    config = _load(name)
    config.validate()
    # Fully resolved: nothing is left to a RunConfig default that could later change.
    assert _raw(name) == config.to_dict()


@pytest.mark.parametrize("name", sorted(EXPECTED))
def test_paper_config_carries_no_retired_fields(name: str) -> None:
    """Retired DPO/adapter fields load only for archived configs, not for these."""
    assert not set(_raw(name)) & set(RETIRED_FIELD_INERT_VALUES)


@pytest.mark.parametrize("name", sorted(EXPECTED))
def test_paper_config_matches_recipe(name: str) -> None:
    resolved = _load(name).to_dict()
    mismatched = {
        key: (resolved[key], want)
        for key, want in EXPECTED[name].items()
        if resolved[key] != want
    }
    assert not mismatched, mismatched


@pytest.mark.parametrize("name", sorted(EXPECTED))
def test_paper_config_requires_nonempty_reference_probes(name: str) -> None:
    probes = _load(name).ood_eval_datasets or {}
    for category, dataset_id in REFERENCE_PROBES.items():
        assert probes.get(category) == dataset_id
    assert probes["gsm8k"] == "openai/gsm8k"
    assert probes["wmt_cs_en"] == "wmt/wmt19:cs-en"
    # Logged for parity with the archived runs; it has zero held-out tokens.
    assert probes["aya_hausa"] == HAUSA_ID


@pytest.mark.parametrize("name", sorted(EXPECTED))
def test_controls_and_treatments_are_distinguishable(name: str) -> None:
    config = _load(name)
    penalized = config.rank_penalty_type != "none" and config.rank_penalty_weight > 0
    assert penalized != name.endswith("_control")
    # The paper recipes use the logarithmic objective, never the exp(H2) mode.
    assert config.rank_penalty_type in ("none", "entropy")
    assert config.adaptation_method == "lora"
    assert config.adapter_type == "standard_lora"


def test_rank_896_adapters_match_reported_parameter_count() -> None:
    """The paper reports 123,863,040 trainable parameters for rank-896 LoRA.

    Qwen2.5-0.5B has 24 MLP down projections mapping 4864 -> 896, and a LoRA
    factor pair on one of them has ``r * (d_in + d_out)`` parameters.
    """
    config = _load("mixture_lora_renyi2_w0.1")
    assert 24 * config.lora_rank * (4864 + 896) == 123_863_040
    assert config.lora_alpha == 2 * config.lora_rank


@pytest.mark.parametrize(
    ("name", "step", "weight"),
    [
        # F.2: linear ramp from S=0 over W=50 completed optimizer steps.
        ("mixture_lora_renyi2_w0.1", 0, 0.0),
        ("mixture_lora_renyi2_w0.1", 25, 0.05),
        ("mixture_lora_renyi2_w0.1", 50, 0.1),
        ("mixture_lora_renyi2_w0.1", 1556, 0.1),
        ("mixture_lora_renyi2_w1.0", 10, 0.2),
        ("mixture_lora_renyi2_w0.01", 50, 0.01),
        ("mixture_lora_control", 1000, 0.0),
    ],
)
def test_penalty_schedule_values(name: str, step: int, weight: float) -> None:
    assert effective_rank_penalty_weight(_load(name), step) == pytest.approx(weight)


def test_pre_pin_hash_and_index_remain_usable(tmp_path: Path) -> None:
    """Frozen rank-896 control and index payloads captured from the pre-pin source."""
    fixture = (
        Path(__file__).parent / "fixtures" / "legacy_mixture_control_identity.json"
    )
    legacy = json.loads(fixture.read_text(encoding="utf-8"))
    config = RunConfig.from_dict(legacy["resolved"])
    config.validate()
    legacy_name = legacy["pretty_name_index"]["pretty_name"]
    legacy_hash = legacy["config_hash_index"]["config_hash"]
    # The frozen hash is the pre-pin formula applied to the frozen config,
    # written out here so the fixture cannot drift with the implementation.
    assert not {"base_model_revision", "dataset_revisions"} & set(legacy["resolved"])
    canonical = json.dumps(legacy["resolved"], sort_keys=True)
    assert hashlib.sha256(canonical.encode()).hexdigest()[:16] == legacy_hash
    assert config_hash(legacy["resolved"]) == legacy_hash
    assert config_hash(config.to_dict()) == legacy_hash
    assert config_hash({**config.to_dict(), "dataset_revisions": {}}) == legacy_hash

    pretty_index = index_by_pretty_name_path(tmp_path, legacy_name)
    hash_index = index_by_config_hash_path(tmp_path, legacy_hash)
    legacy_run_dir = tmp_path / legacy["pretty_name_index"]["run_dir"]
    for path, payload in (
        (pretty_index, {**legacy["pretty_name_index"], "run_dir": str(legacy_run_dir)}),
        (hash_index, legacy["config_hash_index"]),
    ):
        path.parent.mkdir(parents=True)
        path.write_text(json.dumps(payload), encoding="utf-8")

    name = run_train._indexed_pretty_name(config, None)
    assert resolve_run_dir_from_index(tmp_path, name) == legacy_run_dir
    hashed = index_by_config_hash_path(tmp_path, config_hash(config.to_dict()))
    assert json.loads(hashed.read_text(encoding="utf-8")) == legacy["config_hash_index"]

    pinned = _load("mixture_lora_control")
    assert config_hash(pinned.to_dict()) != legacy_hash
    assert not index_by_config_hash_path(
        tmp_path, config_hash(pinned.to_dict())
    ).exists()
    assert (
        resolve_run_dir_from_index(
            tmp_path, run_train._indexed_pretty_name(pinned, None)
        )
        is None
    )
    assert (
        resolve_run_dir_from_index(
            tmp_path, run_train._indexed_pretty_name(pinned, legacy_name)
        )
        is None
    )
