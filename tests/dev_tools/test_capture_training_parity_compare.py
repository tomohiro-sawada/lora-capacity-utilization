"""Comparator-only regression tests; no capture, model, or training execution."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
_PARITY_PATH = _PROJECT_ROOT / "dev-tools" / "parity" / "capture_training_parity.py"


@pytest.fixture(scope="module")
def parity():
    spec = importlib.util.spec_from_file_location(
        "capture_training_parity_under_test", _PARITY_PATH
    )
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _write_captures(tmp_path: Path, first: dict, second: dict) -> tuple[Path, Path]:
    first_path = tmp_path / "first.json"
    second_path = tmp_path / "second.json"
    first_path.write_text(json.dumps(first), encoding="utf-8")
    second_path.write_text(json.dumps(second), encoding="utf-8")
    return first_path, second_path


@pytest.mark.parametrize("ignored_count", [200, 250])
def test_compare_detects_prediction_difference_after_ignored_prefix(
    parity, tmp_path: Path, capsys, ignored_count: int
):
    first, second = _write_captures(
        tmp_path,
        {
            "a_config": {str(i): {"dpo_beta": 0.1} for i in range(ignored_count)},
            "z_prediction": {"hash": "original"},
        },
        {
            "a_config": {str(i): {"dpo_beta": 0.2} for i in range(ignored_count)},
            "z_prediction": {"hash": "changed"},
        },
    )

    assert parity.compare(first, second, ["dpo_"]) == 1
    assert capsys.readouterr().out.splitlines() == [
        "/z_prediction/hash: 'original' != 'changed'",
        f"{ignored_count + 1} total difference(s); "
        f"{ignored_count} ignored by --ignore; "
        "1 unignored; 1 shown; 0 not shown; 0 vs 0 cases",
    ]


@pytest.mark.parametrize(
    ("first_values", "second_values"),
    [
        (
            {f"{i:03d}": {"value": 0} for i in range(250)},
            {f"{i:03d}": {"value": 1} for i in range(250)},
        ),
        ([0] * 250, [1] * 250),
        ({str(i): 0 for i in range(250)}, {}),
        ({}, {str(i): 0 for i in range(250)}),
    ],
    ids=["nested-dict-values", "list-values", "only-in-first", "only-in-second"],
)
def test_compare_cli_counts_all_differences_and_bounds_display(
    parity, tmp_path: Path, monkeypatch, capsys, first_values, second_values
):
    first, second = _write_captures(
        tmp_path, {"values": first_values}, {"values": second_values}
    )
    monkeypatch.setattr(
        sys, "argv", [str(_PARITY_PATH), "compare", str(first), str(second)]
    )

    with pytest.raises(SystemExit) as exc:
        parity.main()
    assert exc.value.code == 1
    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == 201
    assert all(line.startswith("/values") for line in lines[:-1])
    assert lines[-1] == (
        "250 total difference(s); 0 ignored by --ignore; "
        "250 unignored; 200 shown; 50 not shown; 0 vs 0 cases"
    )


def test_compare_counts_ignored_differences_after_display_cap(
    parity, tmp_path: Path, capsys
):
    first, second = _write_captures(
        tmp_path,
        {"a_values": [0] * 250, "z_ignored": [0] * 250},
        {"a_values": [1] * 250, "z_ignored": [1] * 250},
    )

    assert parity.compare(first, second, ["z_ignored"]) == 1
    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == 201
    assert lines[0] == "/a_values[0]: 0 != 1"
    assert lines[-2] == "/a_values[199]: 0 != 1"
    assert lines[-1] == (
        "500 total difference(s); 250 ignored by --ignore; "
        "250 unignored; 200 shown; 50 not shown; 0 vs 0 cases"
    )


def test_compare_succeeds_when_all_differences_are_ignored(
    parity, tmp_path: Path, monkeypatch, capsys
):
    first, second = _write_captures(
        tmp_path,
        {
            "config": {
                "dpo_beta": [0] * 250,
                "dpo_only_first": 1,
                "dpo_length": [0],
            }
        },
        {
            "config": {
                "dpo_beta": [1] * 250,
                "dpo_only_second": 2,
                "dpo_length": [0, 1],
            }
        },
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            str(_PARITY_PATH),
            "compare",
            str(first),
            str(second),
            "--ignore",
            "dpo_",
            "--ignore",
            "dpo_beta",
        ],
    )

    with pytest.raises(SystemExit) as exc:
        parity.main()
    assert exc.value.code == 0
    assert capsys.readouterr().out.splitlines() == [
        "253 total difference(s); 253 ignored by --ignore; "
        "0 unignored; 0 shown; 0 not shown; 0 vs 0 cases"
    ]


def test_compare_succeeds_for_unchanged_captures(parity, tmp_path: Path, capsys):
    capture = {
        "cases": {
            "example": {
                "initial": {"hash": "same"},
                "steps": [{"loss": 1.25}, None, True],
            }
        }
    }
    first, second = _write_captures(tmp_path, capture, capture)

    assert parity.compare(first, second, []) == 0
    assert capsys.readouterr().out.splitlines() == [
        "0 total difference(s); 0 ignored by --ignore; "
        "0 unignored; 0 shown; 0 not shown; 1 vs 1 cases"
    ]


@pytest.mark.parametrize(
    ("ignore", "first_value", "second_value"),
    [
        ("dpo_", "dpo_beta-original", "changed"),
        ("dpo_", "original", "dpo_beta-changed"),
        ("dpo_", {"dpo_beta": 0.1}, "changed"),
        ("length", [0], [0, 1]),
        ("only in second", {}, {"added": 0}),
        ("only in first", {"removed": 0}, {}),
    ],
    ids=[
        "first-value",
        "second-value",
        "type-mismatch-value",
        "length-description",
        "added-key-description",
        "removed-key-description",
    ],
)
def test_ignore_matches_paths_not_values_or_descriptions(
    parity, tmp_path: Path, capsys, ignore, first_value, second_value
):
    first, second = _write_captures(
        tmp_path,
        {"z_prediction": {"hash": first_value}},
        {"z_prediction": {"hash": second_value}},
    )

    assert parity.compare(first, second, [ignore]) == 1
    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == 2
    assert lines[0].startswith("/z_prediction/hash")
    assert lines[-1] == (
        "1 total difference(s); 0 ignored by --ignore; "
        "1 unignored; 1 shown; 0 not shown; 0 vs 0 cases"
    )


def test_fingerprint_loads_the_tokenizer_at_the_configured_revision(
    parity, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """The fingerprint must read the same pinned tokenizer as the training CLI."""
    import model.model_factory as model_factory
    from training.run_config import RunConfig

    revision = "a" * 40
    config = RunConfig(
        base_model_id="org/model",
        fine_tuning_dataset_id="openai/gsm8k",
        dataset_split_name_train="train",
        dataset_split_name_validation="validation",
        context_length_tokens=8,
        trainable_parameter_policy="mlp_w_down_only",
        adaptation_method="lora",
        lora_rank=4,
        lora_alpha=8.0,
        lora_dropout=0.0,
        base_model_revision=revision,
    )
    config_path = tmp_path / "pinned.json"
    config_path.write_text(json.dumps(config.to_dict()), encoding="utf-8")
    requested: list[tuple[str, dict]] = []

    class StopAfterTokenizer(Exception):
        pass

    def record(base_model_id: str, **kwargs):
        requested.append((base_model_id, kwargs))
        raise StopAfterTokenizer

    monkeypatch.setattr(model_factory, "create_tokenizer", record)
    with pytest.raises(StopAfterTokenizer):
        parity._first_batches(config_path)

    assert requested == [("org/model", {"revision": revision})]
