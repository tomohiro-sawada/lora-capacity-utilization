"""Native-log metric reader: extraction rules and explicit failure reporting.

Fixtures are tiny hand-written JSONL logs; expected numbers are literals worked
out by hand, not produced by the reader.
"""

from __future__ import annotations

import importlib.util
import json
import math
import sys
from pathlib import Path
from typing import Any

import pytest

_PROJECT_ROOT = Path(__file__).resolve().parents[3]
_SCRIPT = _PROJECT_ROOT / "scripts" / "training" / "extract_run_metrics.py"


def _load_reader():
    spec = importlib.util.spec_from_file_location("extract_run_metrics_test", _SCRIPT)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


reader = _load_reader()

CONFIG = {
    "base_model_id": "Qwen/Qwen2.5-0.5B",
    "fine_tuning_dataset_id": "mix:a|b",
    "adaptation_method": "lora",
    "adapter_type": "standard_lora",
    "loss_ema_beta": 0.99,
    "ood_eval_datasets": {
        "ref_wiki": "local_jsonl:wiki.jsonl",
        "aya_hausa": "CohereLabs/aya_dataset:Hausa",
    },
}


def _eval(step: int, wiki_ppl: Any, *, wiki_tokens: Any = 10220) -> dict[str, Any]:
    return {
        "step": step,
        "train_loss_ema": 1.6,
        "ood_ppl_ref_wiki": wiki_ppl,
        "ood_tokens_ref_wiki": wiki_tokens,
        # Aya has no held-out Hausa rows: the trainer logs a zero-token placeholder.
        "ood_ppl_aya_hausa": 1.0,
        "ood_tokens_aya_hausa": 0,
    }


def _rank(step: int, value: float) -> dict[str, Any]:
    return {
        "step": step,
        "train_loss_ema": 1.55,
        "erank_mean": value,
        "erank_median": value,
        "erank_max": value,
        "erank_layer0": value - 1.0,
        "erank_layer1": value + 1.0,
    }


# Mirrors the archived Table 5 cadence: probes at 1500, rank at 1550, EMA at 1557.
CLEAN_RECORDS = [
    {"step": 0, "params/trainable": 123863040.0},
    _eval(0, 13.0),
    _eval(1400, 14.9),
    _eval(1500, 14.684),
    _rank(1540, 880.0),
    _rank(1550, 887.979),
    {"step": 1557, "tokens_seen": 999761, "train_loss_ema": 1.5},
]


def _make_run(
    tmp_path: Path,
    records: list[dict[str, Any]] | None = None,
    *,
    name: str = "run",
    status: str = "success",
    config: dict[str, Any] | None = None,
    raw_lines: list[str] | None = None,
    dirty: bool = False,
    with_inputs: bool = True,
    resume_count: int = 0,
) -> Path:
    run_dir = tmp_path / name
    (run_dir / "meta").mkdir(parents=True)
    (run_dir / "config").mkdir()
    (run_dir / "metrics").mkdir()
    (run_dir / "meta" / "run.json").write_text(
        json.dumps(
            {
                "pretty_name": name,
                "status": status,
                "created_at": "2026-11-11T00:00:00+00:00",
                "resume_count": resume_count,
            }
        )
    )
    (run_dir / "meta" / "git.json").write_text(
        json.dumps({"commit": "abc123", "branch": "main", "is_dirty": dirty})
    )
    if with_inputs:
        (run_dir / "meta" / "inputs.json").write_text(
            json.dumps({"base_model_commit_hash": "060db64"})
        )
    (run_dir / "config" / "resolved.json").write_text(json.dumps(config or CONFIG))
    lines = [json.dumps(r) for r in (records if records is not None else CLEAN_RECORDS)]
    lines += raw_lines or []
    (run_dir / "metrics" / "train.jsonl").write_text("\n".join(lines) + "\n")
    return run_dir


EXPECTED_COVERAGE = {
    "final_step": 1557,
    "tokens_seen": 999761,
    "params_trainable": 123863040.0,
    "tokens_ref_wiki": 10220,
    "tokens_aya_hausa": 0,
}


def test_each_metric_uses_its_own_last_logged_record(tmp_path: Path) -> None:
    out = reader.extract_run(_make_run(tmp_path), EXPECTED_COVERAGE)
    metrics = out["metrics"]

    train = metrics["train_ppl"]
    assert (train["status"], train["step"], train["line"]) == ("ok", 1557, 7)
    assert train["source_field"] == "train_loss_ema"
    assert train["value"] == pytest.approx(4.4816890703, rel=1e-9)  # exp(1.5)

    erank = metrics["erank_mean"]
    assert (erank["status"], erank["step"], erank["line"]) == ("ok", 1550, 6)
    assert erank["value"] == 887.979
    assert erank["modules"] == 2  # per-module keys, excluding mean/median/max
    assert erank["reference"] == "accumulated adapter update"

    wiki = metrics["ppl_ref_wiki"]
    assert (wiki["status"], wiki["step"], wiki["line"]) == ("ok", 1500, 4)
    assert (wiki["value"], wiki["tokens"]) == (14.684, 10220)

    assert (out["final_step"], out["tokens_seen"]) == (1557, 999761)
    assert out["coverage"]["status"] == "matches_expected"
    assert out["blocking_reasons"] == {"run": [], "metrics": {}}
    # The only open item is the documented Aya placeholder.
    assert out["withheld"] == ["ppl_aya_hausa: zero_coverage"]


def test_zero_token_probe_is_unavailable_not_perplexity_one(tmp_path: Path) -> None:
    aya = reader.extract_run(_make_run(tmp_path))["metrics"]["ppl_aya_hausa"]
    assert aya["status"] == "zero_coverage"
    assert aya["value"] is None
    assert aya["native"] == 1.0  # the log is reported as written, not as a result
    assert aya["tokens"] == 0


def test_new_unavailable_probe_keeps_other_measured_metrics(
    tmp_path: Path,
) -> None:
    records = [
        *CLEAN_RECORDS,
        {"step": 1557, "ood_ppl_aya_hausa": 3.0, "ood_tokens_aya_hausa": 4},
        {
            "step": 1557,
            "ood_loss_aya_hausa": None,
            "ood_ppl_aya_hausa": None,
            "ood_tokens_aya_hausa": 0,
            "ood_status_aya_hausa": "zero_coverage",
            "ood_loss_ref_wiki": 0.0,
            "ood_ppl_ref_wiki": 1.0,
            "ood_tokens_ref_wiki": 10220,
        },
    ]
    out = reader.extract_run(_make_run(tmp_path, records), EXPECTED_COVERAGE)
    aya = out["metrics"]["ppl_aya_hausa"]
    assert (aya["status"], aya["value"], aya["native"], aya["tokens"]) == (
        "zero_coverage",
        None,
        None,
        0,
    )
    assert (aya["step"], aya["line"]) == (1557, 9)
    assert out["blocking_reasons"] == {"run": [], "metrics": {}}
    metrics = reader.aggregate([out])["metrics"]
    assert metrics["ppl_aya_hausa"]["status"] == "withheld"
    assert metrics["ppl_ref_wiki"]["status"] == "ok"
    assert metrics["ppl_ref_wiki"]["mean"] == 1.0


def test_records_sharing_a_step_are_all_read(tmp_path: Path) -> None:
    records = [
        {"step": 100, "train_loss_ema": 2.0},
        {"step": 100, "train_loss_ema": 2.0, "ood_ppl_ref_wiki": 15.0,
         "ood_tokens_ref_wiki": 10220},
        {"step": 100, "erank_mean": 500.0, "erank_layer0": 500.0},
    ]  # fmt: skip
    metrics = reader.extract_run(_make_run(tmp_path, records))["metrics"]
    assert metrics["train_ppl"]["line"] == 2
    assert metrics["ppl_ref_wiki"]["line"] == 2
    assert metrics["erank_mean"]["line"] == 3
    assert {m["step"] for m in metrics.values() if m["step"] is not None} == {100}


@pytest.mark.parametrize(
    ("bad_value", "status"),
    [(float("nan"), "nonfinite"), (float("inf"), "nonfinite"), ("14.7", "malformed")],
)
def test_bad_terminal_value_is_not_replaced_by_an_earlier_one(
    tmp_path: Path, bad_value: Any, status: str
) -> None:
    records = [*CLEAN_RECORDS[:4], _eval(1550, bad_value), *CLEAN_RECORDS[4:]]
    out = reader.extract_run(_make_run(tmp_path, records))
    wiki = out["metrics"]["ppl_ref_wiki"]
    assert wiki["status"] == status
    assert wiki["value"] is None  # the finite 14.684 at step 1500 is not used
    assert wiki["step"] == 1550
    assert f"ppl_ref_wiki: {status}" in out["withheld"]


def test_missing_metric_is_reported(tmp_path: Path) -> None:
    records = [r for r in CLEAN_RECORDS if "erank_mean" not in r]
    out = reader.extract_run(_make_run(tmp_path, records))
    erank = out["metrics"]["erank_mean"]
    assert (erank["status"], erank["value"], erank["line"]) == ("missing", None, None)
    assert "erank_mean: missing" in out["withheld"]


def test_baseline_only_probe_is_not_a_trained_model_value(tmp_path: Path) -> None:
    records = [_eval(0, 13.0), {"step": 40, "train_loss_ema": 1.5}]
    wiki = reader.extract_run(_make_run(tmp_path, records))["metrics"]["ppl_ref_wiki"]
    assert (wiki["status"], wiki["step"]) == ("baseline_only", 0)


def test_reduced_coverage_is_detected_against_expected_counts(tmp_path: Path) -> None:
    records = [*CLEAN_RECORDS[:3], _eval(1500, 14.684, wiki_tokens=5110),
               *CLEAN_RECORDS[4:]]  # fmt: skip
    out = reader.extract_run(_make_run(tmp_path, records), EXPECTED_COVERAGE)
    assert out["blocking_reasons"] == {
        "run": [],
        "metrics": {"ppl_ref_wiki": ["coverage_mismatch"]},
    }
    agg = reader.aggregate([out])["metrics"]
    assert agg["ppl_ref_wiki"]["status"] == "withheld"
    assert agg["train_ppl"]["status"] == agg["erank_mean"]["status"] == "ok"
    # Finite perplexity with positive tokens still fails the audited count.
    assert out["metrics"]["ppl_ref_wiki"]["status"] == "ok"
    assert out["coverage"]["status"] == "mismatch"
    assert out["coverage"]["mismatches"] == {
        "tokens_ref_wiki": {"expected": 10220, "observed": 5110}
    }
    assert "coverage differs from expected: ['tokens_ref_wiki']" in out["withheld"]


def test_coverage_is_unaudited_without_expected_counts(tmp_path: Path) -> None:
    out = reader.extract_run(_make_run(tmp_path))
    assert out["coverage"] == {"status": "unaudited"}
    assert any("coverage was not checked" in reason for reason in out["withheld"])
    assert out["blocking_reasons"]["run"] == ["unaudited_coverage"]
    assert all(
        metric["status"] == "withheld"
        for metric in reader.aggregate([out])["metrics"].values()
    )


def test_skipped_loss_events_are_counted_and_withhold_status(tmp_path: Path) -> None:
    events = [
        {"event": "nonfinite_loss_skipped", "phase": "train", "step": 7,
         "supervised_tokens": 300},
        {"event": "nonfinite_loss_skipped", "phase": "ood", "category": "ref_wiki",
         "supervised_tokens": 511},
        {"event": "nonfinite_loss_skipped", "phase": "ood", "category": "ref_wiki",
         "supervised_tokens": 511},
    ]  # fmt: skip
    out = reader.extract_run(
        _make_run(tmp_path, [*CLEAN_RECORDS, *events]), EXPECTED_COVERAGE
    )
    assert out["nonfinite_loss_skipped"] == {"train": 1, "ood:ref_wiki": 2}
    assert out["blocking_reasons"] == {
        "run": ["nonfinite_loss_skipped"],
        "metrics": {"ppl_ref_wiki": ["nonfinite_loss_skipped"]},
    }
    assert all(
        metric["status"] == "withheld"
        for metric in reader.aggregate([out])["metrics"].values()
    )
    # The final probe value is finite with positive tokens, yet the run is flagged.
    assert out["metrics"]["ppl_ref_wiki"]["status"] == "ok"
    assert any("non-finite losses were skipped" in r for r in out["withheld"])


def test_old_runs_cannot_show_absence_of_skipped_losses(tmp_path: Path) -> None:
    run_dir = _make_run(tmp_path)
    meta_path = run_dir / "meta" / "run.json"
    meta = json.loads(meta_path.read_text())
    meta["created_at"] = "2026-04-29T03:55:15+00:00"
    meta_path.write_text(json.dumps(meta))
    out = reader.extract_run(run_dir, EXPECTED_COVERAGE)
    assert out["blocking_reasons"]["run"] == ["unaudited_skip_events"]
    assert all(
        metric["status"] == "withheld"
        for metric in reader.aggregate([out])["metrics"].values()
    )
    assert out["skip_events_were_logged_when_run"] is False
    assert any("predates" in reason for reason in out["withheld"])


@pytest.mark.parametrize("status", ["failed", "running", "preempted"])
def test_unsuccessful_run_is_flagged(tmp_path: Path, status: str) -> None:
    out = reader.extract_run(_make_run(tmp_path, status=status), EXPECTED_COVERAGE)
    assert out["blocking_reasons"]["run"] == ["unsuccessful_run"]
    assert all(
        metric["status"] == "withheld"
        for metric in reader.aggregate([out])["metrics"].values()
    )
    assert out["run_status"] == status
    assert out["withheld"][0] == f"run status is {status!r}, not 'success'"


def test_unparsable_lines_are_reported(tmp_path: Path) -> None:
    out = reader.extract_run(
        _make_run(tmp_path, raw_lines=['{"step": 1558, "trai']), EXPECTED_COVERAGE
    )
    assert out["blocking_reasons"]["run"] == ["malformed_metrics"]
    assert all(
        metric["status"] == "withheld"
        for metric in reader.aggregate([out])["metrics"].values()
    )
    assert out["malformed_lines"] == [8]
    assert "1 unparsable metric line(s)" in out["withheld"]
    assert out["final_step"] == 1557


def test_dense_erank_after_resume_is_not_certified(tmp_path: Path) -> None:
    dense = {**CONFIG, "adaptation_method": "ff"}
    uninterrupted = reader.extract_run(_make_run(tmp_path, name="a", config=dense))
    assert uninterrupted["metrics"]["erank_mean"]["status"] == "ok"
    assert uninterrupted["metrics"]["erank_mean"]["reference"] == (
        "weights at trainer construction"
    )

    records = [*CLEAN_RECORDS[:3], {"step": 1400, "event": "resume"},
               *CLEAN_RECORDS[3:]]  # fmt: skip
    resumed = reader.extract_run(
        _make_run(tmp_path, records, name="b", config=dense, resume_count=1)
    )
    erank = resumed["metrics"]["erank_mean"]
    assert erank["status"] == "unverified_reference_after_resume"
    assert erank["value"] is None
    assert resumed["resume_events"] == 1

    # The adapter update is defined against the frozen base, so resume is harmless.
    adapter = reader.extract_run(_make_run(tmp_path, records, name="c", resume_count=1))
    assert adapter["metrics"]["erank_mean"]["status"] == "ok"


def test_provenance_gaps_are_reported(tmp_path: Path) -> None:
    out = reader.extract_run(_make_run(tmp_path, dirty=True, with_inputs=False))
    assert "source tree was dirty; the commit does not identify it" in out["withheld"]
    assert "input identity (meta/inputs.json) is not recorded" in out["withheld"]
    assert out["source"]["commit"] == "abc123"
    assert len(out["config"]["sha256"]) == 64


def test_nonstandard_ema_beta_is_reported(tmp_path: Path) -> None:
    out = reader.extract_run(
        _make_run(tmp_path, config={**CONFIG, "loss_ema_beta": 0.9}), EXPECTED_COVERAGE
    )
    assert any("loss_ema_beta is 0.9" in reason for reason in out["withheld"])
    assert out["blocking_reasons"] == {
        "run": [],
        "metrics": {"train_ppl": ["nonstandard_ema_beta"]},
    }
    metrics = reader.aggregate([out])["metrics"]
    assert metrics["train_ppl"]["status"] == "withheld"
    assert metrics["erank_mean"]["status"] == metrics["ppl_ref_wiki"]["status"] == "ok"


def test_legacy_layout_is_read(tmp_path: Path) -> None:
    run_dir = tmp_path / "legacy"
    run_dir.mkdir()
    (run_dir / "config.json").write_text(json.dumps(CONFIG))
    (run_dir / "metrics.jsonl").write_text(
        "\n".join(json.dumps(r) for r in CLEAN_RECORDS) + "\n"
    )
    out = reader.extract_run(run_dir)
    assert out["metrics"]["erank_mean"]["value"] == 887.979
    assert out["withheld"][0] == "run status is None, not 'success'"


def test_aggregate_uses_sample_standard_deviation(tmp_path: Path) -> None:
    runs = []
    for i, (ema, erank) in enumerate([(1.0, 360.0), (2.0, 365.0), (3.0, 355.0)]):
        records = [CLEAN_RECORDS[0], _eval(1500, 14.0), _rank(1550, erank),
                   {"step": 1557, "tokens_seen": 999761, "train_loss_ema": ema}]  # fmt: skip
        run = reader.extract_run(
            _make_run(tmp_path, records, name=f"seed{i}"), EXPECTED_COVERAGE
        )
        assert run["coverage"]["status"] == "matches_expected"
        assert run["blocking_reasons"] == {"run": [], "metrics": {}}
        runs.append(run)
    agg = reader.aggregate(runs)
    assert agg["runs"] == ["seed0", "seed1", "seed2"]
    erank = agg["metrics"]["erank_mean"]
    assert (erank["n"], erank["mean"]) == (3, 360.0)
    assert erank["sample_sd"] == pytest.approx(5.0)  # sqrt((0 + 25 + 25) / 2)
    train = agg["metrics"]["train_ppl"]
    assert train["mean"] == pytest.approx((math.e + math.e**2 + math.e**3) / 3)
    # Every run reports the Aya placeholder as zero coverage, so it is withheld.
    assert agg["metrics"]["ppl_aya_hausa"] == {
        "status": "withheld",
        "runs_not_ok": ["seed0", "seed1", "seed2"],
    }


def test_aggregate_is_withheld_when_one_run_is_bad(tmp_path: Path) -> None:
    good = reader.extract_run(_make_run(tmp_path, name="good"), EXPECTED_COVERAGE)
    bad_records = [r for r in CLEAN_RECORDS if "erank_mean" not in r]
    bad = reader.extract_run(
        _make_run(tmp_path, bad_records, name="bad"), EXPECTED_COVERAGE
    )
    assert bad["blocking_reasons"] == {"run": [], "metrics": {}}
    agg = reader.aggregate([good, bad])
    assert agg["metrics"]["erank_mean"] == {
        "status": "withheld",
        "runs_not_ok": ["bad"],
    }
    assert agg["metrics"]["train_ppl"]["status"] == "ok"
    assert agg["metrics"]["train_ppl"]["sample_sd"] == pytest.approx(0.0)
    assert agg["metrics"]["ppl_ref_wiki"]["status"] == "ok"


@pytest.mark.parametrize("step", [1500, 1555])
@pytest.mark.parametrize(
    "terminal_fields",
    [
        {"ood_loss_ref_wiki": 3.0, "ood_tokens_ref_wiki": 10220},
        {"ood_tokens_ref_wiki": 10220},
    ],
)
def test_partial_final_probe_does_not_fall_back_or_merge_same_step_rows(
    tmp_path: Path, step: int, terminal_fields: dict[str, Any]
) -> None:
    records = [
        *CLEAN_RECORDS[:4],
        {"step": step, **terminal_fields},
        {"step": step, "ood_ppl_ref_code": 7.0, "ood_tokens_ref_code": 320},
        *CLEAN_RECORDS[4:],
    ]
    out = reader.extract_run(
        _make_run(tmp_path, records), {**EXPECTED_COVERAGE, "tokens_ref_code": 320}
    )
    metrics = out["metrics"]
    wiki = metrics["ppl_ref_wiki"]
    assert (wiki["status"], wiki["value"], wiki["step"], wiki["line"]) == (
        "missing",
        None,
        step,
        5,
    )
    assert wiki["tokens"] == 10220
    assert wiki["source_field"] == "ood_ppl_ref_wiki"
    assert "native" not in wiki
    assert (metrics["ppl_ref_code"]["value"], metrics["ppl_ref_code"]["line"]) == (
        7.0,
        6,
    )
    assert (metrics["erank_mean"]["step"], metrics["erank_mean"]["line"]) == (1550, 8)
    assert (metrics["train_ppl"]["step"], metrics["train_ppl"]["line"]) == (1557, 9)
    assert out["coverage"]["status"] == "matches_expected"
    aggregate = reader.aggregate([out])["metrics"]
    assert aggregate["ppl_ref_wiki"]["status"] == "withheld"
    for name in ("train_ppl", "erank_mean", "ppl_ref_code"):
        assert aggregate[name]["status"] == "ok"


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("ood_loss_new_probe", 10),
        ("ood_tokens_new_probe", 10),
        ("ood_status_new_probe", "zero_coverage"),
    ],
)
def test_partial_probe_is_discovered_without_config_or_ppl(
    tmp_path: Path, field: str, value: Any
) -> None:
    records = [*CLEAN_RECORDS, {"step": 1560, field: value}]
    metrics = reader.extract_run(_make_run(tmp_path, records))["metrics"]
    probe = metrics["ppl_new_probe"]
    assert probe["status"] != "ok"
    assert (probe["value"], probe["step"], probe["line"]) == (None, 1560, 8)
    assert metrics["ppl_ref_wiki"]["line"] == 4


def test_partial_final_probe_does_not_borrow_earlier_tokens(tmp_path: Path) -> None:
    records = [*CLEAN_RECORDS, {"step": 1500, "ood_ppl_ref_wiki": 20.0}]
    out = reader.extract_run(_make_run(tmp_path, records), EXPECTED_COVERAGE)
    wiki = out["metrics"]["ppl_ref_wiki"]
    assert (wiki["status"], wiki["value"], wiki["tokens"], wiki["line"]) == (
        "malformed",
        None,
        None,
        8,
    )
    assert wiki["native"] == 20.0
    assert reader.aggregate([out])["metrics"]["ppl_ref_wiki"]["status"] == "withheld"


@pytest.mark.parametrize(
    ("raw", "native"),
    [
        (1000.0, 1000.0),
        (float("nan"), "NaN"),
        (float("inf"), "Infinity"),
        (float("-inf"), "-Infinity"),
    ],
)
def test_nonfinite_scalar_and_exp_overflow_keep_provenance_in_strict_json(
    raw: float, native: Any
) -> None:
    record = {"step": 20, "train_loss_ema": raw}
    result = reader._scalar(
        [(1, {"step": 10, "train_loss_ema": 1.5}), (2, record)],
        "train_loss_ema",
        transform="exp",
    )
    assert result == {
        "source_field": "train_loss_ema",
        "step": 20,
        "line": 2,
        "native": native,
        "value": None,
        "status": "nonfinite",
        "transform": "exp",
    }
    json.dumps(result, allow_nan=False)
    assert record["train_loss_ema"] is raw  # no normalization of the source record


@pytest.mark.parametrize(
    ("tokens", "native"),
    [(float("nan"), "NaN"), (float("inf"), "Infinity"), (float("-inf"), "-Infinity")],
)
def test_nonfinite_probe_token_counts_are_rejected(
    tmp_path: Path, tokens: float, native: str
) -> None:
    records = [*CLEAN_RECORDS[:4], _eval(1555, 14.0, wiki_tokens=tokens),
               *CLEAN_RECORDS[4:]]  # fmt: skip
    run_dir = _make_run(tmp_path, records)
    path = run_dir / "metrics" / "train.jsonl"
    original = path.read_bytes()
    out = reader.extract_run(run_dir, EXPECTED_COVERAGE)
    wiki = out["metrics"]["ppl_ref_wiki"]
    assert (wiki["status"], wiki["value"], wiki["tokens"]) == (
        "nonfinite",
        None,
        native,
    )
    assert (wiki["step"], wiki["line"], wiki["native"]) == (1555, 5, 14.0)
    metrics = reader.aggregate([out])["metrics"]
    assert metrics["ppl_ref_wiki"]["status"] == "withheld"
    assert metrics["train_ppl"]["status"] == metrics["erank_mean"]["status"] == "ok"
    json.dumps(out, allow_nan=False)
    assert path.read_bytes() == original


@pytest.mark.parametrize("category", ["ref_wiki", "aya_hausa"])
def test_ood_skips_block_only_the_affected_probe(tmp_path: Path, category: str) -> None:
    records = [
        *CLEAN_RECORDS,
        {
            "event": "nonfinite_loss_skipped",
            "phase": "ood",
            "category": category,
            "supervised_tokens": 511,
        },
    ]
    out = reader.extract_run(_make_run(tmp_path, records), EXPECTED_COVERAGE)
    assert out["blocking_reasons"] == {
        "run": [],
        "metrics": {f"ppl_{category}": ["nonfinite_loss_skipped"]},
    }
    metrics = reader.aggregate([out])["metrics"]
    assert metrics[f"ppl_{category}"]["status"] == "withheld"
    assert metrics["train_ppl"]["status"] == metrics["erank_mean"]["status"] == "ok"
    if category == "aya_hausa":
        assert metrics["ppl_ref_wiki"]["status"] == "ok"


@pytest.mark.parametrize("phase", ["validation", "control"])
def test_unreported_eval_skips_do_not_block_paper_metrics(
    tmp_path: Path, phase: str
) -> None:
    records = [
        *CLEAN_RECORDS,
        {"event": "nonfinite_loss_skipped", "phase": phase, "supervised_tokens": 511},
    ]
    out = reader.extract_run(_make_run(tmp_path, records), EXPECTED_COVERAGE)
    assert out["blocking_reasons"] == {
        "run": [],
        "metrics": {f"{phase}_loss": ["nonfinite_loss_skipped"]},
    }
    metrics = reader.aggregate([out])["metrics"]
    for name in ("train_ppl", "erank_mean", "ppl_ref_wiki"):
        assert metrics[name]["status"] == "ok"


@pytest.mark.parametrize("field", ["final_step", "tokens_seen", "params_trainable"])
def test_run_wide_coverage_mismatch_blocks_every_metric(
    tmp_path: Path, field: str
) -> None:
    good = reader.extract_run(_make_run(tmp_path, name="good"), EXPECTED_COVERAGE)
    bad = reader.extract_run(
        _make_run(tmp_path, name="bad"), {**EXPECTED_COVERAGE, field: 42}
    )
    assert bad["blocking_reasons"] == {"run": ["coverage_mismatch"], "metrics": {}}
    metrics = reader.aggregate([good, bad])["metrics"]
    for name in ("train_ppl", "erank_mean", "ppl_ref_wiki"):
        assert bad["metrics"][name]["status"] == "ok"
        assert metrics[name] == {"status": "withheld", "runs_not_ok": ["bad"]}


@pytest.mark.parametrize(
    "reason",
    [
        "dirty_source",
        "missing_source_commit",
        "missing_inputs",
        "changed_resume_inputs",
        "changed_resume_source",
        "dirty_resume_source",
        "missing_config",
        "missing_metrics",
    ],
)
def test_provenance_rejections_cannot_become_ok_aggregates(
    tmp_path: Path, reason: str
) -> None:
    good = reader.extract_run(_make_run(tmp_path, name="good"), EXPECTED_COVERAGE)
    run_dir = _make_run(tmp_path, name="bad")
    if reason == "dirty_source":
        (run_dir / "meta" / "git.json").write_text(
            json.dumps({"commit": "abc123", "is_dirty": True})
        )
    elif reason == "missing_source_commit":
        (run_dir / "meta" / "git.json").unlink()
    elif reason == "missing_inputs":
        (run_dir / "meta" / "inputs.json").unlink()
    elif reason == "changed_resume_inputs":
        (run_dir / "meta" / "inputs_resume.json").write_text(
            json.dumps({"base_model_commit_hash": "different-revision"})
        )
    elif reason in ("changed_resume_source", "dirty_resume_source"):
        attempt = run_dir / "meta" / "resume" / "000001"
        attempt.mkdir(parents=True)
        changed = reason == "changed_resume_source"
        (attempt / "git.json").write_text(
            json.dumps(
                {"commit": "def456" if changed else "abc123", "is_dirty": not changed}
            )
        )
    elif reason == "missing_config":
        (run_dir / "config" / "resolved.json").unlink()
    elif reason == "missing_metrics":
        (run_dir / "metrics" / "train.jsonl").unlink()
    bad = reader.extract_run(run_dir, EXPECTED_COVERAGE)
    assert bad["blocking_reasons"] == {"run": [reason], "metrics": {}}
    metrics = reader.aggregate([good, bad])["metrics"]
    for name in ("train_ppl", "erank_mean", "ppl_ref_wiki"):
        assert metrics[name] == {"status": "withheld", "runs_not_ok": ["bad"]}


@pytest.mark.parametrize("status", ["success", "failed"])
def test_aggregate_does_not_certify_inputs_without_structured_audits(
    status: str,
) -> None:
    run = {
        "run_uid": "unaudited",
        "run_status": status,
        "withheld": [],
        "metrics": {"ppl_ref_wiki": {"status": "ok", "value": 14.0}},
    }
    assert reader.aggregate([run])["metrics"]["ppl_ref_wiki"] == {
        "status": "withheld",
        "runs_not_ok": ["unaudited"],
    }


@pytest.mark.parametrize("values", [(1e308, 1e308), (1.0, 1e200)])
def test_aggregate_arithmetic_overflow_is_nonfinite_not_invalid_json(
    tmp_path: Path, values: tuple[float, float]
) -> None:
    runs = [
        reader.extract_run(
            _make_run(
                tmp_path,
                [*CLEAN_RECORDS, {"step": 1557, "erank_mean": value}],
                name=f"seed{i}",
            ),
            EXPECTED_COVERAGE,
        )
        for i, value in enumerate(values)
    ]
    assert all(run["blocking_reasons"] == {"run": [], "metrics": {}} for run in runs)
    result = reader.aggregate(runs)
    assert result["runs"] == ["seed0", "seed1"]
    metric = result["metrics"]["erank_mean"]
    assert (metric["status"], metric["n"], metric["sample_sd"]) == (
        "nonfinite",
        2,
        None,
    )
    assert metric["mean"] is None or math.isfinite(metric["mean"])
    json.dumps(result, allow_nan=False)


@pytest.mark.parametrize("write_file", [False, True])
def test_cli_nonfinite_observations_are_strict_json_without_editing_sources(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    write_file: bool,
) -> None:
    records = [
        *CLEAN_RECORDS,
        {
            "step": 1560,
            "ood_ppl_ref_wiki": float("nan"),
            "ood_tokens_ref_wiki": float("inf"),
        },
        {"step": 1560, "erank_mean": float("-inf")},
        {"step": 1560, "train_loss_ema": 1000.0, "tokens_seen": float("nan")},
    ]
    run_dir = _make_run(tmp_path, records)
    source = run_dir / "metrics" / "train.jsonl"
    original = source.read_bytes()
    expected = tmp_path / "expected.json"
    expected.write_text(json.dumps(EXPECTED_COVERAGE))
    out_path = tmp_path / "out.json"
    args = [
        "extract_run_metrics.py",
        str(run_dir),
        "--aggregate",
        "--expected-coverage",
        str(expected),
    ]
    if write_file:
        args.extend(["--out", str(out_path)])
    monkeypatch.setattr(sys, "argv", args)
    reader.main()
    text = out_path.read_text() if write_file else capsys.readouterr().out
    result = json.loads(
        text, parse_constant=lambda value: pytest.fail(f"Non-JSON {value}")
    )
    out = result["runs"][0]
    assert out["metrics"]["ppl_ref_wiki"]["native"] == "NaN"
    assert out["metrics"]["ppl_ref_wiki"]["tokens"] == "Infinity"
    assert out["metrics"]["erank_mean"]["native"] == "-Infinity"
    assert out["tokens_seen"] == "NaN"
    assert out["coverage"]["mismatches"]["tokens_seen"]["observed"] == "NaN"
    for name in ("train_ppl", "erank_mean", "ppl_ref_wiki"):
        assert out["metrics"][name]["status"] == "nonfinite"
        assert out["metrics"][name]["value"] is None
        assert result["aggregate"]["metrics"][name]["status"] == "withheld"
    assert source.read_bytes() == original


def test_cli_writes_json(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    run_dir = _make_run(tmp_path)
    expected = tmp_path / "expected.json"
    expected.write_text(json.dumps(EXPECTED_COVERAGE))
    out_path = tmp_path / "out.json"
    monkeypatch.setattr(
        sys,
        "argv",
        ["extract_run_metrics.py", str(run_dir), "--expected-coverage", str(expected),
         "--aggregate", "--out", str(out_path)],
    )  # fmt: skip
    reader.main()
    result = json.loads(out_path.read_text())
    assert result["runs"][0]["coverage"]["status"] == "matches_expected"
    assert result["aggregate"]["metrics"]["erank_mean"]["sample_sd"] is None  # n = 1


def test_no_finite_loss_is_distinct_from_zero_coverage(tmp_path: Path) -> None:
    records = [
        *CLEAN_RECORDS,
        {"event": "nonfinite_loss_skipped", "phase": "ood", "category": "aya_hausa"},
        {
            "step": 1557,
            "ood_loss_aya_hausa": None,
            "ood_ppl_aya_hausa": None,
            "ood_tokens_aya_hausa": 0,
            "ood_status_aya_hausa": "no_finite_loss",
        },
    ]
    result = reader.extract_run(_make_run(tmp_path, records), EXPECTED_COVERAGE)
    probe = result["metrics"]["ppl_aya_hausa"]
    assert (probe["status"], probe["tokens"], probe["value"]) == (
        "no_finite_loss",
        0,
        None,
    )
    assert result["blocking_reasons"] == {
        "run": [],
        "metrics": {"ppl_aya_hausa": ["nonfinite_loss_skipped"]},
    }
    metrics = reader.aggregate([result])["metrics"]
    assert metrics["ppl_aya_hausa"]["status"] == "withheld"
    assert metrics["ppl_ref_wiki"]["status"] == "ok"


def _pinned_metadata() -> tuple[dict, dict]:
    model_pin = "a" * 40
    gsm_pin = "b" * 40
    aya_pin = "c" * 40
    config = {
        **CONFIG,
        "base_model_revision": model_pin,
        "fine_tuning_dataset_id": "mix:openai/gsm8k|CohereLabs/aya_dataset:Hausa",
        "dataset_revisions": {
            "openai/gsm8k": gsm_pin,
            "CohereLabs/aya_dataset": aya_pin,
        },
    }
    inputs = {
        "base_model_requested_revision": model_pin,
        "base_model_commit_hash": model_pin,
        "base_model_revision_status": "resolved",
        "tokenizer_requested_revision": model_pin,
        "tokenizer_commit_hash": model_pin,
        "tokenizer_revision_status": "resolved",
        "hub_datasets": [
            {
                "dataset_id": dataset,
                "repo_id": repo,
                "config_name": subset,
                "requested_split": split,
                "source_split": source_split,
                "requested_revision": revision,
                "resolved_revision": revision,
                "revision_status": "resolved",
                "revision_evidence": {
                    f"hf://datasets/{repo}@{revision}/data.parquet": revision
                },
                "fingerprint": fingerprint,
            }
            for dataset, repo, subset, split, source_split, revision, fingerprint in (
                (
                    "openai/gsm8k",
                    "openai/gsm8k",
                    "main",
                    "train",
                    "train",
                    gsm_pin,
                    "g-train",
                ),
                (
                    "CohereLabs/aya_dataset:Hausa",
                    "CohereLabs/aya_dataset",
                    "default",
                    "train",
                    "train",
                    aya_pin,
                    "a-train",
                ),
                (
                    "CohereLabs/aya_dataset:Hausa",
                    "CohereLabs/aya_dataset",
                    "default",
                    "validation",
                    "test",
                    aya_pin,
                    "a-test",
                ),
            )
        ],
    }
    return config, inputs


@pytest.mark.parametrize(
    "fault",
    [
        "unresolved_model",
        "wrong_tokenizer",
        "missing_split",
        "unresolved_dataset",
        "no_source_evidence",
    ],
)
def test_pinned_metrics_require_positive_input_evidence(
    tmp_path: Path, fault: str
) -> None:
    config, inputs = _pinned_metadata()
    run = _make_run(tmp_path, config=config)
    identity = run / "meta" / "inputs.json"
    identity.write_text(json.dumps(inputs))
    good = reader.extract_run(run, EXPECTED_COVERAGE)
    assert good["input_provenance"]["pin_issues"] == []
    assert reader.aggregate([good])["metrics"]["train_ppl"]["status"] == "ok"

    if fault == "unresolved_model":
        inputs["base_model_commit_hash"] = None
        inputs["base_model_revision_status"] = "unresolved"
    elif fault == "wrong_tokenizer":
        inputs["tokenizer_commit_hash"] = "d" * 40
    elif fault == "missing_split":
        inputs[
            "hub_datasets"
        ].pop()  # Aya train remains, but the logged probe has no evidence.
    elif fault == "unresolved_dataset":
        inputs["hub_datasets"][-1]["resolved_revision"] = None
        inputs["hub_datasets"][-1]["revision_status"] = "unresolved"
    elif fault == "no_source_evidence":
        inputs["hub_datasets"][-1]["revision_evidence"] = {}
    identity.write_text(json.dumps(inputs))
    bad = reader.extract_run(run, EXPECTED_COVERAGE)
    assert bad["blocking_reasons"]["run"] == ["unverified_input_pins"]
    assert bad["input_provenance"]["pin_issues"]
    assert reader.aggregate([bad])["metrics"]["train_ppl"]["status"] == "withheld"


def test_attempt_provenance_distinguishes_unobserved_splits_from_drift(
    tmp_path: Path,
) -> None:
    config, inputs = _pinned_metadata()
    run = _make_run(tmp_path, config=config, resume_count=2)
    (run / "meta" / "inputs.json").write_text(json.dumps(inputs))
    attempt_1 = run / "meta" / "resume" / "000001" / "inputs.json"
    attempt_2 = run / "meta" / "resume" / "000002" / "inputs.json"
    for path, datasets in (
        (attempt_1, inputs["hub_datasets"][:1]),
        (attempt_2, list(reversed(inputs["hub_datasets"]))),
    ):
        path.parent.mkdir(parents=True)
        path.write_text(json.dumps({**inputs, "hub_datasets": datasets}))
    clean = reader.extract_run(run, EXPECTED_COVERAGE)
    rows = clean["input_provenance"]["attempts"]
    assert clean["blocking_reasons"]["run"] == []
    assert rows[1]["unobserved_splits"] == [
        {"dataset_id": "CohereLabs/aya_dataset:Hausa", "requested_split": "train"},
        {"dataset_id": "CohereLabs/aya_dataset:Hausa", "requested_split": "validation"},
    ]
    assert rows[1]["changed_resources"] == rows[2]["changed_resources"] == []

    modified = json.loads(attempt_2.read_text())
    modified["hub_datasets"][0]["fingerprint"] = "different"
    attempt_2.write_text(json.dumps(modified))
    drifted = reader.extract_run(run, EXPECTED_COVERAGE)
    assert drifted["blocking_reasons"]["run"] == ["changed_resume_inputs"]
    assert drifted["input_provenance"]["attempts"][2]["changed_resources"] == [
        "hub:CohereLabs/aya_dataset:Hausa[validation].fingerprint"
    ]
