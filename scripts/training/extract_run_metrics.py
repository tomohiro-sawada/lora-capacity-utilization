#!/usr/bin/env python3
"""Read the paper metrics out of a run's native training log.

Usage:
  uv run scripts/training/extract_run_metrics.py RUN_DIR [RUN_DIR ...] \\
      [--expected-coverage FILE] [--aggregate] [--out FILE]

The trainer already logs everything the paper tables report. This reader only
selects values from ``metrics/train.jsonl`` and says where each came from; it
never edits the log and loads no model.

Extraction rules (the paper's "last logged value" convention):

- Train PPL is ``exp`` of the last ``train_loss_ema``.
- Each probe perplexity is ``ood_ppl_<category>`` at that category's own last
  logged evaluation, with ``ood_tokens_<category>`` from the same record.
- Mean eRank is the last ``erank_mean``, with the number of modules it averages.

"Last" means last in file order. Metrics are logged on different cadences, so
their steps normally differ, and several records can share one step.

A value is reported as ``ok`` only if it is present, finite and backed by tokens.
Anything else is named, never replaced: a non-finite or malformed final value is
not swapped for an earlier good one. Zero-token evaluations are reported as
``zero_coverage`` with no value. Native logs can contain null loss and PPL with
an explicit status or the legacy loss 0 / PPL 1 placeholders. A logged
``no_finite_loss`` status identifies probes with targets but no finite loss.
``withheld`` lists every reason the run should not yet be treated as a clean
measurement. An empty list means "nothing found here", not "reproduced".
``blocking_reasons`` separates run-wide audit failures from metric-specific
ones for aggregation; it does not replace each scalar's extraction status.
Non-finite native observations are represented as strings in the derived JSON
(``NaN``, ``Infinity``, ``-Infinity``); the source files are never changed.
"""
# ruff: noqa: E402  — script sets sys.path before importing from src

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from data.dataset_id_validation import iter_dataset_ids
from data.datasets.provenance import hub_revision_from_source_url
from training.run_layout_compat import (
    get_inputs_path,
    get_metrics_path,
    load_run_config,
)

PAPER_EMA_BETA = 0.99
# The trainer started logging ``nonfinite_loss_skipped`` events with the
# 2026-11-09 screen. Earlier logs cannot show whether batches were skipped.
SKIP_EVENT_FIRST_LOGGED = "2026-11-09"


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _json_safe(value: Any) -> Any:
    """Copy observations into strict JSON without losing non-finite identities."""
    if isinstance(value, float) and not math.isfinite(value):
        if math.isnan(value):
            return "NaN"
        return "Infinity" if value > 0 else "-Infinity"
    if isinstance(value, dict):
        return {key: _json_safe(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_json_safe(item) for item in value]
    return value


def _read_records(path: Path) -> tuple[list[tuple[int, dict[str, Any]]], list[int]]:
    """Return ``(line_number, record)`` pairs and the numbers of unparsable lines."""
    records: list[tuple[int, dict[str, Any]]] = []
    malformed: list[int] = []
    with path.open(encoding="utf-8") as f:
        for line_number, line in enumerate(f, start=1):
            if not line.strip():
                continue
            try:
                # Python's json accepts NaN/Infinity; those stay visible as floats.
                record = json.loads(line)
            except json.JSONDecodeError:
                malformed.append(line_number)
                continue
            if isinstance(record, dict):
                records.append((line_number, record))
            else:
                malformed.append(line_number)
    return records, malformed


def _last_occurrence(
    records: list[tuple[int, dict[str, Any]]], *fields: str
) -> tuple[int, dict[str, Any]] | None:
    for line_number, record in reversed(records):
        if any(field in record for field in fields):
            return line_number, record
    return None


def _scalar(
    records: list[tuple[int, dict[str, Any]]],
    field: str,
    *,
    transform: str | None = None,
) -> dict[str, Any]:
    """Describe the last logged value of ``field`` without falling back."""
    out: dict[str, Any] = {
        "source_field": field,
        "value": None,
        "step": None,
        "line": None,
        "status": "missing",
    }
    if transform is not None:
        out["transform"] = transform
    found = _last_occurrence(records, field)
    if found is None:
        return out
    line_number, record = found
    raw = record[field]
    out.update(
        {
            "step": _json_safe(record.get("step")),
            "line": line_number,
            "native": _json_safe(raw),
        }
    )
    if not _is_number(raw):
        out["status"] = "malformed"
        return out
    try:
        if not math.isfinite(raw):
            out["status"] = "nonfinite"
            return out
        value = math.exp(raw) if transform == "exp" else float(raw)
    except OverflowError:
        out["status"] = "nonfinite"
        return out
    if not math.isfinite(value):
        out["status"] = "nonfinite"
        return out
    out.update({"value": value, "status": "ok"})
    return out


def _probe(records: list[tuple[int, dict[str, Any]]], category: str) -> dict[str, Any]:
    """Probe perplexity and its token coverage from one evaluation record."""
    found = _last_occurrence(
        records,
        f"ood_ppl_{category}",
        f"ood_loss_{category}",
        f"ood_tokens_{category}",
        f"ood_status_{category}",
    )
    # A partial final evaluation must not borrow PPL or tokens from an earlier row,
    # even if both rows share a step. Other categories keep their own cadences.
    out = _scalar([found] if found is not None else [], f"ood_ppl_{category}")
    out["tokens"] = None
    if found is None:
        return out
    line_number, record = found
    out.update({"step": _json_safe(record.get("step")), "line": line_number})
    tokens = record.get(f"ood_tokens_{category}")
    out["tokens"] = _json_safe(tokens)
    native_status = record.get(f"ood_status_{category}")
    if not _is_number(tokens):
        out.update({"value": None, "status": "malformed"})
    elif isinstance(tokens, float) and not math.isfinite(tokens):
        out.update({"value": None, "status": "nonfinite"})
    elif tokens == 0:
        status = (
            "no_finite_loss" if native_status == "no_finite_loss" else "zero_coverage"
        )
        out.update({"value": None, "status": status})
    elif tokens < 0 or native_status in ("zero_coverage", "no_finite_loss"):
        out.update({"value": None, "status": "malformed"})
    elif out["status"] == "ok" and record.get("step") == 0:
        # Only the pre-training baseline was logged; this is not the trained model.
        out["status"] = "baseline_only"
    return out


def _load_json(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return data if isinstance(data, dict) else None


_HubSplit = tuple[str, str]


def _hub_splits(identity: dict[str, Any]) -> dict[_HubSplit, list[dict[str, Any]]]:
    by_split: dict[_HubSplit, list[dict[str, Any]]] = {}
    entries = identity.get("hub_datasets")
    if not isinstance(entries, list):
        return by_split
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        dataset_id, split = entry.get("dataset_id"), entry.get("requested_split")
        if isinstance(dataset_id, str) and isinstance(split, str):
            by_split.setdefault((dataset_id, split), []).append(entry)
    return by_split


def _required_pinned_splits(
    config: dict[str, Any],
    pins: dict[str, str],
    metric_fields: set[str],
) -> set[_HubSplit]:
    """Require evidence for planned pinned streams that contributed a logged measurement."""
    train_dataset = config.get("fine_tuning_dataset_id")
    validation_split = config.get("dataset_split_name_validation", "validation")
    sources = [(train_dataset, config.get("dataset_split_name_train", "train"))]
    if metric_fields & {"baseline/val_tokens", "sft_val_tokens", "val_tokens"}:
        sources.append((train_dataset, validation_split))
    if "control_tokens" in metric_fields:
        sources.append(
            (
                config.get("control_dataset_id"),
                config.get("control_split_name") or validation_split,
            )
        )
    sources.extend(
        (dataset_id, validation_split)
        for category, dataset_id in (config.get("ood_eval_datasets") or {}).items()
        if f"ood_tokens_{category}" in metric_fields
    )
    return {
        (leaf, split)
        for dataset_id, split in sources
        if isinstance(dataset_id, str) and isinstance(split, str)
        for leaf in iter_dataset_ids(dataset_id)
        if leaf.split(":", 1)[0] in pins
    }


def _is_commit(value: Any) -> bool:
    return isinstance(value, str) and re.fullmatch(r"[a-f0-9]{40}", value) is not None


def _pin_matches(requested: Any, resolved: Any, status: Any, pin: Any) -> bool:
    return (
        isinstance(pin, str)
        and bool(pin)
        and not any(c.isspace() for c in pin)
        and requested == pin
        and status == "resolved"
        and _is_commit(resolved)
        and (not _is_commit(pin) or resolved == pin)
    )


def _observe_identity(
    previous: dict[str, Any],
    identity: dict[str, Any],
    datasets: dict[_HubSplit, list[dict[str, Any]]],
) -> list[str]:
    """Compare only the same resources, preserving observations across attempts."""
    observed = [
        (key, identity.get(key))
        for key in (
            "base_model_id",
            "base_model_local_path",
            "base_model_commit_hash",
            "tokenizer_commit_hash",
            "tokenizer_vocab_size",
            "trainable_parameter_dtypes",
            "frozen_parameter_dtypes",
            "package_versions",
        )
    ]
    local = identity.get("local_inputs")
    if isinstance(local, dict):
        observed.extend(
            (f"local:{key}.sha256", info.get("sha256"))
            for key, info in local.items()
            if isinstance(info, dict)
        )
    for (dataset_id, split), entries in datasets.items():
        observed.extend(
            (f"hub:{dataset_id}[{split}].{field}", entry.get(field))
            for entry in entries
            for field in (
                "repo_id",
                "config_name",
                "source_split",
                "requested_revision",
                "resolved_revision",
                "fingerprint",
            )
        )
    changed = set()
    for key, value in observed:
        if value is None:
            continue
        if key in previous and previous[key] != value:
            changed.add(key)
        previous.setdefault(key, value)
    return sorted(changed)


def _audit_input_provenance(
    run_dir: Path,
    original: dict[str, Any] | None,
    config: dict[str, Any],
    resume_count: Any,
    metric_fields: set[str],
) -> dict[str, Any]:
    pin_issues: list[str] = []
    model_pin = config.get("base_model_revision")
    raw_pins = config.get("dataset_revisions")
    pins = raw_pins if isinstance(raw_pins, dict) else {}
    if raw_pins is not None and not isinstance(raw_pins, dict):
        pin_issues.append("dataset_revisions is not a mapping")
    required = _required_pinned_splits(config, pins, metric_fields)
    resume_paths = sorted((run_dir / "meta" / "resume").glob("*/inputs.json"))
    legacy_path = run_dir / "meta" / "inputs_resume.json"
    if legacy_path.is_file():
        resume_paths.insert(0, legacy_path)
    attempts = [(get_inputs_path(run_dir), original)]
    attempts.extend((path, _load_json(path)) for path in resume_paths)
    found = set()
    seen: dict[str, Any] = {}
    attempt_rows = []
    observed_splits = set(required)
    observed_pins = set()
    for path, identity in attempts:
        label = path.relative_to(run_dir).as_posix()
        if identity is None and (model_pin or pins):
            pin_issues.append(f"{label}: missing or unreadable provenance")
        identity = identity or {}
        datasets = _hub_splits(identity)
        observed_splits.update(datasets)
        changes = _observe_identity(seen, identity, datasets)
        if model_pin is not None:
            for prefix in ("base_model", "tokenizer"):
                if not _pin_matches(
                    identity.get(f"{prefix}_requested_revision"),
                    identity.get(f"{prefix}_commit_hash"),
                    identity.get(f"{prefix}_revision_status"),
                    model_pin,
                ):
                    pin_issues.append(f"{label}: unverified {prefix} pin {model_pin!r}")
        for key, entries in datasets.items():
            repo_id = key[0].split(":", 1)[0]
            pin = pins.get(repo_id)
            if pin is None:
                continue
            verified = True
            for entry in entries:
                resolved = entry.get("resolved_revision")
                evidence = entry.get("revision_evidence")
                if (
                    entry.get("repo_id") != repo_id
                    or not _pin_matches(
                        entry.get("requested_revision"),
                        resolved,
                        entry.get("revision_status"),
                        pin,
                    )
                    or not isinstance(evidence, dict)
                    or not evidence
                    or any(
                        commit != resolved
                        or hub_revision_from_source_url(repo_id, url) != resolved
                        for url, commit in evidence.items()
                    )
                ):
                    verified = False
            if verified:
                found.add(key)
                observed_pins.add(repo_id)
            else:
                pin_issues.append(f"{label}: unverified {key[0]} pin for {key[1]!r}")
        attempt_rows.append((label, set(datasets), changes))
    if (model_pin or pins) and isinstance(resume_count, int):
        for attempt in range(1, resume_count + 1):
            path = get_inputs_path(run_dir, attempt)
            if path not in resume_paths:
                pin_issues.append(f"{path.relative_to(run_dir)}: missing provenance")
    for dataset_id, split in sorted(required - found):
        pin_issues.append(f"{dataset_id}: no verified provenance for {split!r}")
    for repo_id in sorted(pins.keys() - observed_pins):
        pin_issues.append(f"{repo_id}: no verified provenance")
    return {
        "pin_issues": pin_issues,
        "attempts": [
            {
                "path": label,
                "changed_resources": changes,
                "unobserved_splits": [
                    {"dataset_id": dataset_id, "requested_split": split}
                    for dataset_id, split in sorted(observed_splits - keys)
                ],
            }
            for label, keys, changes in attempt_rows
        ],
    }


def extract_run(
    run_dir: Path, expected_coverage: dict[str, Any] | None = None
) -> dict[str, Any]:
    """Extract paper metrics and provenance from one run directory."""
    run_dir = Path(run_dir)
    withheld: list[str] = []
    run_reasons: list[str] = []
    metric_reasons: dict[str, list[str]] = {}
    out: dict[str, Any] = {
        "run_dir": str(run_dir),
        "run_uid": run_dir.name,
        "blocking_reasons": {"run": run_reasons, "metrics": metric_reasons},
    }

    meta = _load_json(run_dir / "meta" / "run.json")
    status = meta.get("status") if meta else None
    out["run_status"] = status
    out["pretty_name"] = meta.get("pretty_name") if meta else None
    out["resume_count"] = meta.get("resume_count") if meta else None
    if status != "success":
        run_reasons.append("unsuccessful_run")
        withheld.append(f"run status is {status!r}, not 'success'")

    try:
        config = load_run_config(run_dir)
    except (FileNotFoundError, json.JSONDecodeError):
        config = None
        run_reasons.append("missing_config")
        withheld.append("resolved config is missing or unreadable")
    if config is not None:
        canonical = json.dumps(config, sort_keys=True).encode("utf-8")
        out["config"] = {
            "sha256": hashlib.sha256(canonical).hexdigest(),
            **{
                key: config.get(key)
                for key in (
                    "base_model_id",
                    "base_model_revision",
                    "fine_tuning_dataset_id",
                    "dataset_revisions",
                    "adaptation_method",
                    "adapter_type",
                    "lora_rank",
                    "lora_alpha",
                    "rank_penalty_type",
                    "rank_penalty_weight",
                    "rank_penalty_start_step",
                    "rank_penalty_warmup_steps",
                    "random_seed",
                    "loss_ema_beta",
                )
            },
        }
        if config.get("loss_ema_beta") != PAPER_EMA_BETA:
            metric_reasons["train_ppl"] = ["nonstandard_ema_beta"]
            withheld.append(
                f"loss_ema_beta is {config.get('loss_ema_beta')!r}; "
                f"Train PPL is defined with {PAPER_EMA_BETA}"
            )
    else:
        out["config"] = None

    out["source"] = _load_json(run_dir / "meta" / "git.json")
    if not out["source"] or not out["source"].get("commit"):
        run_reasons.append("missing_source_commit")
        withheld.append("source commit is not recorded")
    elif out["source"].get("is_dirty"):
        run_reasons.append("dirty_source")
        withheld.append("source tree was dirty; the commit does not identify it")
    # A resume records its own source under meta/resume/<count>/git.json. The
    # endpoint then depends on every attempt's source, not only the original.
    resume_sources = {
        path.parent.name: _load_json(path)
        for path in sorted((run_dir / "meta" / "resume").glob("*/git.json"))
    }
    if resume_sources:
        out["resume_sources"] = resume_sources
        original_commit = (out["source"] or {}).get("commit")
        if any(
            not source or source.get("commit") != original_commit
            for source in resume_sources.values()
        ):
            run_reasons.append("changed_resume_source")
            withheld.append("a resume ran from a different or unrecorded source commit")
        elif any(source.get("is_dirty") for source in resume_sources.values()):
            run_reasons.append("dirty_resume_source")
            withheld.append("a resume ran from a dirty source tree")
    out["inputs"] = _load_json(get_inputs_path(run_dir))
    if out["inputs"] is None:
        run_reasons.append("missing_inputs")
        withheld.append("input identity (meta/inputs.json) is not recorded")
    metrics_path = get_metrics_path(run_dir)
    out["metrics_path"] = str(metrics_path)
    if not metrics_path.is_file():
        run_reasons.append("missing_metrics")
        withheld.append("metrics log is missing")
        out.update({"metrics": {}, "withheld": withheld})
        return _json_safe(out)
    records, malformed = _read_records(metrics_path)
    out["malformed_lines"] = malformed
    if malformed:
        run_reasons.append("malformed_metrics")
        withheld.append(f"{len(malformed)} unparsable metric line(s)")

    input_audit = _audit_input_provenance(
        run_dir,
        out["inputs"],
        config or {},
        out["resume_count"],
        {key for _line, record in records for key in record},
    )
    out["input_provenance"] = input_audit
    if any(attempt["changed_resources"] for attempt in input_audit["attempts"]):
        run_reasons.append("changed_resume_inputs")
        withheld.append("input provenance records disagree for an observed resource")
    if input_audit["pin_issues"]:
        run_reasons.append("unverified_input_pins")
        withheld.append("explicit input pins lack matching resolved evidence")

    resume_events = [r for _n, r in records if r.get("event") == "resume"]
    out["resume_events"] = len(resume_events)
    skips: dict[str, int] = {}
    for _n, record in records:
        if record.get("event") == "nonfinite_loss_skipped":
            key = str(record.get("phase"))
            if record.get("category") is not None:
                key = f"{key}:{record['category']}"
            skips[key] = skips.get(key, 0) + 1
            if skips[key] == 1:
                phase = record.get("phase")
                category = record.get("category")
                if phase == "ood" and category is not None:
                    metric_reasons.setdefault(f"ppl_{category}", []).append(
                        "nonfinite_loss_skipped"
                    )
                elif phase in ("validation", "control"):
                    # These losses are not paper metrics extracted by this reader.
                    metric_reasons.setdefault(f"{phase}_loss", []).append(
                        "nonfinite_loss_skipped"
                    )
                else:
                    # Training changes the model; an unscoped event cannot safely
                    # be attributed to just one probe either.
                    run_reasons.append("nonfinite_loss_skipped")
    out["nonfinite_loss_skipped"] = skips
    if skips:
        withheld.append(f"non-finite losses were skipped: {skips}")
    created = str(meta.get("created_at", "")) if meta else ""
    out["skip_events_were_logged_when_run"] = bool(
        created and created[:10] >= SKIP_EVENT_FIRST_LOGGED
    )
    if not out["skip_events_were_logged_when_run"]:
        run_reasons.append("unaudited_skip_events")
        withheld.append(
            "run predates (or does not date) skipped-loss logging; "
            "absence of skip events does not show none occurred"
        )

    metrics: dict[str, Any] = {}
    metrics["train_ppl"] = _scalar(records, "train_loss_ema", transform="exp")
    train = _last_occurrence(records, "train_loss_ema")
    out["final_step"] = train[1].get("step") if train else None
    out["tokens_seen"] = train[1].get("tokens_seen") if train else None

    erank = _scalar(records, "erank_mean")
    found = _last_occurrence(records, "erank_mean")
    if found is not None:
        erank["modules"] = sum(
            1
            for key in found[1]
            if key.startswith("erank_")
            and key not in ("erank_mean", "erank_median", "erank_max")
        )
    is_dense = bool(config) and config.get("adaptation_method") == "ff"
    if is_dense:
        # Dense rank diagnostics measure W_t minus the weights at trainer start.
        # After a resume that reference is the resumed checkpoint, not W_0.
        erank["reference"] = "weights at trainer construction"
        if resume_events or (out["resume_count"] or 0) > 0:
            erank["status"] = "unverified_reference_after_resume"
            erank["value"] = None
    else:
        erank["reference"] = "accumulated adapter update"
    metrics["erank_mean"] = erank

    categories = set((config or {}).get("ood_eval_datasets") or {})
    for _n, record in records:
        categories.update(
            key[len(prefix) :]
            for key in record
            for prefix in ("ood_ppl_", "ood_loss_", "ood_tokens_", "ood_status_")
            if key.startswith(prefix)
        )
    for category in sorted(categories):
        metrics[f"ppl_{category}"] = _probe(records, category)

    params = _last_occurrence(records, "params/trainable")
    out["params_trainable"] = params[1].get("params/trainable") if params else None

    for name, metric in metrics.items():
        if metric["status"] != "ok":
            withheld.append(f"{name}: {metric['status']}")

    if expected_coverage is None:
        run_reasons.append("unaudited_coverage")
        out["coverage"] = {"status": "unaudited"}
        withheld.append("token coverage was not checked against expected counts")
    else:
        probe_counts = {
            f"tokens_{name[len('ppl_') :]}": name
            for name in metrics
            if name.startswith("ppl_")
        }
        observed = {
            "final_step": out["final_step"],
            "tokens_seen": out["tokens_seen"],
            "params_trainable": out["params_trainable"],
            **{key: metrics[name].get("tokens") for key, name in probe_counts.items()},
        }
        mismatches = {
            key: {"expected": want, "observed": observed.get(key)}
            for key, want in expected_coverage.items()
            if observed.get(key) != want
        }
        out["coverage"] = {
            "status": "mismatch" if mismatches else "matches_expected",
            "mismatches": mismatches,
        }
        if mismatches:
            for key in mismatches:
                if key in probe_counts:
                    metric_reasons.setdefault(probe_counts[key], []).append(
                        "coverage_mismatch"
                    )
                elif "coverage_mismatch" not in run_reasons:
                    run_reasons.append("coverage_mismatch")
            withheld.append(f"coverage differs from expected: {sorted(mismatches)}")

    out["metrics"] = metrics
    out["withheld"] = withheld
    return _json_safe(out)


def aggregate(runs: list[dict[str, Any]]) -> dict[str, Any]:
    """Mean and sample standard deviation (n-1) over exactly the given runs.

    A metric requires an ``ok`` scalar, successful run and no applicable audit
    blockers in every run. Missing structured audits cannot certify a run. The
    human-readable ``withheld`` list is deliberately not an aggregation predicate:
    an unavailable probe must not invalidate unrelated metrics.
    """
    names = sorted({name for run in runs for name in run.get("metrics", {})})
    out: dict[str, Any] = {"runs": [run["run_uid"] for run in runs], "metrics": {}}
    for name in names:
        bad = [
            run["run_uid"]
            for run in runs
            if run.get("run_status") != "success"
            or "blocking_reasons" not in run
            or run["blocking_reasons"]["run"]
            or run["blocking_reasons"]["metrics"].get(name)
            or run.get("metrics", {}).get(name, {}).get("status") != "ok"
        ]
        if bad:
            out["metrics"][name] = {"status": "withheld", "runs_not_ok": bad}
            continue
        values = [run["metrics"][name]["value"] for run in runs]
        n = len(values)
        mean = sum(values) / n
        try:
            sd = (
                math.sqrt(sum((v - mean) ** 2 for v in values) / (n - 1))
                if n > 1
                else None
            )
        except OverflowError:
            sd = math.inf
        finite_mean = math.isfinite(mean)
        finite_sd = sd is None or math.isfinite(sd)
        out["metrics"][name] = {
            "status": "ok" if finite_mean and finite_sd else "nonfinite",
            "n": n,
            "mean": mean if finite_mean else None,
            "sample_sd": sd if finite_sd else None,
        }
    return out


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Extract paper metrics from native training logs."
    )
    parser.add_argument("run_dirs", nargs="+", type=Path)
    parser.add_argument(
        "--expected-coverage",
        type=Path,
        default=None,
        help=(
            "JSON object of audited counts for this recipe, e.g. "
            '{"final_step": 1557, "tokens_ref_wiki": 10220}. '
            "Without it coverage is reported as unaudited."
        ),
    )
    parser.add_argument(
        "--aggregate",
        action="store_true",
        help="Also report mean and sample SD over exactly the listed runs.",
    )
    parser.add_argument("--out", type=Path, default=None, help="Write JSON here.")
    args = parser.parse_args()

    expected = None
    if args.expected_coverage is not None:
        expected = json.loads(args.expected_coverage.read_text(encoding="utf-8"))
    runs = [extract_run(run_dir, expected) for run_dir in args.run_dirs]
    result: dict[str, Any] = {"runs": runs}
    if args.aggregate:
        result["aggregate"] = aggregate(runs)
    text = json.dumps(result, indent=2, sort_keys=True, allow_nan=False)
    if args.out is not None:
        args.out.write_text(text + "\n", encoding="utf-8")
    else:
        print(text)


if __name__ == "__main__":
    main()
