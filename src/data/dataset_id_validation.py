"""Validate ``fine_tuning_dataset_id`` strings without loading HF data or models.

Centralizes allowlists and mixture shape checks so
:class:`training.run_config.RunConfig` and :mod:`data.dataset_loader` stay
consistent and fail fast on typos (e.g. unknown Aya language).
"""

from __future__ import annotations

from collections.abc import Iterator

_MIX_PREFIX = "mix:"

_WMT19_SUBSETS: frozenset[str] = frozenset({"cs-en", "fr-de", "de-en"})

_AYA_DATASET_PREFIX = "CohereLabs/aya_dataset:"
_AYA_ALLOWED_LANGUAGES: frozenset[str] = frozenset({"Hausa", "Indonesian", "Kurdish"})

# Human-facing ordering (stable docs / error messages); keep in sync with dispatch.
_SUPPORTED_DATASET_IDS: tuple[str, ...] = (
    "openai/gsm8k",
    "wmt/wmt19:cs-en",
    "wmt/wmt19:fr-de",
    "wmt/wmt19:de-en",
    "CohereLabs/aya_dataset:Hausa",
    "CohereLabs/aya_dataset:Indonesian",
    "CohereLabs/aya_dataset:Kurdish",
)


def supported_fine_tuning_dataset_ids() -> tuple[str, ...]:
    """Return the canonical list of built-in HF-backed ids (excludes dynamic prefixes)."""
    return _SUPPORTED_DATASET_IDS


def _parse_kv_tail(parts: list[str]) -> dict[str, str]:
    out: dict[str, str] = {}
    for raw in parts:
        seg = raw.strip()
        if not seg:
            continue
        if "=" not in seg:
            raise ValueError(
                f"Invalid optional segment in mix spec (expected key=value): {seg!r}"
            )
        k, v = seg.split("=", 1)
        out[k.strip()] = v.strip()
    return out


def _validate_shuffle_kv(kv: dict[str, str]) -> None:
    """Validate ``seed`` / ``shuffle_buffer`` optional segments for mixtures."""
    if "shuffle_buffer" in kv:
        raw = kv["shuffle_buffer"].strip().lower()
        if raw not in ("", "none", "0"):
            buf = int(raw)
            if buf < 1:
                raise ValueError("shuffle_buffer must be >= 1 when set")
    if "seed" in kv and kv["seed"].strip() != "":
        int(kv["seed"])  # raises if invalid


def iter_dataset_ids(dataset_id: str) -> Iterator[str]:
    """Yield the leaf ids in a validated dataset specification."""
    dataset_id = dataset_id.strip()
    if dataset_id.startswith(_MIX_PREFIX):
        for child in _mix_children(dataset_id):
            yield from iter_dataset_ids(child)
    else:
        yield dataset_id


def _mix_children(dataset_id: str) -> list[str]:
    head = dataset_id[len(_MIX_PREFIX) :].split("::", 1)[0]
    return [child.strip() for child in head.split("|") if child.strip()]


def _validate_mix_shape(dataset_id: str) -> None:
    """Validate ``mix:<id1>|<id2>|...[::weights=...][::seed=...][::shuffle_buffer=...]``."""
    rest = dataset_id[len(_MIX_PREFIX) :].strip()
    if not rest:
        raise ValueError(f"mix: requires at least one child dataset id: {dataset_id!r}")
    parts = rest.split("::")
    children = _mix_children(dataset_id)
    if not children:
        raise ValueError(
            f"mix: must list at least one child dataset id: {dataset_id!r}"
        )
    kv = _parse_kv_tail(parts[1:]) if len(parts) > 1 else {}
    allowed_keys = frozenset({"weights", "seed", "shuffle_buffer"})
    for k in kv:
        if k not in allowed_keys:
            raise ValueError(
                f"mix: unknown option {k!r} in {dataset_id!r}. "
                f"Allowed: {', '.join(sorted(allowed_keys))}"
            )
    _validate_shuffle_kv(kv)
    if "weights" in kv and kv["weights"].strip():
        weight_parts = [p.strip() for p in kv["weights"].split(",") if p.strip()]
        if len(weight_parts) != len(children):
            raise ValueError(
                f"mix: weights count must match number of child datasets "
                f"({len(weight_parts)} != {len(children)}): {dataset_id!r}"
            )
        for wp in weight_parts:
            w = float(wp)
            if w <= 0.0:
                raise ValueError(
                    f"mix: weights must be positive, got {w!r} in {dataset_id!r}"
                )
    for child in children:
        validate_fine_tuning_dataset_id(child)


def validate_fine_tuning_dataset_id(dataset_id: str) -> None:
    """Raise ``ValueError`` if ``dataset_id`` is not a recognized training dataset id.

    Does not load Hugging Face datasets, models, or local JSONL contents.
    Local path segments must be non-empty; file existence is checked by the
    data preflights, not here.
    """
    ds = dataset_id.strip()
    if not ds:
        raise ValueError("fine_tuning_dataset_id must be a non-empty string")

    if ds.startswith("local_jsonl:"):
        rest = ds[len("local_jsonl:") :].strip()
        if not rest:
            raise ValueError("local_jsonl: requires a non-empty path")
        return
    if ds.startswith("local_messages_jsonl:"):
        rest = ds[len("local_messages_jsonl:") :].strip()
        if not rest:
            raise ValueError("local_messages_jsonl: requires a non-empty path")
        return

    if ds == "openai/gsm8k":
        return

    if ds.startswith("wmt/wmt19:"):
        subset = ds.split(":", maxsplit=1)[1].strip()
        if subset not in _WMT19_SUBSETS:
            raise ValueError(
                f"Unknown wmt/wmt19 subset {subset!r} in {ds!r}. "
                f"Allowed: {', '.join(sorted(_WMT19_SUBSETS))}"
            )
        return

    if ds.startswith(_AYA_DATASET_PREFIX):
        language = ds[len(_AYA_DATASET_PREFIX) :].strip()
        if not language:
            raise ValueError(
                f"Aya dataset id must be {_AYA_DATASET_PREFIX}<Language>, got {ds!r}"
            )
        if language not in _AYA_ALLOWED_LANGUAGES:
            raise ValueError(
                f"Unknown Aya language {language!r} in {ds!r}. "
                f"Allowed: {', '.join(sorted(_AYA_ALLOWED_LANGUAGES))}"
            )
        return

    if ds.startswith(_MIX_PREFIX):
        _validate_mix_shape(ds)
        return

    raise ValueError(
        f"Unknown fine_tuning_dataset_id: {ds!r}. "
        f"Supported built-ins: {', '.join(_SUPPORTED_DATASET_IDS)}, "
        "or local_jsonl:<path> (JSON with text field), "
        "or local_messages_jsonl:<path> (JSON with messages list), "
        "or mix:<id1>|<id2>|...[::weights=w1,w2,...][::seed=N][::shuffle_buffer=M|none|0]"
    )
