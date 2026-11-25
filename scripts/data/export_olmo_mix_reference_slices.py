#!/usr/bin/env python3
"""Export fixed JSONL slices from ``allenai/olmo-mix-1124`` for trainer OOD loss.

Writes one JSON object per line with a ``text`` field (required by
``local_jsonl:`` sources in ``data/dataset_loader.py``). Selection is
deterministic given ``--revision``, ``--seed``, ``--shuffle-buffer-size`` and
``--num-documents``.

Example::

    uv run scripts/data/export_olmo_mix_reference_slices.py \\
        --revision 99ee6aaace88779d1ef099d36251b91101c1679b \\
        --out-dir artifacts/datasets/reference \\
        --num-documents 2000 \\
        --seed 0

This produces (by default) ``wiki`` and ``starcoder`` configs from the train
split. Pass a commit hash as ``--revision``; the default ``main`` follows the
dataset's moving head. Use ``--subsets`` to override config names if the
revision names them differently.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import re
import tempfile
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from importlib.metadata import version
from pathlib import Path
from typing import Any

from datasets import load_dataset_builder
from huggingface_hub import HfApi, hf_hub_url


# Hub config names (lowercase for olmo-mix-1124); see dataset card / builder_configs.
DEFAULT_SUBSETS = ("wiki", "starcoder")
DEFAULT_REPO = "allenai/olmo-mix-1124"
DEFAULT_SPLIT = "train"
TEXT_FIELD_CANDIDATES = ("text", "content", "document", "body")


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--repo-id",
        default=DEFAULT_REPO,
        help=f"Hugging Face dataset repo id (default: {DEFAULT_REPO!r}).",
    )
    p.add_argument(
        "--revision",
        default="main",
        help="Hub dataset commit, tag, or branch to resolve before streaming (default: main).",
    )
    p.add_argument(
        "--subsets",
        nargs="+",
        default=list(DEFAULT_SUBSETS),
        help=(
            "Dataset config names to export (default: wiki starcoder). "
            "Must match the Hub config names for this dataset."
        ),
    )
    p.add_argument(
        "--split",
        default=DEFAULT_SPLIT,
        help=f"Split to stream (default: {DEFAULT_SPLIT!r}).",
    )
    p.add_argument(
        "--num-documents",
        type=int,
        default=2000,
        help="Number of documents to write per subset after shuffle.",
    )
    p.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Shuffle seed for deterministic subset selection.",
    )
    p.add_argument(
        "--shuffle-buffer-size",
        type=int,
        default=50_000,
        help="Buffer size for streaming shuffle (larger = better shuffle quality).",
    )
    p.add_argument(
        "--out-dir",
        type=Path,
        default=Path("artifacts/datasets/reference"),
        help="Directory for *.jsonl and metadata.json files.",
    )
    p.add_argument(
        "--text-field",
        default=None,
        help=(
            "Row field to use as document text. If omitted, auto-detect from "
            f"{TEXT_FIELD_CANDIDATES}."
        ),
    )
    p.add_argument(
        "--cache-dir",
        type=str,
        default=None,
        help="Optional HF datasets cache directory.",
    )
    p.add_argument(
        "--tmp-dir",
        type=Path,
        default=None,
        help=(
            "Directory for staging output files before atomic publication "
            "(default: --out-dir; both directories must be on the same filesystem)."
        ),
    )
    return p.parse_args()


def _detect_text_field(sample: dict[str, Any], explicit: str | None) -> str:
    if explicit:
        if explicit not in sample:
            raise KeyError(
                f"--text-field {explicit!r} not in row keys: {sorted(sample.keys())}"
            )
        return explicit
    for key in TEXT_FIELD_CANDIDATES:
        if key in sample and sample[key] is not None:
            val = sample[key]
            if isinstance(val, str) and val.strip():
                return key
    raise KeyError(
        "Could not find a non-empty text field; tried "
        f"{TEXT_FIELD_CANDIDATES}. Keys: {sorted(sample.keys())}"
    )


def _row_to_jsonl_obj(row: dict[str, Any], text_field: str) -> dict[str, str]:
    raw = row.get(text_field)
    if raw is None:
        raise ValueError(f"Row missing text field {text_field!r}")
    text = str(raw)
    if not text.strip():
        raise ValueError("Empty text after string conversion")
    return {"text": text}


def _output_paths(
    out_dir: Path, subset: str, split: str, num_documents: int, seed: int
) -> tuple[Path, Path]:
    safe_subset = subset.replace("/", "_").lower()
    filename = f"olmo_mix_1124_{safe_subset}_{split}_n{num_documents}_seed{seed}.jsonl"
    if any(char in filename for char in ("/", "\\", "\0")):
        raise ValueError(f"Subset and split must form a single filename: {filename!r}")
    return out_dir / filename, out_dir / f"{filename}.metadata.json"


def _check_destinations(paths: list[Path]) -> None:
    if len(set(paths)) != len(paths):
        raise ValueError("Multiple exports resolve to the same output path")
    for path in paths:
        if os.path.lexists(path):
            raise FileExistsError(f"Export target already exists: {path}")


def _iter_shuffled_head(
    *,
    repo_id: str,
    resolved_revision: str,
    subset: str,
    split: str,
    seed: int,
    shuffle_buffer_size: int,
    cache_dir: str | None,
    num_documents: int,
) -> Iterable[dict[str, Any]]:
    builder = load_dataset_builder(
        repo_id,
        subset,
        revision=resolved_revision,
        cache_dir=cache_dir,
    )
    expected_base_path = hf_hub_url(
        repo_id, "", repo_type="dataset", revision=resolved_revision
    ).rstrip("/")
    # Datasets can fall back to a local or cached builder with no matching pin.
    if builder.base_path != expected_base_path:
        raise RuntimeError(
            f"Could not verify {repo_id!r} at {resolved_revision} for subset {subset!r}: "
            f"builder base path is {builder.base_path!r}"
        )
    files_by_split = getattr(builder.config, "data_files", None) or {}
    shards = files_by_split.get(split, ())
    approved_prefixes = (
        f"hf://datasets/{repo_id}@{resolved_revision}/",
        f"{expected_base_path}/",
    )
    if not shards or any(
        not isinstance(shard, str) or not shard.startswith(approved_prefixes)
        for shard in shards
    ):
        raise RuntimeError(
            f"Could not verify the shards for {repo_id!r} subset {subset!r}, "
            f"split {split!r}, at commit {resolved_revision}"
        )
    ds = builder.as_streaming_dataset(split=split)
    shuffled = ds.shuffle(seed=seed, buffer_size=shuffle_buffer_size)
    return shuffled.take(num_documents)


@contextmanager
def _stage_output(out_path: Path, tmp_dir: Path) -> Iterator[Path]:
    with tempfile.NamedTemporaryFile(
        dir=tmp_dir, prefix="olmo_ref_", delete=False
    ) as file:
        staged = Path(file.name)
    try:
        yield staged
        # A hard link publishes the complete file and fails if a target appeared
        # since the preflight check. Both directories must be on the same filesystem.
        out_path.hardlink_to(staged)
    finally:
        staged.unlink()


def _atomic_write_jsonl(
    *,
    rows: Iterable[dict[str, Any]],
    out_path: Path,
    tmp_dir: Path,
) -> tuple[int, str]:
    n_written = 0
    digest = hashlib.sha256()
    with _stage_output(out_path, tmp_dir) as staged:
        with staged.open("wb") as file:
            for row in rows:
                record = (json.dumps(row, ensure_ascii=False) + "\n").encode("utf-8")
                file.write(record)
                digest.update(record)
                n_written += 1
        if n_written == 0:
            raise RuntimeError(f"No rows streamed for export {out_path.name!r}")
    return n_written, digest.hexdigest()


def _write_metadata(path: Path, tmp_dir: Path, metadata: dict[str, Any]) -> None:
    with _stage_output(path, tmp_dir) as staged:
        staged.write_text(
            json.dumps(metadata, indent=2, sort_keys=True), encoding="utf-8"
        )


def export_one_subset(
    *,
    source: dict[str, Any],
    subset: str,
    num_documents: int,
    cache_dir: str | None,
    text_field: str | None,
    out_path: Path,
    meta_path: Path,
    tmp_dir: Path,
) -> dict[str, Any]:
    """Stream, shuffle and take N rows, then publish JSONL and metadata."""
    row_iter = _iter_shuffled_head(
        repo_id=source["repo_id"],
        resolved_revision=source["resolved_revision"],
        subset=subset,
        split=source["split"],
        seed=source["seed"],
        shuffle_buffer_size=source["shuffle_buffer_size"],
        cache_dir=cache_dir,
        num_documents=num_documents,
    )
    detected_field = None

    def normalized_rows() -> Iterable[dict[str, str]]:
        nonlocal detected_field
        for row in row_iter:
            record = dict(row)
            if detected_field is None:
                detected_field = _detect_text_field(record, text_field)
            yield _row_to_jsonl_obj(record, detected_field)

    n_written, sha256 = _atomic_write_jsonl(
        rows=normalized_rows(),
        out_path=out_path,
        tmp_dir=tmp_dir,
    )
    meta = {
        **source,
        "subset": subset,
        "num_documents_requested": num_documents,
        "num_documents_written": n_written,
        "text_field_used": detected_field,
        "jsonl_path": str(out_path),
        "jsonl_sha256": sha256,
    }
    _write_metadata(meta_path, tmp_dir, meta)
    return meta


def main() -> int:
    args = _parse_args()
    if args.num_documents < 1:
        raise SystemExit("--num-documents must be >= 1")
    if args.shuffle_buffer_size < 1:
        raise SystemExit("--shuffle-buffer-size must be >= 1")

    out_dir = args.out_dir.resolve()
    tmp_dir = args.tmp_dir.resolve() if args.tmp_dir is not None else out_dir
    summary_path = out_dir / f"olmo_mix_export_summary_seed{args.seed}.json"
    try:
        paths = [
            _output_paths(out_dir, subset, args.split, args.num_documents, args.seed)
            for subset in args.subsets
        ]
        _check_destinations([summary_path, *(path for pair in paths for path in pair)])
    except (ValueError, FileExistsError) as exc:
        raise SystemExit(str(exc)) from exc

    resolved_revision = HfApi().dataset_info(args.repo_id, revision=args.revision).sha
    if (
        not resolved_revision
        or not re.fullmatch(r"[0-9a-f]{40}", resolved_revision)
        or (
            re.fullmatch(r"[0-9a-f]{40}", args.revision)
            and resolved_revision != args.revision
        )
    ):
        raise SystemExit(
            f"Could not resolve a Hub commit for {args.repo_id}@{args.revision}"
        )

    source = {
        "repo_id": args.repo_id,
        "requested_revision": args.revision,
        "resolved_revision": resolved_revision,
        "split": args.split,
        "seed": args.seed,
        "shuffle_buffer_size": args.shuffle_buffer_size,
        "selection": "streaming_shuffle_then_take",
        "versions": {
            "python": platform.python_version(),
            "datasets": version("datasets"),
            "huggingface_hub": version("huggingface_hub"),
            "numpy": version("numpy"),
            "pyarrow": version("pyarrow"),
        },
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    all_meta: dict[str, Any] = {
        **source,
        "subsets": args.subsets,
        "num_documents": args.num_documents,
        "exports": [],
    }
    for subset, (out_path, meta_path) in zip(args.subsets, paths, strict=True):
        meta = export_one_subset(
            source=source,
            subset=subset,
            num_documents=args.num_documents,
            cache_dir=args.cache_dir,
            text_field=args.text_field,
            out_path=out_path,
            meta_path=meta_path,
            tmp_dir=tmp_dir,
        )
        print(f"OK {subset}: wrote {meta['num_documents_written']} -> {out_path}")
        all_meta["exports"].append(meta)

    _write_metadata(summary_path, tmp_dir, all_meta)
    print(f"Summary: {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
