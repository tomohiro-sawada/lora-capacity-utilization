"""Source identity reported by the Hub dataset objects used for training or evaluation."""

from __future__ import annotations

import re
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
from typing import Any


_active_records: ContextVar[list[dict[str, Any]] | None] = ContextVar(
    "hub_dataset_provenance", default=None
)


@contextmanager
def capture_hub_dataset_provenance(
    records: list[dict[str, Any]],
) -> Iterator[None]:
    """Collect actual lazy provider loads in the current single-run process."""
    token = _active_records.set(records)
    try:
        yield
    finally:
        _active_records.reset(token)


def hub_revision_from_source_url(repo_id: str, url: str) -> str | None:
    """Extract a full commit only from a source URL for this Hub repository."""
    for prefix in (
        f"hf://datasets/{repo_id}@",
        f"https://huggingface.co/datasets/{repo_id}/resolve/",
    ):
        if url.startswith(prefix):
            commit = url[len(prefix) :].split("/", 1)[0]
            if re.fullmatch(r"[0-9a-f]{40}", commit):
                return commit
    return None


def record_hub_dataset_load(
    dataset: Any,
    *,
    dataset_id: str,
    repo_id: str,
    config_name: str,
    requested_split: str,
    source_split: str,
    requested_revision: str | None,
) -> None:
    records = _active_records.get()
    if records is None and requested_revision is None:
        return

    # Prepared Arrow cache directory names and dataset fingerprints are not
    # Hub revisions. The source URLs in DatasetInfo can identify original bytes.
    checksums = getattr(getattr(dataset, "info", None), "download_checksums", None)
    revision_evidence = (
        {
            url: commit
            for url in checksums
            if isinstance(url, str)
            and (commit := hub_revision_from_source_url(repo_id, url))
        }
        if isinstance(checksums, Mapping)
        else {}
    )

    observed = set(revision_evidence.values())
    if (
        requested_revision is not None
        and re.fullmatch(r"[0-9a-f]{40}", requested_revision)
        and observed
        and observed != {requested_revision}
    ):
        raise ValueError(
            f"{repo_id} requested revision {requested_revision}, but the loaded dataset "
            f"identifies source revisions {sorted(observed)} for split {source_split!r}"
        )

    if records is None:
        return
    cached_files = []
    for item in getattr(dataset, "cache_files", ()):
        path = Path(item["filename"]).resolve()
        try:
            size = path.stat().st_size
        except OSError:
            size = None
        cached_files.append({"path": str(path), "size_bytes": size})
    revision = next(iter(observed)) if len(observed) == 1 else None
    record = {
        "dataset_id": dataset_id,
        "repo_id": repo_id,
        "config_name": config_name,
        "requested_split": requested_split,
        "source_split": source_split,
        "requested_revision": requested_revision,
        "resolved_revision": revision,
        "revision_status": "resolved" if revision is not None else "unresolved",
        "revision_evidence": revision_evidence,
        "fingerprint": getattr(dataset, "_fingerprint", None),
        "cached_files": cached_files,
        "source_row_count": getattr(dataset, "num_rows", None),
    }
    if record not in records:
        records.append(record)
