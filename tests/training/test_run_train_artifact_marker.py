from __future__ import annotations

import json
from pathlib import Path

from training.run_artifact_marker import (
    ARTIFACT_MARKER_META_KEY,
    RunArtifactMarker,
    marker_dict_from_metadata,
)
from training.run_paths import RunPaths, write_run_meta

DISPOSABLE_PURPOSE = "disposable_smoke_run"
DISPOSABLE_SENTINEL = "disposable_smoke_run_do_not_keep"


def test_write_run_meta_records_artifact_marker(
    tmp_path: Path,
) -> None:
    run_paths = RunPaths(
        output_root=tmp_path / "artifacts" / "training",
        run_uid="20260512T030000Z_abcd1234__disposable_smoke_run_do_not_keep",
        pretty_name="disposable_smoke",
    )
    run_paths.mkdirs()

    marker = RunArtifactMarker(
        purpose=DISPOSABLE_PURPOSE,
        sentinel=DISPOSABLE_SENTINEL,
        batch_id="20260511T235605Z",
    )
    write_run_meta(
        run_paths,
        artifact_marker=marker.to_dict(),
    )

    meta_path = run_paths.meta_dir / "run.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    assert meta[ARTIFACT_MARKER_META_KEY] == marker.to_dict()


def test_marker_dict_from_metadata_preserves_string_marker_fields() -> None:
    marker = {
        "purpose": DISPOSABLE_PURPOSE,
        "sentinel": DISPOSABLE_SENTINEL,
        "batch_id": "20260511T235605Z",
        "ignored_non_string": 123,
    }

    assert marker_dict_from_metadata(marker) == {
        "purpose": DISPOSABLE_PURPOSE,
        "sentinel": DISPOSABLE_SENTINEL,
        "batch_id": "20260511T235605Z",
    }
    assert marker_dict_from_metadata(None) is None
