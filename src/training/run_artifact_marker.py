"""Marker metadata for intentionally disposable training artifacts."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Mapping

ARTIFACT_MARKER_META_KEY = "artifact_marker"

ARTIFACT_PURPOSE_ENV = "TRAINING_RUN_ARTIFACT_PURPOSE"
ARTIFACT_SENTINEL_ENV = "TRAINING_RUN_ARTIFACT_SENTINEL"
ARTIFACT_BATCH_ID_ENV = "TRAINING_RUN_ARTIFACT_BATCH_ID"

_SAFE_MARKER_VALUE = re.compile(r"^[A-Za-z0-9._-]+$")
_MAX_MARKER_VALUE_LENGTH = 128


@dataclass(frozen=True)
class RunArtifactMarker:
    """Structured marker for runs that should be easy to clean up later."""

    purpose: str
    sentinel: str
    batch_id: str

    @property
    def run_uid_suffix(self) -> str:
        """Return the suffix appended to run UIDs for marker fallback cleanup."""

        return self.sentinel

    def to_dict(self) -> dict[str, str]:
        """Return the JSON-serializable metadata representation."""

        return {
            "purpose": self.purpose,
            "sentinel": self.sentinel,
            "batch_id": self.batch_id,
        }


def validate_marker_value(field_name: str, value: str) -> str:
    """Validate a marker field for use in JSON metadata and environment exports."""

    if not value:
        raise ValueError(f"{field_name} must not be empty")
    if len(value) > _MAX_MARKER_VALUE_LENGTH:
        raise ValueError(
            f"{field_name} must be at most {_MAX_MARKER_VALUE_LENGTH} characters"
        )
    if not _SAFE_MARKER_VALUE.fullmatch(value):
        raise ValueError(
            f"{field_name} may only contain letters, digits, '.', '_', and '-'"
        )
    return value


def read_run_artifact_marker_from_env(
    environ: Mapping[str, str],
) -> RunArtifactMarker | None:
    """Return marker metadata requested by environment variables, if any."""

    purpose = environ.get(ARTIFACT_PURPOSE_ENV)
    sentinel = environ.get(ARTIFACT_SENTINEL_ENV)
    batch_id = environ.get(ARTIFACT_BATCH_ID_ENV)

    if purpose is None and sentinel is None and batch_id is None:
        return None
    if purpose is None or sentinel is None or batch_id is None:
        raise ValueError(
            "training artifact marker env vars must be set together: "
            f"{ARTIFACT_PURPOSE_ENV}, {ARTIFACT_SENTINEL_ENV}, "
            f"{ARTIFACT_BATCH_ID_ENV}"
        )

    return RunArtifactMarker(
        purpose=validate_marker_value("artifact purpose", purpose),
        sentinel=validate_marker_value("artifact sentinel", sentinel),
        batch_id=validate_marker_value("artifact batch id", batch_id),
    )


def marker_dict_from_metadata(value: object) -> dict[str, str] | None:
    """Return a string-only artifact marker dict loaded from existing metadata."""

    if not isinstance(value, Mapping):
        return None
    marker = {
        str(key): item
        for key, item in value.items()
        if isinstance(key, str) and isinstance(item, str)
    }
    return marker or None
