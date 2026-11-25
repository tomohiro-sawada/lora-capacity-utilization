from __future__ import annotations

import pytest

from training.run_artifact_marker import (
    ARTIFACT_BATCH_ID_ENV,
    ARTIFACT_PURPOSE_ENV,
    ARTIFACT_SENTINEL_ENV,
    read_run_artifact_marker_from_env,
    validate_marker_value,
)

DISPOSABLE_PURPOSE = "disposable_smoke_run"
DISPOSABLE_SENTINEL = "disposable_smoke_run_do_not_keep"


def test_read_run_artifact_marker_from_env_returns_none_when_unset() -> None:
    assert read_run_artifact_marker_from_env({}) is None


def test_read_run_artifact_marker_from_env_accepts_complete_marker() -> None:
    marker = read_run_artifact_marker_from_env(
        {
            ARTIFACT_PURPOSE_ENV: DISPOSABLE_PURPOSE,
            ARTIFACT_SENTINEL_ENV: DISPOSABLE_SENTINEL,
            ARTIFACT_BATCH_ID_ENV: "20260511T235605Z",
        }
    )

    assert marker is not None
    assert marker.run_uid_suffix == DISPOSABLE_SENTINEL
    assert marker.to_dict() == {
        "purpose": DISPOSABLE_PURPOSE,
        "sentinel": DISPOSABLE_SENTINEL,
        "batch_id": "20260511T235605Z",
    }


def test_read_run_artifact_marker_from_env_rejects_partial_marker() -> None:
    with pytest.raises(ValueError, match="must be set together"):
        read_run_artifact_marker_from_env(
            {
                ARTIFACT_PURPOSE_ENV: DISPOSABLE_PURPOSE,
                ARTIFACT_SENTINEL_ENV: DISPOSABLE_SENTINEL,
            }
        )


@pytest.mark.parametrize("value", ["", "has space", "has,comma", "has/slash"])
def test_validate_marker_value_rejects_unsafe_values(value: str) -> None:
    with pytest.raises(ValueError):
        validate_marker_value("field", value)
