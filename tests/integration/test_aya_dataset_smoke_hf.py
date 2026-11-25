"""Opt-in smoke test: stream a few rows from Hub Aya (requires network on first run).

Gate with ``RUN_SLOW=1``::

    RUN_SLOW=1 uv run pytest tests/integration/test_aya_dataset_smoke_hf.py -q --no-cov
"""

from __future__ import annotations

import os

import pytest

from data.datasets.aya_dataset import AyaLanguageDocumentSource

pytestmark = pytest.mark.integration_slow


@pytest.mark.timeout(180)
def test_aya_streaming_yields_documents_for_hausa() -> None:
    if os.environ.get("RUN_SLOW", "") != "1":
        pytest.skip("Set RUN_SLOW=1 to run Hub Aya streaming smoke test.")

    pytest.importorskip("datasets")

    src = AyaLanguageDocumentSource(
        "Hausa",
        streaming=True,
        max_examples=5,
    )
    docs = list(src.iter_serialized_documents("train"))
    assert len(docs) >= 1
    assert all(isinstance(s, str) and s.strip() for s in docs)
