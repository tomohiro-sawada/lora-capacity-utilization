"""Local JSONL document source for evaluation (e.g. Pile subset samples).

Each line is a JSON object with a ``text`` field; rows are streamed as plain
document strings (same as WikiText serialization). ``split_name`` is ignored
because the file is a single fixed split.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterator

from data.serialization import serialize_wikitext_example

TEMPLATE_VERSION = "v1"


class LocalJsonlDocumentSource:
    """Yield ``text`` from each line of a local ``.jsonl`` file."""

    def __init__(self, jsonl_path: Path) -> None:
        """Args:
        jsonl_path: Resolved path to the JSONL file.
        """
        self._path = Path(jsonl_path).resolve()

    @property
    def dataset_id(self) -> str:
        """Stable id for logging (includes scheme for provenance)."""
        return f"local_jsonl:{self._path.as_posix()}"

    @property
    def template_version(self) -> str:
        return TEMPLATE_VERSION

    def iter_serialized_documents(self, split_name: str) -> Iterator[str]:
        del split_name  # Single-file source; no HF splits.
        with self._path.open(encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                yield serialize_wikitext_example(dict(row))

    def get_document_stratum(self, example: dict) -> None:
        del example
        return None
