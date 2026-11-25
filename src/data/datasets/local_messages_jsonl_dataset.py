"""Local JSONL with OpenAI-style ``messages`` (Tulu-v2 template)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterator

from data.serialization import segment_tulu_v2_example, serialize_tulu_v2_example
from data.text_segments import SegmentedDocument

TEMPLATE_VERSION = "v2"


class LocalMessagesJsonlDocumentSource:
    """One JSON object per line with a ``messages`` list (role/content)."""

    def __init__(self, jsonl_path: Path) -> None:
        self._path = Path(jsonl_path).resolve()

    @property
    def dataset_id(self) -> str:
        return f"local_messages_jsonl:{self._path.as_posix()}"

    @property
    def template_version(self) -> str:
        return TEMPLATE_VERSION

    def iter_serialized_documents(self, split_name: str) -> Iterator[str]:
        del split_name
        with self._path.open(encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                yield serialize_tulu_v2_example(
                    {"messages": list(row.get("messages") or [])}
                )

    def iter_segmented_documents(self, split_name: str) -> Iterator[SegmentedDocument]:
        del split_name
        with self._path.open(encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                yield segment_tulu_v2_example(
                    {"messages": list(row.get("messages") or [])}
                )

    def get_document_stratum(self, example: dict) -> None:
        del example
        return None
