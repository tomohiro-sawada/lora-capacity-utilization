"""Tests for ``LocalMessagesJsonlDocumentSource`` and loader wiring."""

from __future__ import annotations

import json
from pathlib import Path

from data.dataset_loader import create_block_dataset_for_dataset_id
from data.datasets.local_messages_jsonl_dataset import LocalMessagesJsonlDocumentSource
from data.document_packing import LABEL_IGNORE_INDEX

from tests.data.conftest import _make_fake_tokenizer


def test_local_messages_yields_segmented_chat(tmp_path: Path) -> None:
    p = tmp_path / "chat.jsonl"
    p.write_text(
        json.dumps(
            {
                "messages": [
                    {"role": "user", "content": "u"},
                    {"role": "assistant", "content": "a"},
                ]
            }
        )
        + "\n",
        encoding="utf-8",
    )
    src = LocalMessagesJsonlDocumentSource(Path(p))
    docs = list(src.iter_segmented_documents("train"))
    assert len(docs) == 1
    flat = docs[0].flat_text()
    assert "### User:" in flat and "### Assistant:" in flat


def test_create_block_dataset_local_messages_masks_prompt(tmp_path: Path) -> None:
    p = (tmp_path / "m.jsonl").resolve()
    p.write_text(
        json.dumps(
            {
                "messages": [
                    {"role": "user", "content": "qq"},
                    {"role": "assistant", "content": "aa"},
                ]
            }
        )
        + "\n",
        encoding="utf-8",
    )
    tok = _make_fake_tokenizer(pad_token_id=0, eos_token_id=1, token_offset=10)
    ds = create_block_dataset_for_dataset_id(
        dataset_id=f"local_messages_jsonl:{p.as_posix()}",
        split_name="train",
        context_length_tokens=128,
        pack_documents_into_blocks=False,
        tokenizer=tok,
        pad_to_context_length=True,
        supervision_mode="assistant_only",
    )
    block = next(iter(ds))
    assert any(x == LABEL_IGNORE_INDEX for x in block["labels"])
    assert any(x != LABEL_IGNORE_INDEX for x in block["labels"])
