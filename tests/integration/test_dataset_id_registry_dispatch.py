"""Integration: every supported built-in dataset id must dispatch to a document source."""

from __future__ import annotations

from pathlib import Path

import pytest

from data.dataset_id_validation import supported_fine_tuning_dataset_ids
from data.dataset_loader import create_document_source_for_dataset_id

_RETIRED_DATASET_IDS = (
    "wikitext-2-raw-v1",
    "EleutherAI/hendrycks_math",
    "GAIR/lima",
    "allenai/tulu-v2-sft-mixture",
    "hf_sft:allenai/dolma3-dolmino::mix_main",
    "hf_sft:allenai/dolma3-dolmino::mix_main::shuffle_buffer=none::seed=0",
    "hf_sft_mix:allenai/dolma3-dolmino::mix_main,mix_instruct",
    "hf_sft_mix:allenai/dolma3-dolmino::mix_main::shuffle_buffer=none",
)


@pytest.mark.parametrize("dataset_id", supported_fine_tuning_dataset_ids())
def test_builtin_dataset_id_dispatches(dataset_id: str) -> None:
    source = create_document_source_for_dataset_id(dataset_id)
    assert source is not None
    assert getattr(source, "dataset_id", None) is not None


def test_local_jsonl_dispatches(tmp_path: Path) -> None:
    path = tmp_path / "rows.jsonl"
    path.write_text('{"text": "hello world"}\n', encoding="utf-8")
    source = create_document_source_for_dataset_id(f"local_jsonl:{path}")
    assert source is not None


def test_local_messages_jsonl_dispatches(tmp_path: Path) -> None:
    path = tmp_path / "chat.jsonl"
    path.write_text(
        '{"messages": [{"role": "user", "content": "hi"}, '
        '{"role": "assistant", "content": "bye"}]}\n',
        encoding="utf-8",
    )
    source = create_document_source_for_dataset_id(f"local_messages_jsonl:{path}")
    assert source is not None


@pytest.mark.parametrize("dataset_id", _RETIRED_DATASET_IDS)
def test_retired_dataset_ids_fail_dispatch(dataset_id: str) -> None:
    with pytest.raises(ValueError, match="Unknown fine_tuning_dataset_id"):
        create_document_source_for_dataset_id(dataset_id)
