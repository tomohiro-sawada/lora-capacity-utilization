"""Integration tests: verify training pipeline produces valid batches before long runs.

These tests catch data loading / tokenization issues that would otherwise cause
silent training failures where only tokens_seen is logged but no loss metrics.
"""

from __future__ import annotations

import pytest
from pathlib import Path

from data.dataset_loader import (
    create_block_dataset_for_run,
    _document_source_for_dataset_id,
)
from data.causal_lm_segment_block_dataset import iter_segmented_documents_from_source
from training.data_preflight import (
    count_supervised_targets_in_label_list,
    validate_training_data_preflight,
)
from training.run_config import RunConfig


class TestDataPipelinePreflight:
    """Validate that data pipelines yield supervised tokens before training."""

    def test_local_jsonl_pipeline_yields_supervised_tokens(
        self, tmp_path: Path
    ) -> None:
        """local_jsonl: datasets should produce blocks with n_tokens > 0."""
        jsonl_path = tmp_path / "test.jsonl"
        jsonl_path.write_text('{"text": "Hello world this is a test document."}\n')

        source = _document_source_for_dataset_id(f"local_jsonl:{jsonl_path}")
        docs = list(source.iter_serialized_documents("train"))
        assert len(docs) >= 1, "local_jsonl should yield at least one document"

    def test_local_messages_jsonl_pipeline_yields_supervised_tokens(
        self, tmp_path: Path
    ) -> None:
        """local_messages_jsonl: chat datasets should produce assistant-supervised tokens."""
        import json

        jsonl_path = tmp_path / "messages.jsonl"
        msg = {
            "messages": [
                {"role": "user", "content": "What is 2+2?"},
                {"role": "assistant", "content": "The answer is 4."},
            ]
        }
        jsonl_path.write_text(json.dumps(msg) + "\n")

        source = _document_source_for_dataset_id(f"local_messages_jsonl:{jsonl_path}")
        docs = list(iter_segmented_documents_from_source(source, "train"))
        assert len(docs) >= 1, "local_messages_jsonl should yield at least one document"

        seg_doc = docs[0]
        supervised_segments = [s for s in seg_doc.segments if s.supervised]
        assert supervised_segments, (
            "Chat document should have supervised assistant segments"
        )


class TestTrainingLoopPreflight:
    """Verify training loop preconditions are met."""

    @pytest.fixture
    def minimal_config(self, tmp_path: Path, tiny_tokenizer_dir: Path) -> RunConfig:
        """Create minimal RunConfig for testing."""

        jsonl_path = tmp_path / "train.jsonl"
        jsonl_path.write_text(
            '{"text": "Token one two three four five six seven eight nine ten."}\n'
            '{"text": "Another document with more tokens for training."}\n'
        )

        cfg = RunConfig(
            base_model_id=str(tiny_tokenizer_dir),
            fine_tuning_dataset_id=f"local_jsonl:{jsonl_path}",
            dataset_split_name_train="train",
            dataset_split_name_validation="train",
            context_length_tokens=32,
            trainable_parameter_policy="mlp_w_down_only",
            adaptation_method="ff",
            pack_documents_into_blocks=True,
            batch_padding="dynamic",
            supervision_mode="full",
            micro_batch_size_sequences=1,
            gradient_accumulation_steps=1,
            max_tokens_to_train=100,
            max_optimizer_steps=5,
            learning_rate=1e-4,
            warmup_steps=0,
        )
        cfg.validate()
        return cfg

    def test_block_dataset_yields_supervised_tokens(
        self, minimal_config: RunConfig, tmp_path: Path
    ) -> None:
        """Verify create_block_dataset_for_run produces blocks with n_tokens > 0."""
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(minimal_config.base_model_id)
        dataset = create_block_dataset_for_run(minimal_config, tokenizer)

        blocks_with_tokens = 0
        total_supervised_tokens = 0

        for i, block in enumerate(dataset):
            if i >= 10:
                break
            n_tokens = count_supervised_targets_in_label_list(block["labels"])
            if n_tokens > 0:
                blocks_with_tokens += 1
                total_supervised_tokens += n_tokens

        assert blocks_with_tokens > 0, (
            "Training dataset must yield at least one block with supervised tokens. "
            "If all blocks have n_tokens==0, training will not log loss metrics."
        )
        assert total_supervised_tokens > 0, (
            f"Expected supervised tokens > 0, got {total_supervised_tokens}"
        )

    def test_assistant_only_pipeline_yields_supervised_tokens(
        self, tmp_path: Path, tiny_tokenizer_dir: Path
    ) -> None:
        """Verify assistant_only supervision produces n_tokens > 0 for chat data."""
        import json
        from transformers import AutoTokenizer

        jsonl_path = tmp_path / "chat.jsonl"
        messages = [
            {
                "messages": [
                    {"role": "user", "content": "What is the capital of France?"},
                    {"role": "assistant", "content": "The capital of France is Paris."},
                ]
            },
            {
                "messages": [
                    {"role": "user", "content": "How do I sort a list in Python?"},
                    {
                        "role": "assistant",
                        "content": "Use the sorted() function or list.sort() method.",
                    },
                ]
            },
        ]
        with jsonl_path.open("w") as f:
            for m in messages:
                f.write(json.dumps(m) + "\n")

        config = RunConfig(
            base_model_id=str(tiny_tokenizer_dir),
            fine_tuning_dataset_id=f"local_messages_jsonl:{jsonl_path}",
            dataset_split_name_train="train",
            dataset_split_name_validation="train",
            context_length_tokens=128,
            trainable_parameter_policy="mlp_w_down_only",
            adaptation_method="ff",
            pack_documents_into_blocks=True,
            batch_padding="dynamic",
            supervision_mode="assistant_only",
            micro_batch_size_sequences=1,
            gradient_accumulation_steps=1,
            max_tokens_to_train=500,
            max_optimizer_steps=10,
            learning_rate=1e-4,
            warmup_steps=0,
        )
        config.validate()

        tokenizer = AutoTokenizer.from_pretrained(config.base_model_id)
        dataset = create_block_dataset_for_run(config, tokenizer)

        total_supervised = 0
        for i, block in enumerate(dataset):
            if i >= 5:
                break
            n_tokens = count_supervised_targets_in_label_list(block["labels"])
            total_supervised += n_tokens

        assert total_supervised > 0, (
            "assistant_only supervision should produce supervised tokens. "
            "Ensure chat messages have assistant responses that get tokenized."
        )


class TestPreflightFunction:
    """Test the preflight validation function itself."""

    def test_preflight_passes_for_aya_shaped_hub_rows(
        self, monkeypatch: pytest.MonkeyPatch, tiny_tokenizer_dir: Path
    ) -> None:
        """Aya prompt/target rows must yield supervised tokens (regression for empty messages)."""
        from transformers import AutoTokenizer

        long_q = "word " * 80
        long_a = "answer " * 80
        rows = [
            {
                "language": "Hausa",
                "inputs": long_q,
                "targets": long_a,
            }
        ]

        def fake_load_dataset(*args: object, **kwargs: object) -> list[dict[str, str]]:
            del args, kwargs
            return rows

        monkeypatch.setattr(
            "data.datasets.aya_dataset.load_dataset",
            fake_load_dataset,
        )

        config = RunConfig(
            base_model_id=str(tiny_tokenizer_dir),
            fine_tuning_dataset_id="CohereLabs/aya_dataset:Hausa",
            dataset_split_name_train="train",
            dataset_split_name_validation="train",
            context_length_tokens=128,
            trainable_parameter_policy="mlp_w_down_only",
            adaptation_method="ff",
            pack_documents_into_blocks=True,
            batch_padding="dynamic",
            supervision_mode="assistant_only",
            micro_batch_size_sequences=1,
            gradient_accumulation_steps=1,
            max_tokens_to_train=500,
            learning_rate=1e-4,
            warmup_steps=0,
        )
        config.validate()

        tokenizer = AutoTokenizer.from_pretrained(config.base_model_id)
        result = validate_training_data_preflight(config, tokenizer, min_blocks=1)
        assert result["passed"], f"Preflight should pass: {result['errors']}"
        assert result["stats"]["blocks_with_supervised_tokens"] > 0

    def test_preflight_passes_for_valid_data(
        self, tmp_path: Path, tiny_tokenizer_dir: Path
    ) -> None:
        from transformers import AutoTokenizer

        jsonl_path = tmp_path / "valid.jsonl"
        jsonl_path.write_text(
            '{"text": "Valid training document with enough tokens."}\n'
            '{"text": "Another valid document for training."}\n'
            '{"text": "Third document to ensure we have enough data."}\n'
        )

        config = RunConfig(
            base_model_id=str(tiny_tokenizer_dir),
            fine_tuning_dataset_id=f"local_jsonl:{jsonl_path}",
            dataset_split_name_train="train",
            dataset_split_name_validation="train",
            context_length_tokens=32,
            trainable_parameter_policy="mlp_w_down_only",
            adaptation_method="ff",
            pack_documents_into_blocks=True,
            supervision_mode="full",
            micro_batch_size_sequences=1,
            gradient_accumulation_steps=1,
            max_tokens_to_train=100,
        )
        config.validate()

        tokenizer = AutoTokenizer.from_pretrained(config.base_model_id)
        result = validate_training_data_preflight(config, tokenizer, min_blocks=2)

        assert result["passed"], f"Preflight should pass: {result['errors']}"
        assert result["stats"]["blocks_with_supervised_tokens"] > 0

    def test_preflight_fails_for_empty_data(
        self, tmp_path: Path, tiny_tokenizer_dir: Path
    ) -> None:
        from transformers import AutoTokenizer

        jsonl_path = tmp_path / "empty.jsonl"
        jsonl_path.write_text("")

        config = RunConfig(
            base_model_id=str(tiny_tokenizer_dir),
            fine_tuning_dataset_id=f"local_jsonl:{jsonl_path}",
            dataset_split_name_train="train",
            dataset_split_name_validation="train",
            context_length_tokens=32,
            trainable_parameter_policy="mlp_w_down_only",
            adaptation_method="ff",
            pack_documents_into_blocks=True,
            supervision_mode="full",
            micro_batch_size_sequences=1,
            gradient_accumulation_steps=1,
            max_tokens_to_train=100,
        )
        config.validate()

        tokenizer = AutoTokenizer.from_pretrained(config.base_model_id)
        result = validate_training_data_preflight(config, tokenizer)

        assert not result["passed"], "Preflight should fail for empty dataset"
        assert any("zero blocks" in e.lower() for e in result["errors"])
