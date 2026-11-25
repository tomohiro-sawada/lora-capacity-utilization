# Tests

Use Python 3.13 and the locked `uv` environment from the repository root.
On a shared cluster, run the tests in a compute allocation, not on a login
node.

## Focused checks

~~~bash
# Configuration and independent dense-reference/no-SVD penalty checks
uv run pytest tests/training/test_run_config.py tests/training/test_rank_penalties.py tests/training/test_objective_builder.py

# Paper config values and native metric extraction
uv run pytest tests/training/test_paper_configs.py tests/scripts/training/test_extract_run_metrics.py

# Local training wiring, artifacts and trainer lifecycle
uv run pytest tests/training/test_run_train_entrypoint_smoke.py tests/training/test_trainer_smoke.py

# Local checkpoint and resume contracts
uv run pytest tests/training/test_checkpoint_resume.py tests/training/test_resume_config_safety.py tests/training/test_resume_checkpoint_safety.py tests/training/test_trainer_resume_determinism.py

# Split resolution, assistant-only masking and padding
uv run pytest tests/data/test_dataset_split_resolution.py tests/data/test_segment_block_builder.py tests/data/test_dynamic_padding_collator.py

# Mocked reference exports and parity comparison semantics
uv run pytest tests/scripts/test_export_olmo_mix_reference_slices.py tests/dev_tools/test_capture_training_parity_compare.py
~~~

The entrypoint smoke uses a tiny local model and mocked external loaders. For
training-path changes inspect success/failure metadata, resolved settings,
objective and rank diagnostics, native metrics and the run index. Fixture
checks exercise these contracts at small scale.

## Retained suite

Run the offline suite in a fresh process. The `integration_slow` selection
includes an opt-in Hub smoke test. Review fixtures before running additional
tests that may need external inputs. [Test setup](conftest.py) defines
shared fixtures, including a local tokenizer for preflight tests. Use
`tmp_path` for test outputs and set `HF_HOME` and `HF_DATASETS_CACHE` to
task-local paths when isolating caches.

~~~bash
HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  uv run pytest tests/ -m "not integration_slow and not cuda"
~~~

For Python edits, use scoped Ruff lint and format checks. Preserve independent
references and tolerances. Report assertion failures, missing inputs and skipped
checks separately.

The [parity guide](../dev-tools/README.md) explains exact before/after
comparison on local fixtures. The
[reproduction contract](../experiments/training/REPRODUCTION.md) records the
separate full-budget status.
