# Project instructions

This source release accompanies
[Maximizing Capacity Utilization of LoRA Adapters for Mitigating the Learning-Forgetting Trade-off](https://arxiv.org/html/2611.17191v1).
It supports standard LoRA with the logarithmic Rényi-2 penalty and its control.
The four paper recipes use the single-run training CLI. Dense `ff` is a
lower-level compatibility path. Keep excluded adapters, objectives,
evaluation and experimental infrastructure outside the release.

## Source ownership

- [RunConfig](src/training/run_config.py) owns defaults, validation,
  serialization and config identity. Reject unknown fields. Accept retired
  fields only at their documented inert values.
- [Rank penalties](src/training/rank_penalties.py) owns penalty math.
  [Objective composition](src/training/objective_builder.py) owns weighting
  and schedules. Reuse [LoRA factor views](src/model/lora_factor_views.py).
- [Model construction](src/model/model_factory.py) owns model and adapter
  loading. [Dataset loading](src/data/dataset_loader.py) owns block dataset
  construction. Keep provider I/O under `src/data/datasets/` and reuse the
  shared serialization and masking code.
- Update the canonical guides when contracts change. Preserve run inputs,
  resolved settings, existing checkpoints and retained data.

## Scientific contracts

- `entropy` computes negative Rényi-2 entropy of the squared-singular-value
  distribution with reduced Gram matrices. Keep epsilon handling and
  verify numerical behavior against independent dense references.
- Reported `erank` is Shannon effective rank on normalized singular values.
  The diagnostic may use SVD. The penalty computation must remain SVD-free.
- Assistant-only supervision keeps prompt context with label `-100` for
  unsupervised positions. Padding uses label `-100` and attention mask `0`.
  Count supervised targets after the causal shift.
- Preserve explicit split mappings and reject unsupported provider splits.
  Report zero-target evaluations as unavailable with null numerical values.
- Preserve original run configs and checkpoint state on resume. Changing a
  model or dataset revision pin requires a new run.

## Working and validating

Use Python 3.13 and `uv sync --locked`. Run Ruff from the repository root
and scope routine checks to changed files.

~~~bash
uv run ruff check src scripts tests dev-tools
uv run ruff format --check src scripts tests dev-tools
~~~

Use the [test guide](tests/README.md) to select checks. For entrypoint changes
run the tiny entrypoint smoke test. For trainer or checkpoint changes also
run the trainer smoke and relevant resume checks. For changes intended to
preserve training behavior, capture before/after
[parity](dev-tools/README.md) in the same environment and report the exact
comparison and any exclusions.

On a shared cluster, run pytest, collection, parity and model execution in a
compute allocation, not on a login node. Ask before starting compute jobs,
large downloads, external writes or cleanup of retained data or outputs.
Documentation edits do not require scheduling a job.

Report tests, parity results and full runs separately. Cite published v1
for paper claims. Record discrepancies and unknown provenance without
changing scientific settings to force a match. See the
[reproduction contract](experiments/training/REPRODUCTION.md).
