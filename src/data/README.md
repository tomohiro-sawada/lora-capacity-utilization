# Data pipeline

Training uses `data.dataset_loader.create_block_dataset_for_run` to turn
flat or segmented documents into causal-LM blocks with `input_ids`,
`attention_mask` and `labels`. Evaluation can pass a separate dataset ID
and split via `create_block_dataset_for_dataset_id`.

Providers in [datasets/](datasets/) support GSM8K, WMT19, Aya, local text
JSONL, local messages JSONL and mixtures. A `mix:` ID specifies child IDs
separated by `|` with optional weights, seed and shuffle buffer. Hub dataset
pins come from `RunConfig.dataset_revisions`. See the
[data preparation guide](../../scripts/data/README.md) for split mappings and
reference inputs.

- [Document sources](document_source.py) define document streams.
- [Serialization](serialization.py) defines row formatting and supervision
  spans. Shared message formatting serves the local messages provider.
- [Flat blocks](document_packing.py) and
  [segmented blocks](segment_block_builder.py) handle EOS, masks and
  packing. In assistant-only training, unsupervised positions have label
  `-100`, with prompt tokens retained as context.
- Fixed padding uses the configured context length. Dynamic padding uses
  [the collator](collators.py) to pad the batch to its longest sequence.
  Padding has label `-100` and attention mask `0`. Both modes cap the
  block length at the context limit.

The [test guide](../../tests/README.md) points to split, serialization,
masking and padding coverage.
