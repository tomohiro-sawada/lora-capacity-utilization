# Training data preparation

Run commands from the repository root with the locked Python environment. The
[paper recipes](../../config/training/paper/README.md) list the pinned model
and dataset revisions.

## SFT sources and splits

The recipe mixture is:

~~~text
mix:openai/gsm8k|wmt/wmt19:cs-en|CohereLabs/aya_dataset:Hausa::weights=0.45,0.10,0.45::seed=0::shuffle_buffer=50000
~~~

These weights determine source selection at document level. The realized
supervised-token proportions depend on document lengths and masks.

| Source | Formatting | Split mapping |
|---|---|---|
| GSM8K, `main` | Question and answer. The answer is supervised. | Serves train and test. Requested validation reads test. |
| WMT19, `cs-en` | Czech source and English target. The target is supervised. | Serves train and validation directly. |
| Aya, Hausa | Query and response filtered to Hausa. The response is supervised. | Serves train and test. Requested validation reads test. |

Unsupported Hub provider splits raise an error. The inspected Aya test split
has no Hausa targets. The retained probe records zero coverage and no scored
PPL. Split mappings establish which source is read. Assess actual contents and
duplicates when making claims about train/evaluation disjointness.

Local inputs use one JSON object per line:

- `local_jsonl:<path>` takes a `text` field. The text and appended EOS are
  supervised, with padding excluded.
- `local_messages_jsonl:<path>` takes a `messages` list of role/content
  objects. It uses the shared Tulu-v2 message format and supports assistant-only
  supervision.
- Each local path identifies a fixed file. Requested split strings do not
  partition a file.

Assistant-only masking preserves prompts in the input and uses label `-100`
for unsupervised positions. Padding also has label `-100` and attention mask
`0`. The supervised-target budget counts labels after the causal target shift.

## Reference probe inputs

The paper uses two fixed 2,000-document slices from `allenai/olmo-mix-1124`
train, with subsets `wiki` and `starcoder`. The selection is a streaming
shuffle with seed 0 and a buffer of 50,000 documents, followed by the first
2,000 documents.

| Filename | SHA-256 |
|---|---|
| `olmo_mix_1124_wiki_train_n2000_seed0.jsonl` | `ebc5592dd1dc236b75ac6608af86977de959b2304e14daaa641f23df54040275` |
| `olmo_mix_1124_starcoder_train_n2000_seed0.jsonl` | `4d625bf6006d6cc26b4a83893a803c6dfc109dd692c9b56f01bf24d2baa60fa7` |

These are the hashes of the archived reference files.

### Export the files

This command streams the dataset from the Hub and writes both files to the
paths the recipes use.

~~~bash
uv run scripts/data/export_olmo_mix_reference_slices.py \
  --revision 99ee6aaace88779d1ef099d36251b91101c1679b \
  --out-dir artifacts/datasets/reference \
  --num-documents 2000 --seed 0
sha256sum artifacts/datasets/reference/*.jsonl
~~~

An export at this revision with the locked environment on 2026-11-25 (UTC)
reproduced both hashes. It took under two minutes. The revision read by the
original export in April 2026 was not recorded, so the hashes are the
reference, not the revision. Upstream terms apply to the exported text.

The exporter refuses existing output JSONLs, sidecars and the summary. Each
sidecar records the requested and resolved source revision, subset and split,
selection arguments, actual counts, output SHA-256 and library versions.
Compare the hashes before training. If they differ, for example under other
library versions, keep the output as a separate selection: record its hashes
and point the `ood_eval_datasets` paths at it for a new run. Probe values from
a different selection are not comparable with the published ones. Paths are
relative to the launch working directory unless absolute.

Preflight rejects missing or empty configured local reference files. Periodic
reference evaluation is limited to 20 batches for these recipes, so it reads
only part of each slice. Check token coverage with the
[native metrics workflow](../training/README.md#extract-metrics).
