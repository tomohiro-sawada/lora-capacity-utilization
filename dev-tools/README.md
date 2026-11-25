# Training parity

[`capture_training_parity.py`](parity/capture_training_parity.py) checks the
retained training path across two source trees. It creates a tiny random Qwen2
snapshot, tokenizer and local JSONL inputs, then drives the single-run CLI.
Capture covers standard LoRA and dense compatibility cases, zero-weight
controls, active penalties and a local continuation.

Capture the baseline and candidate in the same locked environment. Use fresh
output directories and the same case set. The example uses environment
variables `PARITY_BEFORE` and `PARITY_AFTER` for absolute output paths.

~~~bash
uv run python dev-tools/parity/capture_training_parity.py capture --out-dir "$PARITY_BEFORE"
uv run python dev-tools/parity/capture_training_parity.py capture --out-dir "$PARITY_AFTER"
uv run python dev-tools/parity/capture_training_parity.py compare \
  "$PARITY_BEFORE/capture.json" "$PARITY_AFTER/capture.json"
~~~

Run the first capture from the baseline tree and the second from the candidate.
The captures record batch fingerprints, initialization, optimizer groups,
native metrics and checkpoint reload checks. Compare is exact. Inspect the
raw comparison before using `--ignore`, which matches difference paths by
substring. Record every ignore argument and the remaining differences.

Tiny fixtures require the locked environment and no external model or dataset
payloads. These checks cover training wiring and fixture numerics. See the
[reproduction contract](../experiments/training/REPRODUCTION.md) for
full-budget validation status.

The optional `fingerprint --config PATH` command loads the recipe tokenizer
and data. With `--with-model`, it also loads the model to fingerprint the
initial trainables and optimizer groups. On a shared cluster, run capture and
fingerprint in a compute allocation, not on a login node.
