# Paper recipes

These four fully resolved configs reconstruct the standard-LoRA mixed-domain
settings in Table 5 and Figure 2 of [arXiv v1](https://arxiv.org/html/2611.17191v1).
Each uses base Qwen2.5-0.5B and seed 0. See the
[reproduction contract](../../../experiments/training/REPRODUCTION.md) for
published aggregates and recorded measurements. No Table 9 rank-256 recipe is
included because its historical settings could not be fully verified.

## Recipes

| Config | Final λ | Objective |
|---|---:|---|
| [mixture_lora_control.json](mixture_lora_control.json) | 0 | LM loss only |
| [mixture_lora_renyi2_w0.01.json](mixture_lora_renyi2_w0.01.json) | 0.01 | LM loss plus logarithmic Rényi-2 penalty |
| [mixture_lora_renyi2_w0.1.json](mixture_lora_renyi2_w0.1.json) | 0.1 | Same |
| [mixture_lora_renyi2_w1.0.json](mixture_lora_renyi2_w1.0.json) | 1.0 | Same |

The recipes adapt all 24 MLP down projections with rank 896, alpha 1792 and
zero LoRA dropout. Penalized runs use a linear coefficient ramp from start
step 0 over 50 optimizer steps. The control uses `rank_penalty_type="none"`.
The `--lora-rank` option leaves `lora_alpha` at its configured value. Set both
fields in a new config to preserve the paper's `alpha = 2 * rank` convention.

Training uses packed 512-token sequences, assistant-only targets, dynamic
padding, microbatch size 1 and accumulation 2. The budget is 1,000,000
supervised target tokens. AdamW uses a peak learning rate of `1e-4` after a
20-step linear warmup. The configured weight decay is 0.01, but all trainable
LoRA factors belong to a zero-decay optimizer group. Gradient clipping and
early stopping are disabled. `model_dtype: null` retains the stored dtype.

## Inputs

The release input revisions are those used by this release's seed-0 runs.
Historical model, tokenizer and dataset revisions remain unresolved.

| Hub repository | Revision |
|---|---|
| Qwen/Qwen2.5-0.5B (model and tokenizer) | `060db6499f32faf8b98477b0a26969ef7d8b9987` |
| openai/gsm8k | `740312add88f781978c0658806c59bc2815b9866` |
| wmt/wmt19 | `c8a87a86736e7bf10c74c22e9033eba9146774e9` |
| CohereLabs/aya_dataset | `f9ea04583f02a8f86404ff6c58bf75fe637df8a2` |

The [data guide](../../../scripts/data/README.md) lists the required local
reference filenames, their hashes and the command that exports them. Requested `validation` maps to
GSM8K source `test`, WMT19 source `validation` and Aya source `test`. The
inspected Hausa probe has zero held-out targets and is unavailable.

## Expected coverage

Use [coverage/mixture_lora.json](coverage/mixture_lora.json) with the
[native metric reader](../../../scripts/training/README.md#extract-metrics) to
check the following audited counts.

| Counter | Expected |
|---|---:|
| Last logged optimizer step | 1557 |
| Logged supervised targets | 999,761 |
| Trainable adapter parameters | 123,863,040 |
| GSM8K probe targets | 6,672 |
| WMT cs-en probe targets | 3,642 |
| Wiki probe targets | 10,220 |
| StarCoder probe targets | 10,220 |
| Aya Hausa probe targets | 0 |

The budget can be reached inside an accumulation window. An incomplete window
is dropped, leaving the last logged count below the cap. A coverage mismatch
indicates a difference from the audited stream or parameter count.

These are full-size recipes. The [test guide](../../../tests/README.md) lists
offline config checks and tiny fixtures. Input preflight requires the recipe
tokenizer and data.
