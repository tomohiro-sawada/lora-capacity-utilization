# Maximizing Capacity Utilization of LoRA Adapters for Mitigating the Learning-Forgetting Trade-off

Tomohiro Sawada and Kartik Goyal. [Paper, arXiv:2611.17191v1](https://arxiv.org/abs/2611.17191v1).

This repository implements standard LoRA with logarithmic Rényi-2
regularization for supervised fine-tuning. It includes four Qwen2.5-0.5B
rank-896 mixed-domain recipes for the standard-LoRA rows of Table 5 and
Figure 2. Training uses a single-run CLI, local checkpoints and native JSONL
metrics.

The recipes cover the unpenalized control and three time-ramped penalty
weights. NB-LoRA, other adapter variants, dense paper baselines, the Table 9
rank sweep, cross-model and single-task recipes, generation evaluation, and
offline spectral analyses are outside the release scope.

## Install

Run from the source tree with [uv](https://docs.astral.sh/uv/) and Python 3.13.

~~~bash
uv sync --locked
~~~

Use a CUDA-capable GPU and compatible PyTorch/CUDA environment for full-size
training. Environment setup and uncached model or dataset access can require
network access. W&B logging is opt-in.

## Before the first run

1. **Model and training data.** The recipes load the base Qwen2.5-0.5B model
   and tokenizer, GSM8K, WMT19 Czech–English and Aya Hausa from the Hugging
   Face Hub at the revisions in the [recipe guide](config/training/paper/README.md).
2. **Two reference files.** The Wiki and StarCoder probes read two fixed
   2,000-document slices of OLMo-Mix-1124 from `artifacts/datasets/reference/`.
   Export them once:

   ~~~bash
   uv run scripts/data/export_olmo_mix_reference_slices.py \
     --revision 99ee6aaace88779d1ef099d36251b91101c1679b \
     --out-dir artifacts/datasets/reference \
     --num-documents 2000 --seed 0
   ~~~

   Compare the two files with the SHA-256 values in the
   [data guide](scripts/data/README.md#reference-probe-inputs) before training.
3. **Preflight.** Add `--preflight-only` to a training command to check the
   tokenizer, the reference paths and the data streams without loading model
   weights.

## Train

~~~bash
uv run scripts/training/run_train.py \
  --config config/training/paper/mixture_lora_control.json \
  --run-uid mixture-control --device cuda --no-wandb

uv run scripts/training/run_train.py \
  --config config/training/paper/mixture_lora_renyi2_w0.1.json \
  --run-uid mixture-renyi2-w0.1 --device cuda --no-wandb
~~~

The [four recipes](config/training/paper/README.md#recipes) each specify one
seed-0 run with a one-million-supervised-target-token budget. A recipe took
about 18 to 21 minutes on one NVIDIA A40 and 25 to 32 minutes on one Quadro
RTX 6000, with a peak of about 7 GiB of GPU memory. The
[training guide](scripts/training/README.md) covers preflight, run artifacts and
local resume.

## Read the metrics

~~~bash
uv run scripts/training/extract_run_metrics.py \
  artifacts/training/runs/mixture-control \
  --expected-coverage config/training/paper/coverage/mixture_lora.json
~~~

Train PPL is the exponential of the last EMA-smoothed training loss. Each
held-out PPL comes from its last periodic evaluation. Shannon effective rank
(eRank) is a separate singular-value diagnostic. The selected Hausa evaluation
source yields zero targets, so the retained Aya probe has no measured PPL.

## Results

Published Table 5 values are means and sample standard deviations over
training executions (three for each row, one for λ=1.0). The measured rows are
single seed-0 executions of the recipes on the release commit `ecbd701`, on
one Quadro RTX 6000.

| LoRA recipe | Source | eRank | Train PPL | StarCoder PPL | Wiki PPL | GSM8K PPL | WMT cs-en PPL |
|---|---|---:|---:|---:|---:|---:|---:|
| Control | Published | 360.537 ± 5.190 | 4.773 ± 0.093 | 5.815 ± 0.811 | 19.601 ± 1.056 | 1.929 ± 0.044 | 15.018 ± 0.802 |
| | Measured | 367.386 | 4.533 | 5.058 | 17.464 | 1.849 | 12.383 |
| λ=0.01 | Published | 667.960 ± 1.366 | 4.381 ± 0.007 | 4.143 ± 0.006 | 15.290 ± 0.067 | 1.836 ± 0.010 | 10.156 ± 0.034 |
| | Measured | 668.836 | 4.380 | 4.189 | 15.268 | 1.831 | 10.314 |
| λ=0.1 | Published | 887.772 ± 0.333 | 4.525 ± 0.016 | 4.098 ± 0.007 | 14.648 ± 0.046 | 1.832 ± 0.008 | 9.517 ± 0.172 |
| | Measured | 888.344 | 4.507 | 4.106 | 14.724 | 1.819 | 9.398 |
| λ=1.0 | Published | 895.515 | 4.688 | 4.003 | 14.085 | 1.800 | 8.909 |
| | Measured | 895.503 | 4.684 | 4.027 | 14.168 | 1.797 | 8.834 |

Each penalized run has higher eRank and lower StarCoder, Wiki, GSM8K and WMT
PPL than the control. The single runs are close to the published rows and do
not reproduce the published multi-run means. See the
[reproduction contract](experiments/training/REPRODUCTION.md) for every
recorded execution, the comparison with the paper and the provenance limits.

## Use the penalty in your own code

The penalty for one adapted module needs only its two LoRA factors and the
scaling `alpha / rank`. It returns the negative Rényi-2 entropy of the
update's squared-singular-value distribution, computed without an SVD.

~~~python
import torch

from training.rank_penalties import entropy_penalty_from_factors

# One adapted module whose update is scaling * B @ A.
lora_a = torch.randn(8, 64, requires_grad=True)  # A: (rank, d_in)
lora_b = torch.randn(32, 8, requires_grad=True)  # B: (d_out, rank)

penalty = entropy_penalty_from_factors(lora_a, lora_b, scaling=2.0)
penalty.backward()
~~~

Add `weight * penalty`, summed over the adapted modules, to the language-model
loss. The value lies between `-log(rank)`, when the update spreads its energy
evenly over all directions, and 0, when it has rank one. The paper recipes ramp
the weight linearly from zero over the first 50 optimizer steps.

## License and citation

The code is [MIT licensed](LICENSE). Upstream terms apply to the model, datasets
and reference examples. The release contains source code and recipes.

Cite the [paper](https://arxiv.org/abs/2611.17191v1) using the metadata in
[CITATION.cff](CITATION.cff).
