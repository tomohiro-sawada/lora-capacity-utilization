# Reproduction contract

The four released recipes cover standard LoRA on the Qwen2.5-0.5B base model
at rank 896 and alpha 1792, targeting 24 MLP down projections. This is the
standard-LoRA portion of Table 5 and Figure 2. Figure 2 panel D uses WMT
Czech–English PPL. Table 5 reports GSM8K separately. All paper references
below use [arXiv v1](https://arxiv.org/html/2611.17191v1).

Two terms are used throughout. A *seed* is the configured `random_seed`. An
*execution* is one training run; several executions can share a seed.

## Objective and diagnostics

Section 3.3 and Appendix F.2 describe the objective used in the experiments:

~~~text
L = L_LM - lambda(t) * sum_over_target_modules H2(q)
q_i = sigma_i^2 / sum_j sigma_j^2
H2(q) = -log(sum_i q_i^2)
~~~

Here the singular values describe the effective update `scaling * B @ A`.
The setting `rank_penalty_type="entropy"` uses the logarithmic form with
`rank_penalty_reduction="sum"` and `rank_penalty_eps=1e-8`. The training code
uses reduced Gram matrices to evaluate the penalty without SVD. Penalized
recipes ramp the coefficient linearly from step 0 and reach the configured
weight after 50 optimizer steps.

Reported eRank uses the singular-value distribution `p_i = sigma_i / sum_j
sigma_j`. It is `exp(H1(p))`, averaged over the adapted down projections.
The diagnostic uses QR and SVD as described in Appendix E. The optimized
Rényi-2 term uses the squared-singular-value distribution above.

## Published reference

The [recipe guide](../../config/training/paper/README.md) lists the four
fully resolved configs. Each reconstructs one seed-0 run with a one-million
supervised-target-token cap.

Table 5 reports means and sample standard deviations over executions when
n > 1. The λ=1.0 row is a single execution.

| LoRA recipe | n | eRank | Train PPL | StarCoder PPL | Wiki PPL | GSM8K PPL | WMT cs-en PPL |
|---|---:|---:|---:|---:|---:|---:|---:|
| Control | 3 | 360.537 ± 5.190 | 4.773 ± 0.093 | 5.815 ± 0.811 | 19.601 ± 1.056 | 1.929 ± 0.044 | 15.018 ± 0.802 |
| λ=0.01 | 3 | 667.960 ± 1.366 | 4.381 ± 0.007 | 4.143 ± 0.006 | 15.290 ± 0.067 | 1.836 ± 0.010 | 10.156 ± 0.034 |
| λ=0.1 | 3 | 887.772 ± 0.333 | 4.525 ± 0.016 | 4.098 ± 0.007 | 14.648 ± 0.046 | 1.832 ± 0.008 | 9.517 ± 0.172 |
| λ=1.0 | 1 | 895.515 | 4.688 | 4.003 | 14.085 | 1.800 | 8.909 |

The recipe settings come from the archived configs of the paper's runs. For
the WMT column, the archived runs carry seed labels `0, 0, 0` for the control,
`0, 1, 2` for λ=0.01, `0, 2, 0` for λ=0.1, and `0` for λ=1.0. Which runs
entered the other columns' aggregates is not verified.

The archived controls had zero penalty weight. Some serialized the mode as
`entropy` or carried an unused ramp start step. The released control uses
`none`. The penalized rank-896 runs ramp from step 0 over 50 optimizer steps.

The following are the endpoints of four individual archived runs, re-read from
their logs. Whether the first three are among the runs behind the published
means is not established.

| LoRA recipe | eRank | Train PPL | StarCoder PPL | Wiki PPL | GSM8K PPL | WMT cs-en PPL |
|---|---:|---:|---:|---:|---:|---:|
| Control | 364.686 | 4.668 | 5.252 | 18.478 | 1.888 | 14.194 |
| λ=0.01 | 668.942 | 4.378 | 4.136 | 15.321 | 1.827 | 10.196 |
| λ=0.1 | 887.979 | 4.520 | 4.104 | 14.684 | 1.841 | 9.420 |
| λ=1.0 | 895.515 | 4.688 | 4.003 | 14.085 | 1.800 | 8.909 |

The published λ=1.0 run has the lowest probe PPLs among these four rows and
higher Train PPL than either smaller nonzero coefficient. Across ranks and
models the effect depends on the recipe and probe.

## Measurements with this code

Every execution of the recipes made while preparing the release is listed
here.

### Executions on the release commit

**2026-11-25, one seed-0 execution per recipe**, on commit
`ecbd7015ce10ea5efdcada5c214161c160086ff7` with a clean working tree, on one
Quadro RTX 6000 (24 GiB). The runs used the input revisions in the
[recipe guide](../../config/training/paper/README.md) and the two reference
files produced by the export command in the
[data guide](../../scripts/data/README.md). Every run ended at optimizer step
1557 with 999,761 logged supervised targets, matched the expected coverage and
skipped no non-finite loss. Frozen weights were BF16 and LoRA parameters FP32.
The Aya Hausa probe had zero targets and is unavailable. Each run took 25 to
32 minutes. GPU memory, sampled every five seconds, peaked at about 7 GiB. No
run was resumed.

| LoRA recipe | eRank | Train PPL | StarCoder PPL | Wiki PPL | GSM8K PPL | WMT cs-en PPL |
|---|---:|---:|---:|---:|---:|---:|
| Control | 367.386 | 4.533 | 5.058 | 17.464 | 1.849 | 12.383 |
| λ=0.01 | 668.836 | 4.380 | 4.189 | 15.268 | 1.831 | 10.314 |
| λ=0.1 | 888.344 | 4.507 | 4.106 | 14.724 | 1.819 | 9.398 |
| λ=1.0 | 895.503 | 4.684 | 4.027 | 14.168 | 1.797 | 8.834 |

Within this set, each penalized run has higher eRank and lower StarCoder,
Wiki, GSM8K and WMT PPL than the control. Train PPL is lower than the control
at λ=0.01 and λ=0.1 and higher at λ=1.0.

These single runs are close to the published rows without equalling their
means. The control is two to three published standard deviations below the
published mean on Train, Wiki and WMT PPL. Penalized StarCoder PPL exceeds the
published mean by more than the published standard deviation at λ=0.01 and
λ=0.1, and WMT PPL at λ=0.01 exceeds it by more than four. The endpoints also
differ from the 2026-11-24 executions below, which used the same inputs on a
different GPU model and an earlier revision; the control differs most. One run
per recipe gives no estimate of run-to-run variation, so these differences are
reported without an explanation.

**2026-11-25, one interrupted control execution**, on commit
`7d562572c4dc9540b76ec3ce3239ffb35717e4d2`, which follows the release commit,
on the same GPU. The process was killed without warning after step 600 and
the run was resumed from its step-500 checkpoint. A first resume attempt
stopped at the probe preflight because it was started from a directory without
the reference files; the second completed. Steps 501 to 600 were trained and
logged twice with identical training loss, and all six endpoints are identical
to those of the uninterrupted control above. The metric reader marks this run
`unverified_input_pins`, because the failed attempt recorded no inputs.

### Executions on pre-release revisions

These revisions are not contained in this repository. All ran on one NVIDIA
A40.

**2026-11-24, one seed-0 execution per recipe.** The runs used the input revisions in
the [recipe guide](../../config/training/paper/README.md) and the two
reference files whose hashes the [data guide](../../scripts/data/README.md)
records. Every run ended at optimizer step 1557 with 999,761 logged supervised
targets, matched the expected coverage and skipped no non-finite loss. Frozen
weights were BF16 and LoRA parameters FP32. The Aya Hausa probe had zero
targets and is unavailable. Each run took about 18 to 21 minutes. No run was
resumed.

| LoRA recipe | eRank | Train PPL | StarCoder PPL | Wiki PPL | GSM8K PPL | WMT cs-en PPL |
|---|---:|---:|---:|---:|---:|---:|
| Control | 369.378 | 4.642 | 4.985 | 19.020 | 1.925 | 13.241 |
| λ=0.01 | 667.154 | 4.391 | 4.180 | 15.257 | 1.831 | 10.197 |
| λ=0.1 | 887.806 | 4.510 | 4.121 | 14.712 | 1.827 | 9.655 |
| λ=1.0 | 895.520 | 4.685 | 4.023 | 14.168 | 1.801 | 8.879 |

Within this set, each penalized run has higher eRank and lower StarCoder,
Wiki, GSM8K and WMT PPL than the control. Train PPL is lower than the control
at λ=0.01 and λ=0.1 and higher at λ=1.0.

These single runs are close to the published rows without equalling their
means. Penalized StarCoder PPL exceeds the published mean by more than the
published standard deviation at λ=0.01 and λ=0.1. The control's WMT PPL is
about two published standard deviations below the published mean. One run per
recipe gives no estimate of run-to-run variation, so these differences are
reported without an explanation.

**2026-11-11, control and λ=0.1.** Both runs ended at step 1557 with 999,761
logged supervised targets. They used an earlier source and input selection.

| LoRA recipe | eRank | Train PPL | StarCoder PPL | Wiki PPL | GSM8K PPL | WMT cs-en PPL |
|---|---:|---:|---:|---:|---:|---:|
| Control | 356.211 | 5.131 | 7.724 | 29.312 | 1.989 | 22.197 |
| λ=0.1 | 887.589 | 4.528 | 4.074 | 14.627 | 1.831 | 9.554 |

In this pair, λ=0.1 increased eRank and lowered all five PPLs. This control
had a late-training excursion and materially higher Train, Wiki, StarCoder and
WMT PPL than the published control mean. The cause remains unresolved.

## Read the native endpoints

[The metric reader](../../scripts/training/extract_run_metrics.py) reports the
source field, optimizer step and line for each metric in `metrics/train.jsonl`.

| Paper metric | Source | Selection |
|---|---|---|
| Train PPL | `train_loss_ema` | Exponential of the last logged EMA, with beta 0.99 |
| eRank | `erank_mean` | Last logged Shannon effective rank |
| StarCoder and Wiki PPL | `ood_ppl_ref_starcoder`, `ood_ppl_ref_wiki` | Each probe's last evaluation with its same-record target count |
| GSM8K and WMT cs-en PPL | `ood_ppl_gsm8k`, `ood_ppl_wmt_cs_en` | Each probe's last evaluation with its same-record target count |

In these recipes the last Train EMA is logged at step 1557, the last eRank at
step 1550 and the last probes at step 1500. The trainer drops the incomplete
accumulation window at the end of the token budget. A checkpoint reevaluation
would produce a separate measurement.

The reader reports malformed or incomplete final observations and checks
run status, training skips, provenance and expected coverage. It treats
zero-target evaluations as unavailable and excludes them from numerical
aggregates. It reads legacy zero-token loss 0 / PPL 1 records the same way.
Use `--aggregate` for mean and sample SD over the listed eligible executions.
To reproduce a seed-level summary, first average any repeated eligible
executions within each seed.

## Input and protocol limits

- **Inputs.** The release pins identify the inputs of the executions above.
  The model, tokenizer and dataset revisions read by the paper's runs were not
  recorded. For the two reference files the
  [data guide](../../scripts/data/README.md) gives an export command that
  reproduced the archived hashes; the revision read by the original export was
  also not recorded.
- **Historical runs.** Exact reconstruction from a historical source revision
  is unverified. Matching seed labels do not establish matching
  initialization, especially across changes to when the seed is applied. A
  recorded source commit alone does not establish a clean working tree.
- **Repeatability.** Earlier exact GPU comparisons failed both across source
  versions and between two executions of the same source. The latter
  establishes a lack of bitwise repeatability in that setup. The cause of the
  between-source differences was undetermined.
- **Weight decay.** Appendix F.1 lists 0.01, which is the configured value.
  The retained optimizer groups the only trainable parameters, the LoRA
  factors, at zero decay. A historical source revision associated with one
  control contains the same grouping.
- **Aya.** Appendix F.3 describes reporting validation PPL. The provider maps
  the requested validation split to source test. The inspected Hausa subset
  produces zero targets and no held-out measurement for these rows.
- **Precision.** The recipes keep the stored base dtype. The executions above
  used BF16 frozen weights and FP32 LoRA parameters. Inspect the actual dtype
  sets and input identities in `meta/inputs.json` for each new run.
- **Comparison.** Coverage counts and tiny fixture checks test different
  properties from a full-budget run. A seed-0 endpoint can be compared with
  historical endpoints and published summaries, with no implied equality to
  their multi-execution means.

## Other paper results: coverage

| Paper result | Where in v1 | Release scope |
|---|---|---|
| Dense and alternative adapters, including NB-LoRA | §3.2, §4.1–4.3, Figure 2, Tables 1–2 and 5 | Outside the recipe set |
| Rank sensitivity | §4.4, Figure 3, Table 9 | No recipe. The published grid is 4, 16, 128, 256 and 512 at λ=0, 0.01 and 0.1. Figure 3 averages repeated executions within seed before summarizing across seeds. No rank-256 recipe is included because its historical settings could not be fully verified. |
| Cross-model results | §4.4, Tables 6–8 and 10–14 | No recipe. Table 8 contains earlier Qwen2.5-3B-Instruct endpoints. |
| Aya schedule ablation and single-task results | §4.5, Table 3, Tables 15–24 | No recipe |
| Singular-direction analyses | §5, Table 4, Appendices H–I | Outside the implementation |

The [test guide](../../tests/README.md) and [parity guide](../../dev-tools/README.md)
describe validation on small fixtures. Full recipes require the pinned
model and datasets and the two reference files.
