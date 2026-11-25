# Training CLI

Run commands from the source tree with Python 3.13 and `uv`. Start with the
[paper recipes](../../config/training/paper/README.md) and
[data guide](../data/README.md). The
[reproduction contract](../../experiments/training/REPRODUCTION.md) maps native
metrics to the published reference.

## Start a run

~~~bash
uv run scripts/training/run_train.py \
  --config config/training/paper/mixture_lora_control.json \
  --run-uid mixture-control --device cuda --no-wandb
~~~

Use a fresh run UID for each new run. The default artifact root is
`artifacts/training`. Set `--output_dir` and `--cache_dir` to select other
locations. W&B is off by default. For optional logging, install the `wandb`
extra with `uv sync --locked --extra wandb` and explicitly pass `--wandb`.
The paper workflow uses native logs.

For a data preflight, add `--preflight-only`. It loads the recipe tokenizer,
checks the local reference paths and samples the configured data streams for
effective supervised targets. It exits before loading model weights or
writing run artifacts. It can need network access for uncached inputs.

### Configuration

[`RunConfig`](../../src/training/run_config.py) owns field validation, defaults
and serialization. The CLI rejects unknown fields. The selected route uses
`adaptation_method="lora"`, `adapter_type="standard_lora"` and assistant-only
SFT. Dense `ff` is retained as a lower-level compatibility path.

- `rank_penalty_type="none"` disables the penalty. `"entropy"` adds negative
  Rényi-2 entropy of the squared-singular-value distribution. The paper
  recipes sum the penalty over the adapted modules.
- A nonzero coefficient can ramp from `rank_penalty_initial_weight` (default
  zero) at `rank_penalty_start_step` to the configured terminal weight over
  `rank_penalty_warmup_steps`. The supported time schedules are linear and
  cosine. The paper recipes use a linear ramp from step 0 over 50 optimizer
  steps. LR warmup is independent.
- Use `base_model_revision` to pin Hub model and tokenizer loads and
  `dataset_revisions` to pin the Hub repositories used by training and
  evaluation. For a local snapshot path, any supplied revision must agree
  with the snapshot identity. Check the recorded input evidence after a run.
- The `--lora-rank` override leaves the configured alpha in place. Set both
  values in the config when changing the paper's rank and alpha together.
- The exponentiated Rényi-2 mode and active norm-gate settings are rejected.
  Retired compatibility fields load only at their inert values.

## Run artifacts and checkpoints

Under `artifacts/training/runs/<uid>/`, inspect:

| Path | Contents |
|---|---|
| `config/input.json`, `config/resolved.json` | Submitted and effective run settings |
| `meta/run.json`, `meta/git.json`, `meta/env.json` | Run status, source identity and environment of the original attempt |
| `meta/inputs.json` | Requested and recorded input identities, local hashes and actual dtypes |
| `meta/resume/<count>/` | The same source, environment and input records for each resume |
| `metrics/train.jsonl` | Native metric stream |
| `checkpoints/` | Local adapter/model checkpoints and restart state |

Use the artifact index to locate runs by config or readable name. Keep each
run's checkpoints and restart state together. Resume continues from the newest
complete local checkpoint and keeps the original run UID, configs and source
record. The listing shows failed and preempted runs, and marks runs that still
say `running` but have a checkpoint: a process killed without warning cannot
update its status.

~~~bash
uv run scripts/training/list_resumable_runs.py
uv run scripts/training/resume_run.py \
  --config config/training/paper/mixture_lora_control.json \
  --run-uid mixture-control -- --device cuda --no-wandb
~~~

Supply the original compatible config and any original overrides. For a
custom root, pass `--output-dir` to these helpers. The resume helper starts
`run_train.py` from the repository root, so a relative `--config` and the
relative paths inside the config resolve there; for a run launched from
another directory, call `run_train.py` from that directory with
`--resume-mode required --resume-from-run-uid <uid>`. Missing or damaged local
checkpoints and incompatible resume settings fail validation before anything
is written. Changing or introducing an input pin requires a new run. A fresh
run refuses a run directory that already holds metrics or checkpoints.

The checkpoint includes the restart state needed for continuation. A run
interrupted between checkpoints continues from its newest complete checkpoint,
so the steps after that checkpoint are trained and logged again. Resuming from
an older checkpoint is rejected while a later complete checkpoint exists. The
metric reader flags a run whose resume used a different or dirty source tree.

For a merged local snapshot from an adapter checkpoint, use
[`materialize_lora_checkpoint.py`](materialize_lora_checkpoint.py) with
`--run-uid` and a fresh `--out-dir`. The merge needs access to the base
model. Check the base snapshot identity before treating a merge as a
reconstruction of a pinned run.

### Known limits

- **Norm weights with LoRA.** The `mlp_w_down_and_norms` policy also trains
  normalization weights. An adapter checkpoint stores only the LoRA factors, so
  a resume or a merged snapshot of such a run starts from the pretrained
  normalization weights. The paper recipes use `mlp_w_down_only`.
- **Repeatability.** A resumed run replays the data stream from the checkpoint.
  Bitwise agreement with an uninterrupted run is checked on CPU fixtures only.
- **Stopping.** A run needs `max_tokens_to_train`, `max_optimizer_steps`,
  `max_epochs` on a finite stream, or `--train-one-epoch`; a new run with none
  of these is rejected. Training fails after 100 consecutive batches with a
  non-finite loss. A non-finite penalty or gradient is not detected before
  the optimizer step.
- **Unused settings.** `control_eval_every_optimizer_steps` and
  `epoch_boundary_behavior` are validated but have no effect. The control
  evaluation follows `eval_every_optimizer_steps`, and `max_epochs` always
  stops at the epoch boundary.
- **Evaluation splits.** Preflight opens the training split only. An
  unsupported validation, control or probe split name fails at the first
  evaluation.
- **Epoch scan.** With `max_tokens_to_train` at 0 the entrypoint counts one
  epoch of supervised targets before training, even when a step or epoch limit
  ends the run earlier.
- **Failed resume attempts.** A resume that fails before it records its
  inputs, for example at preflight, still counts as an attempt. The metric
  reader then marks the run `unverified_input_pins`.
- **Preemption exit status.** A run stopped by SIGTERM or SIGUSR1 writes a
  checkpoint, records `preempted` in `meta/run.json` and exits with status 0.
  Read the recorded status, not the exit code, before extracting metrics.

## Extract metrics

~~~bash
uv run scripts/training/extract_run_metrics.py \
  artifacts/training/runs/mixture-control \
  --expected-coverage config/training/paper/coverage/mixture_lora.json
~~~

The reader reports selected values with their metric source fields and steps,
and flags coverage, run-status and provenance problems. A zero-target
evaluation has zero tokens, null loss and PPL, and `zero_coverage` status in
native logs. The reader also treats legacy zero-token placeholders as
unavailable. For a mean and sample SD over listed executions, pass
`--aggregate`. The
[reproduction contract](../../experiments/training/REPRODUCTION.md#read-the-native-endpoints)
defines Train EMA PPL, probe PPL and Shannon eRank.
