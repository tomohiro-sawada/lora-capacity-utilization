# Training

[`RunConfig`](run_config.py) validates and serializes single-run settings.
[`CausalLmTrainer`](trainer.py) runs supervised fine-tuning with gradient
accumulation, target-token budgets and periodic evaluation. Standard LoRA
supports the logarithmic Rényi-2 penalty and its zero control. Dense `ff`
is retained for lower-level compatibility.

- [Rank penalties](rank_penalties.py) computes the logarithmic Rényi-2
  penalty from reduced Gram matrices and provides rank diagnostics.
- [Objective composition](objective_builder.py) combines the penalty with
  language-modeling loss on a time-based schedule.
- [Optimizer construction](optimizer_factory.py) assigns the LoRA factors to
  a zero-weight-decay group. [LR schedules](lr_schedule.py) are independent
  of the penalty schedule.
- [Metric logging](metrics_logger.py) writes native records. Zero-target
  evaluations use null loss and PPL and explicit zero-coverage status.
- [Run artifacts](run_artifact_writer.py) preserve configs and run identity.
  [Resume resolution](resume_resolver.py) and
  [restart state](restart_state.py) support validated local continuation.

The [training guide](../../scripts/training/README.md) documents the single-run
CLI, local checkpoints and native metric reader. The
[reproduction contract](../../experiments/training/REPRODUCTION.md) maps logged
metrics to the published results.
