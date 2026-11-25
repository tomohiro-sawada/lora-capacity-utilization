"""Core trainer: consumes model, dataloader, optimizer, config, artifact writer.

CausalLmTrainer runs the training loop with gradient accumulation, token-budget
stopping, EMA logging, fixed-step checkpointing, and validation.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader

from data.collators import DynamicPaddingCollator
from data.dataset_loader import (
    create_block_dataset_for_dataset_id,
    create_block_dataset_for_run,
)
from training.checkpoint_policy import (
    EarlyStoppingPolicy,
    FixedStepCheckpointPolicy,
)
from training.debug_dumper import DebugDumpEvent, DebugDumper, build_debug_dump_payload
from training.adapter_diagnostics import compute_lora_norm_metrics
from training.loss_tracker import ExponentialMovingAverageTracker, TokenLossAccumulator
from training.lr_schedule import linear_warmup_multiplier, warmup_cosine_multiplier
from training.ff_rank_metrics import FfDeltaWeightRankLogger
from training.objective_builder import (
    build_objective_terms,
    effective_rank_penalty_weight,
    get_rank_metrics_for_logging,
    should_record_rank_metrics_this_step,
)
from training.data_cursor import (
    build_data_cursor_state,
    should_use_stream_cursor,
    skip_blocks_from_state_dict,
)
from training.preemption import TrainingPreempted, preemption_requested
from training.restart_state import (
    TrainerRestartState,
    capture_rng_state,
    restore_rng_state,
    save_restart_state,
)
from training.resume_resolver import promote_resume_latest
from training.run_artifact_writer import RunArtifactWriter
from training.seed_control import set_global_seed
from training.step_diagnostics import (
    TokenAudit,
    UpdateRatioTracker,
    compute_grad_diagnostics,
    count_parameters,
    with_metric_suffix,
)

if TYPE_CHECKING:
    from transformers import PreTrainedTokenizerBase

from training.run_config import RunConfig

# Consecutive training batches with a non-finite loss before the run fails.
MAX_CONSECUTIVE_NONFINITE_BATCHES = 100


def _collate_blocks(batches: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
    """Stack block dicts into batch tensors (long dtype for ids and labels)."""
    return {
        "input_ids": torch.tensor([b["input_ids"] for b in batches], dtype=torch.long),
        "attention_mask": torch.tensor(
            [b["attention_mask"] for b in batches], dtype=torch.long
        ),
        "labels": torch.tensor([b["labels"] for b in batches], dtype=torch.long),
    }


def _collate_fn_for_config(
    config: RunConfig, tokenizer: PreTrainedTokenizerBase
) -> Any:
    """Return the collate callable for the config's batch_padding strategy."""
    if config.batch_padding == "dynamic":
        pad_id = getattr(tokenizer, "pad_token_id", None) or getattr(
            tokenizer, "eos_token_id", 0
        )
        return DynamicPaddingCollator(pad_token_id=pad_id)
    return _collate_blocks


def _count_supervised_targets(labels: torch.Tensor) -> int:
    """Count positions that contribute to loss after causal shift (labels[..., 1:] != -100).

    HF causal LM loss is computed over labels[..., 1:], so this matches what the
    model actually uses. Returns 0 for sequences shorter than 2.
    """
    if labels.size(1) < 2:
        return 0
    return (labels[:, 1:] != -100).sum().item()


class CausalLmTrainer:
    """Trainer for causal LM: one run with config, artifact writer, and policies."""

    def __init__(
        self,
        model: torch.nn.Module,
        train_dataloader: DataLoader,
        optimizer: torch.optim.Optimizer,
        config: RunConfig,
        artifact_writer: RunArtifactWriter,
        tokenizer: PreTrainedTokenizerBase,
        *,
        cache_dir: str | None = None,
    ) -> None:
        """Initialize trainer.

        Args:
            model: Causal LM (FF or LoRA); must be on target device.
            train_dataloader: DataLoader yielding batch dicts (input_ids, attention_mask, labels).
            optimizer: Optimizer for trainable parameters.
            config: Validated run config.
            artifact_writer: Where to write config, metrics, checkpoints.
            tokenizer: For validation dataset and checkpoint saves.
            cache_dir: Optional HF dataset cache for validation dataset.
        """
        self._model = model
        self._train_dataloader = train_dataloader
        self._optimizer = optimizer
        self._config = config
        self._writer = artifact_writer
        self._tokenizer = tokenizer
        self._cache_dir = cache_dir
        self._device = next(model.parameters()).device
        self._ema = ExponentialMovingAverageTracker(config.loss_ema_beta)
        self._fixed_step_policy = (
            FixedStepCheckpointPolicy(config.checkpoint_every_optimizer_steps)
            if config.checkpoint_every_optimizer_steps is not None
            else None
        )
        self._early_stop_policy = (
            EarlyStoppingPolicy(
                config.early_stop_train_loss_threshold,
                use_ema=True,
            )
            if config.enable_early_stopping
            and config.early_stop_train_loss_threshold is not None
            else None
        )
        self._lr_scheduler: LambdaLR | None = None
        if config.lr_schedule_type == "linear_warmup":
            if config.warmup_steps > 0:
                ws = config.warmup_steps

                def lr_lambda(step: int, w: int = ws) -> float:
                    return linear_warmup_multiplier(step, w)

                self._lr_scheduler = LambdaLR(optimizer, lr_lambda)
        elif config.lr_schedule_type == "warmup_cosine":
            tot = config.lr_schedule_total_optimizer_steps
            if tot is None:
                raise RuntimeError(
                    "lr_schedule_total_optimizer_steps must be set for warmup_cosine; "
                    "ensure RunConfig.validate() ran before CausalLmTrainer."
                )
            ws = config.warmup_steps
            mr = config.lr_min_ratio

            def lr_lambda(step: int, t: int = tot, w: int = ws, m: float = mr) -> float:
                return warmup_cosine_multiplier(step, w, t, m)

            self._lr_scheduler = LambdaLR(optimizer, lr_lambda)
        else:
            raise ValueError(f"Unknown lr_schedule_type: {config.lr_schedule_type!r}")

        self._ff_rank_logger: FfDeltaWeightRankLogger | None = None
        if config.record_rank_metrics and config.adaptation_method == "ff":
            self._ff_rank_logger = FfDeltaWeightRankLogger(
                model,
                svd_device=config.ff_rank_metric_svd_device,
                rank_penalty_eps=config.rank_penalty_eps,
            )

        self._update_ratio_tracker: UpdateRatioTracker | None = None
        if config.update_ratio_every_optimizer_steps is not None:
            self._update_ratio_tracker = UpdateRatioTracker(
                model,
                patterns=(
                    list(config.update_ratio_track_patterns)
                    if config.update_ratio_track_patterns
                    else None
                ),
            )

        self._debug_dumper = DebugDumper(
            max_events=config.debug_dump_max_events,
            cooldown_optimizer_steps=config.debug_dump_cooldown_optimizer_steps,
        )
        self._last_checkpointed_step: int = -1
        # Directory of the checkpoint written at ``_last_checkpointed_step`` by this
        # attempt (None after a resume, until this attempt writes one).
        self._last_checkpoint_dir: Path | None = None
        self._microbatches_consumed_total: int = 0
        self._last_rank_penalty_aux_metrics: dict[str, float] = {}
        self._blocks_consumed_total: int = 0

    def _log_nonfinite_loss_skipped(
        self,
        *,
        phase: str,
        supervised_tokens: int,
        category: str | None = None,
        step: int | None = None,
    ) -> None:
        """Expose filtered losses without serializing NaN/Inf or inventing eval steps."""
        event: dict[str, Any] = {
            "event": "nonfinite_loss_skipped",
            "phase": phase,
            "supervised_tokens": supervised_tokens,
        }
        if category is not None:
            event["category"] = category
        if step is not None:
            event["step"] = step
        self._writer.append_metrics(event)

    def _save_restart_state_at_dir(
        self,
        checkpoint_dir: Path,
        *,
        step: int,
        tokens_seen: int,
        completed_epochs: int,
        microbatches_consumed_total: int,
    ) -> None:
        """Write ``restart_state.pt`` next to a step checkpoint for resume."""
        py_rng, torch_rng, cuda_rng = capture_rng_state()
        sched_state = (
            self._lr_scheduler.state_dict() if self._lr_scheduler is not None else None
        )
        cursor_payload = build_data_cursor_state(
            skip_blocks=self._blocks_consumed_total
        )
        state = TrainerRestartState(
            step=step,
            tokens_seen=tokens_seen,
            completed_epochs=completed_epochs,
            microbatches_consumed_total=microbatches_consumed_total,
            optimizer_state_dict=self._optimizer.state_dict(),
            lr_scheduler_state_dict=sched_state,
            ema_value=self._ema.current_ema,
            last_checkpointed_step=step,
            python_rng_state=py_rng,
            torch_rng_state=torch_rng,
            cuda_rng_state_all=cuda_rng,
            data_cursor_state=cursor_payload,
        )
        save_restart_state(checkpoint_dir / "restart_state.pt", state)
        try:
            dc_path = checkpoint_dir / "data_cursor.json"
            dc_path.write_text(json.dumps(cursor_payload, indent=2), encoding="utf-8")
        except OSError:
            pass

    def _save_final_step_checkpoint_if_needed(
        self,
        step: int,
        *,
        tokens_seen: int,
        completed_epochs: int,
        microbatches_consumed_total: int,
    ) -> None:
        """Persist a step checkpoint at run end if the periodic policy never fired.

        Continual-learning and eval entrypoints assume at least one
        ``checkpoints/step/...`` directory. When ``checkpoint_every_optimizer_steps``
        exceeds the number of optimizer steps completed, :class:`FixedStepCheckpointPolicy`
        never triggers; this writes once at the last completed step.
        """
        if self._fixed_step_policy is None:
            return
        if step <= 0:
            return
        if self._last_checkpointed_step == step:
            # The periodic checkpoint at this step is the final one; name it in
            # the alias when the alias cadence skipped it.
            if (
                self._last_checkpoint_dir is not None
                and not self._should_promote_resume_alias(step)
            ):
                self._maybe_promote_resume_checkpoint(
                    self._last_checkpoint_dir, step=step, reason="final_step"
                )
            return
        ckpt_dir = self._writer.save_checkpoint(
            step=step,
            model=self._model,
            tokenizer=self._tokenizer,
            kind="step",
            metadata={"step": step, "is_final": True},
        )
        self._last_checkpointed_step = step
        self._last_checkpoint_dir = ckpt_dir
        self._save_restart_state_at_dir(
            ckpt_dir,
            step=step,
            tokens_seen=tokens_seen,
            completed_epochs=completed_epochs,
            microbatches_consumed_total=microbatches_consumed_total,
        )
        self._maybe_promote_resume_checkpoint(ckpt_dir, step=step, reason="final_step")

    def _run_dir_for_promotion(self) -> Path | None:
        writer = self._writer
        if (
            getattr(writer, "_use_new_layout", False)
            and getattr(writer, "_run_paths", None) is not None
        ):
            return writer._run_paths.run_dir
        return None

    def _should_promote_resume_alias(self, step: int) -> bool:
        every = self._config.resume_checkpoint_every_optimizer_steps
        if every is None or every <= 0:
            return True
        return step % every == 0

    def _maybe_promote_resume_checkpoint(
        self,
        checkpoint_dir: Path,
        *,
        step: int,
        reason: str,
    ) -> None:
        run_dir = self._run_dir_for_promotion()
        if run_dir is None:
            return
        # The alias cadence thins periodic promotions only. The last checkpoint
        # of an attempt is always the one to continue from.
        if reason == "periodic" and not self._should_promote_resume_alias(step):
            return
        promote_resume_latest(
            run_dir,
            checkpoint_dir=checkpoint_dir,
            step=step,
            reason=reason,
        )

    def _raise_if_preemption_pending(
        self,
        step: int,
        *,
        tokens_seen: int,
        completed_epochs: int,
        microbatches_consumed_total: int,
    ) -> None:
        if not preemption_requested():
            return
        # A periodic checkpoint just written at this step is already complete.
        # Saving again would reopen its files in place, and a kill during that
        # write would damage the checkpoint the run should resume from.
        if self._last_checkpointed_step != step:
            ckpt_dir = self._writer.save_checkpoint(
                step=step,
                model=self._model,
                tokenizer=self._tokenizer,
                kind="step",
                metadata={"step": step, "preemption": True},
            )
            self._last_checkpointed_step = step
            self._last_checkpoint_dir = ckpt_dir
            self._save_restart_state_at_dir(
                ckpt_dir,
                step=step,
                tokens_seen=tokens_seen,
                completed_epochs=completed_epochs,
                microbatches_consumed_total=microbatches_consumed_total,
            )
            self._maybe_promote_resume_checkpoint(
                ckpt_dir, step=step, reason="preemption"
            )
        elif (
            self._last_checkpoint_dir is not None
            and not self._should_promote_resume_alias(step)
        ):
            # Already saved and complete; only the alias cadence skipped it.
            self._maybe_promote_resume_checkpoint(
                self._last_checkpoint_dir, step=step, reason="preemption"
            )
        self._writer.append_metrics(
            {
                "step": step,
                "tokens_seen": tokens_seen,
                "event": "preemption_checkpoint",
            }
        )
        raise TrainingPreempted()

    def train(self, *, resume_state: TrainerRestartState | None = None) -> None:
        """Run training until token budget or early stop.

        Args:
            resume_state: Optional snapshot from ``restart_state.pt`` to continue
                step/token counters, optimizer, schedulers, EMA, and RNG.
        """
        config = self._config
        if resume_state is None:
            set_global_seed(config.random_seed, seed_cuda=self._device.type == "cuda")
            self._blocks_consumed_total = 0
        else:
            self._blocks_consumed_total = skip_blocks_from_state_dict(
                resume_state.data_cursor_state
            )
        if resume_state is None:
            self._writer.write_config(config)
            self._writer.write_tokenizer(self._tokenizer)
        if resume_state is None:
            # Log run-level schedule metadata explicitly (distinct from rank-penalty ramp).
            # This makes it visible in metrics.jsonl and in W&B charts without relying on
            # users to inspect the W&B config panel.
            self._writer.append_metrics(
                {
                    "step": 0,
                    "tokens_seen": 0,
                    # Learning-rate scheduler (optimizer LR)
                    "lr_schedule/type": config.lr_schedule_type,
                    "lr_schedule/warmup_steps": int(config.warmup_steps),
                    "lr_schedule/total_optimizer_steps": (
                        int(config.lr_schedule_total_optimizer_steps)
                        if config.lr_schedule_total_optimizer_steps is not None
                        else None
                    ),
                    "lr_schedule/min_ratio": float(config.lr_min_ratio),
                    # Rank-penalty scheduler (objective weighting)
                    "rank_penalty_schedule/type": config.rank_penalty_schedule_type,
                    "rank_penalty_schedule/warmup_steps": int(
                        config.rank_penalty_warmup_steps
                    ),
                    "rank_penalty_schedule/start_step": int(
                        config.rank_penalty_start_step
                    ),
                    "rank_penalty_schedule/initial_weight": (
                        float(config.rank_penalty_initial_weight)
                        if config.rank_penalty_initial_weight is not None
                        else None
                    ),
                    # Inert config metadata retained for native-log compatibility.
                    "rank_penalty_geometry/type": config.rank_penalty_geometry_type,
                    "rank_penalty_geometry/e_on": float(
                        config.rank_penalty_geometry_e_on
                    ),
                    "rank_penalty_geometry/e_full": float(
                        config.rank_penalty_geometry_e_full
                    ),
                    "rank_penalty_geometry/alpha": float(
                        config.rank_penalty_geometry_alpha
                    ),
                    "rank_penalty_geometry/aggregate": (
                        config.rank_penalty_geometry_aggregate
                    ),
                    "rank_penalty_geometry/detach": float(
                        config.rank_penalty_geometry_detach
                    ),
                }
            )

            if config.log_param_counts:
                total_p, trainable_p = count_parameters(self._model)
                frozen_p = total_p - trainable_p
                trainable_frac = trainable_p / total_p if total_p else 0.0
                self._writer.append_metrics(
                    {
                        "step": 0,
                        "tokens_seen": 0,
                        "params/total": float(total_p),
                        "params/trainable": float(trainable_p),
                        "params/frozen": float(frozen_p),
                        "params/trainable_fraction": float(trainable_frac),
                    }
                )

            if config.baseline_eval_at_start:
                baseline_val_loss, baseline_val_tokens, baseline_status = (
                    self._validation_loss_measurement(step=0)
                )
                baseline_metrics = {
                    "step": 0,
                    "tokens_seen": 0,
                    "baseline/val_loss": baseline_val_loss,
                    "baseline/val_tokens": float(baseline_val_tokens),
                    "baseline/val_ppl": (
                        math.exp(baseline_val_loss)
                        if baseline_val_loss is not None
                        else None
                    ),
                }
                if baseline_status is not None:
                    baseline_metrics["baseline/val_status"] = baseline_status
                self._writer.append_metrics(baseline_metrics)

            # Reference-corpus OOD is otherwise only logged on eval_every_optimizer_steps,
            # which makes W&B dashboards look empty for long stretches. Log once at step 0
            # (same keys as periodic eval) so charts and file-based metrics show ood/* early
            # and missing local_jsonl paths fail fast.
            if config.ood_eval_datasets:
                ood_baseline = self.evaluate_ood_losses(step=0)
                self._writer.append_metrics(
                    {
                        "step": 0,
                        "tokens_seen": 0,
                        **ood_baseline,
                    }
                )
        else:
            self._optimizer.load_state_dict(resume_state.optimizer_state_dict)
            if self._lr_scheduler is not None:
                if resume_state.lr_scheduler_state_dict is not None:
                    self._lr_scheduler.load_state_dict(
                        resume_state.lr_scheduler_state_dict
                    )
            self._ema.restore(resume_state.ema_value)
            self._last_checkpointed_step = resume_state.last_checkpointed_step
            self._writer.append_metrics(
                {
                    "step": int(resume_state.step),
                    "tokens_seen": int(resume_state.tokens_seen),
                    "event": "resume",
                    "resume_from_optimizer_step": int(resume_state.step),
                    "resume_tokens_seen": int(resume_state.tokens_seen),
                    "resume_microbatches_consumed_total": int(
                        resume_state.microbatches_consumed_total
                    ),
                    "resume_skip_blocks": int(self._blocks_consumed_total),
                    "resume_used_stream_cursor": float(
                        bool(should_use_stream_cursor(resume_state))
                    ),
                }
            )

        self._model.train()
        if resume_state is None:
            step = 0
            tokens_seen = 0
            completed_epochs = 0
            microbatches_consumed_total = 0
        else:
            step = resume_state.step
            tokens_seen = resume_state.tokens_seen
            completed_epochs = resume_state.completed_epochs
            microbatches_consumed_total = resume_state.microbatches_consumed_total
            restore_rng_state(resume_state)
        accum_loss_sum = 0.0
        accum_total_sum = 0.0
        accum_tokens = 0
        accum_micro = 0
        accum_penalty_unweighted_sum = 0.0
        accum_penalty_micro = 0
        token_audit: TokenAudit | None = (
            TokenAudit() if config.log_token_audit else None
        )
        penalty_active = (
            config.rank_penalty_type != "none" and config.rank_penalty_weight > 0
        )
        grad_accum_steps = config.gradient_accumulation_steps
        max_tokens = (
            config.max_tokens_to_train if config.max_tokens_to_train > 0 else None
        )
        max_optimizer_steps = config.max_optimizer_steps
        max_epochs = config.max_epochs

        train_iter = iter(self._train_dataloader)
        last_batch_for_dump: dict[str, torch.Tensor] | None = None
        consecutive_nonfinite_batches = 0

        if (
            resume_state is not None
            and resume_state.microbatches_consumed_total > 0
            and not should_use_stream_cursor(resume_state)
        ):
            skip_remaining = resume_state.microbatches_consumed_total
            while skip_remaining > 0:
                try:
                    skip_batch = next(train_iter)
                except StopIteration:
                    # The restored epoch count already includes this boundary.
                    self._blocks_consumed_total = 0
                    train_iter = iter(self._train_dataloader)
                    continue
                self._blocks_consumed_total += int(skip_batch["input_ids"].shape[0])
                skip_batch = {
                    k: (v.to(self._device) if isinstance(v, torch.Tensor) else v)
                    for k, v in skip_batch.items()
                }
                skip_n = _count_supervised_targets(skip_batch["labels"])
                if skip_n == 0:
                    continue
                skip_remaining -= 1

        def _apply_optimizer_step() -> bool:
            """Apply one optimizer step from accumulated gradients.

            Returns:
                True when training should stop immediately after this step.
            """
            nonlocal step
            nonlocal accum_micro
            nonlocal accum_loss_sum
            nonlocal accum_total_sum
            nonlocal accum_tokens
            nonlocal accum_penalty_unweighted_sum
            nonlocal accum_penalty_micro
            nonlocal token_audit
            nonlocal completed_epochs
            extra_metrics: dict[str, Any] = {}
            grad_metrics_preclip: dict[str, float] = {}
            if config.log_grad_diagnostics or config.max_grad_norm is not None:
                grad_metrics_preclip = compute_grad_diagnostics(self._model)
            grad_norm_trigger = False
            if (
                config.debug_trigger_grad_norm_l2 is not None
                and grad_metrics_preclip
                and float(grad_metrics_preclip.get("grad/global_norm_l2", 0.0))
                > float(config.debug_trigger_grad_norm_l2)
            ):
                grad_norm_trigger = True
            if config.log_grad_diagnostics:
                extra_metrics.update(grad_metrics_preclip)
            if config.max_grad_norm is not None:
                extra_metrics.update(
                    with_metric_suffix(
                        grad_metrics_preclip,
                        suffix="preclip",
                        keys=("grad/global_norm_l2", "grad/max_abs"),
                    )
                )
                global_norm_preclip = grad_metrics_preclip.get(
                    "grad/global_norm_l2", 0.0
                )
                clip_threshold = float(config.max_grad_norm)
                extra_metrics["clip/threshold"] = clip_threshold
                extra_metrics["clip_applied"] = (
                    1.0 if global_norm_preclip > clip_threshold else 0.0
                )
                torch.nn.utils.clip_grad_norm_(
                    self._model.parameters(),
                    max_norm=clip_threshold,
                )
                grad_metrics_postclip = compute_grad_diagnostics(self._model)
                extra_metrics.update(
                    with_metric_suffix(
                        grad_metrics_postclip,
                        suffix="postclip",
                        keys=("grad/global_norm_l2", "grad/max_abs"),
                    )
                )

            next_step = step + 1
            snapshot_update = (
                self._update_ratio_tracker is not None
                and self._update_ratio_tracker.num_tracked > 0
                and config.update_ratio_every_optimizer_steps is not None
                and next_step % config.update_ratio_every_optimizer_steps == 0
            )
            if snapshot_update and self._update_ratio_tracker is not None:
                self._update_ratio_tracker.snapshot_before_step()

            self._optimizer.step()
            if self._lr_scheduler is not None:
                self._lr_scheduler.step()
            self._optimizer.zero_grad()
            step += 1
            accum_micro = 0

            if last_batch_for_dump is not None:
                if (
                    config.debug_dump_first_n_optimizer_steps > 0
                    and step <= config.debug_dump_first_n_optimizer_steps
                    and self._debug_dumper.should_dump(step=step)
                ):
                    pilot_event = DebugDumpEvent(
                        kind="pilot_sample",
                        step=step,
                        epoch=completed_epochs,
                        tokens_seen=tokens_seen,
                        batch=last_batch_for_dump,
                        diagnostics={"source": "debug_dump_first_n_optimizer_steps"},
                    )
                    pilot_payload = build_debug_dump_payload(
                        event=pilot_event,
                        tokenizer=self._tokenizer,
                        decode_tokens=config.debug_dump_decode_tokens,
                        text_max_chars=config.debug_dump_text_max_chars,
                    )
                    self._writer.write_debug_dump(
                        step=step,
                        kind_suffix="pilot_sample",
                        payload=pilot_payload,
                    )
                    self._debug_dumper.record_dump_written(step=step)
                if grad_norm_trigger and self._debug_dumper.should_dump(step=step):
                    grad_event = DebugDumpEvent(
                        kind="grad_norm_trigger",
                        step=step,
                        epoch=completed_epochs,
                        tokens_seen=tokens_seen,
                        batch=last_batch_for_dump,
                        diagnostics=dict(grad_metrics_preclip),
                    )
                    grad_payload = build_debug_dump_payload(
                        event=grad_event,
                        tokenizer=self._tokenizer,
                        decode_tokens=config.debug_dump_decode_tokens,
                        text_max_chars=config.debug_dump_text_max_chars,
                    )
                    self._writer.write_debug_dump(
                        step=step,
                        kind_suffix="grad_norm_trigger",
                        payload=grad_payload,
                    )
                    self._debug_dumper.record_dump_written(step=step)

            if snapshot_update and self._update_ratio_tracker is not None:
                extra_metrics.update(self._update_ratio_tracker.compute_after_step())
            if (
                config.adaptation_method == "lora"
                and config.log_adapter_diagnostics
                and (
                    config.adapter_diagnostics_every_optimizer_steps is None
                    or step % config.adapter_diagnostics_every_optimizer_steps == 0
                )
            ):
                extra_metrics.update(compute_lora_norm_metrics(self._model))

            loss_raw = accum_loss_sum / accum_tokens if accum_tokens else 0.0
            objective_total = accum_total_sum / accum_tokens if accum_tokens else 0.0
            prev_ema = self._ema.current_ema
            loss_spike_trigger = False
            if (
                config.debug_trigger_loss_spike_ratio is not None
                and prev_ema is not None
                and prev_ema > 0
                and loss_raw
                > float(config.debug_trigger_loss_spike_ratio) * float(prev_ema)
            ):
                loss_spike_trigger = True
            loss_ema = self._ema.update(loss_raw)

            if (
                loss_spike_trigger
                and last_batch_for_dump is not None
                and self._debug_dumper.should_dump(step=step)
            ):
                spike_event = DebugDumpEvent(
                    kind="loss_spike_trigger",
                    step=step,
                    epoch=completed_epochs,
                    tokens_seen=tokens_seen,
                    batch=last_batch_for_dump,
                    diagnostics={
                        "loss_raw": loss_raw,
                        "loss_ema_prev": float(prev_ema)
                        if prev_ema is not None
                        else None,
                        "ratio": float(config.debug_trigger_loss_spike_ratio)
                        if config.debug_trigger_loss_spike_ratio is not None
                        else None,
                    },
                )
                spike_payload = build_debug_dump_payload(
                    event=spike_event,
                    tokenizer=self._tokenizer,
                    decode_tokens=config.debug_dump_decode_tokens,
                    text_max_chars=config.debug_dump_text_max_chars,
                )
                self._writer.write_debug_dump(
                    step=step,
                    kind_suffix="loss_spike_trigger",
                    payload=spike_payload,
                )
                self._debug_dumper.record_dump_written(step=step)

            if penalty_active and accum_penalty_micro > 0:
                extra_metrics["rank_penalty_unweighted"] = (
                    accum_penalty_unweighted_sum / accum_penalty_micro
                )

            if token_audit is not None:
                extra_metrics.update(token_audit.to_metrics())

            if self._last_rank_penalty_aux_metrics:
                extra_metrics.update(self._last_rank_penalty_aux_metrics)

            self._log_and_checkpoint(
                step,
                tokens_seen,
                loss_raw,
                loss_ema,
                objective_total=objective_total,
                extra_metrics=extra_metrics if extra_metrics else None,
                completed_epochs=completed_epochs,
                microbatches_consumed_total=microbatches_consumed_total,
            )
            accum_loss_sum = 0.0
            accum_total_sum = 0.0
            accum_tokens = 0
            accum_penalty_unweighted_sum = 0.0
            accum_penalty_micro = 0
            if token_audit is not None:
                token_audit = TokenAudit()

            if (
                config.sanity_generate_every_optimizer_steps is not None
                and config.sanity_generate_prompt
                and step % config.sanity_generate_every_optimizer_steps == 0
            ):
                self._run_sanity_generation(step)

            if self._early_stop_policy and self._early_stop_policy.should_stop(
                loss_raw, loss_ema
            ):
                return True
            if (
                config.eval_every_optimizer_steps
                and step % config.eval_every_optimizer_steps == 0
            ):
                val_loss, val_tokens, val_status = self._validation_loss_measurement(
                    step=step
                )
                metrics: dict[str, Any] = {
                    "step": step,
                    "tokens_seen": tokens_seen,
                    "train_loss_raw": loss_raw,
                    "train_loss_ema": loss_ema,
                    "objective_total": objective_total,
                    "rank_penalty": objective_total - loss_raw,
                    "rank_penalty_type": config.rank_penalty_type,
                    "lr": self._optimizer.param_groups[0]["lr"],
                    "sft_val_loss": val_loss,
                    "sft_val_tokens": val_tokens,
                    # Backward-compatible aliases used by existing dashboards.
                    "val_loss": val_loss,
                    "val_tokens": val_tokens,
                }
                if val_status is not None:
                    metrics.update(
                        {
                            "sft_val_ppl": None,
                            "sft_val_status": val_status,
                            "val_ppl": None,
                            "val_status": val_status,
                        }
                    )
                if (
                    config.rank_penalty_type != "none"
                    and config.rank_penalty_weight > 0
                ):
                    used_step = max(0, step - 1)
                    metrics["rank_penalty_weight_effective"] = (
                        effective_rank_penalty_weight(config, used_step)
                    )
                if config.control_dataset_id is not None:
                    ctrl_loss, ctrl_tokens, ctrl_status = (
                        self._control_loss_measurement(step=step)
                    )
                    metrics["control_loss"] = ctrl_loss
                    metrics["control_tokens"] = ctrl_tokens
                    metrics["control_ppl"] = (
                        math.exp(ctrl_loss) if ctrl_loss is not None else None
                    )
                    if ctrl_status is not None:
                        metrics["control_status"] = ctrl_status
                if config.ood_eval_datasets:
                    metrics.update(self.evaluate_ood_losses(step=step))
                self._writer.append_metrics(metrics)

            if max_optimizer_steps is not None and step >= max_optimizer_steps:
                return True
            self._raise_if_preemption_pending(
                step,
                tokens_seen=tokens_seen,
                completed_epochs=completed_epochs,
                microbatches_consumed_total=microbatches_consumed_total,
            )
            return False

        while True:
            if max_tokens is not None and tokens_seen >= max_tokens:
                break
            if max_optimizer_steps is not None and step >= max_optimizer_steps:
                break
            try:
                batch = next(train_iter)
            except StopIteration:
                if accum_micro > 0:
                    should_stop = _apply_optimizer_step()
                    if should_stop:
                        self._save_final_step_checkpoint_if_needed(
                            step,
                            tokens_seen=tokens_seen,
                            completed_epochs=completed_epochs,
                            microbatches_consumed_total=microbatches_consumed_total,
                        )
                        return
                completed_epochs += 1
                # The stream cursor is a position within the current epoch.
                self._blocks_consumed_total = 0
                self._writer.append_metrics(
                    {
                        "event": "epoch_end",
                        "epoch": completed_epochs,
                        "step": step,
                        "tokens_seen": tokens_seen,
                    }
                )
                if max_epochs is not None and completed_epochs >= max_epochs:
                    break
                train_iter = iter(self._train_dataloader)
                continue

            batch = {
                k: (v.to(self._device) if isinstance(v, torch.Tensor) else v)
                for k, v in batch.items()
            }
            # The stream cursor counts every block pulled from the loader,
            # including batches skipped below, so that a resume continues
            # after exactly the blocks this attempt has already read.
            self._blocks_consumed_total += int(batch["input_ids"].shape[0])
            outputs = self._model(**batch)
            lm_loss = outputs.loss
            if lm_loss is None:
                raise RuntimeError("Model did not return loss")
            n_tokens = _count_supervised_targets(batch["labels"])
            if n_tokens == 0:
                continue
            if not torch.isfinite(lm_loss).item():
                self._log_nonfinite_loss_skipped(
                    phase="train", supervised_tokens=n_tokens, step=step
                )
                if self._debug_dumper.should_dump(step=step):
                    nf_event = DebugDumpEvent(
                        kind="nonfinite_loss",
                        step=step,
                        epoch=completed_epochs,
                        tokens_seen=tokens_seen,
                        batch=batch,
                        diagnostics={"lm_loss_is_finite": False},
                    )
                    nf_payload = build_debug_dump_payload(
                        event=nf_event,
                        tokenizer=self._tokenizer,
                        decode_tokens=config.debug_dump_decode_tokens,
                        text_max_chars=config.debug_dump_text_max_chars,
                    )
                    self._writer.write_debug_dump(
                        step=step,
                        kind_suffix="nonfinite_loss",
                        payload=nf_payload,
                    )
                    self._debug_dumper.record_dump_written(step=step)
                # A skipped batch advances neither the step nor the token count.
                # Once the weights are non-finite every later batch is skipped,
                # so without a bound the loop would never reach a stop criterion.
                consecutive_nonfinite_batches += 1
                if consecutive_nonfinite_batches >= MAX_CONSECUTIVE_NONFINITE_BATCHES:
                    raise RuntimeError(
                        f"Training stopped at step {step}: the loss was non-finite "
                        f"for {consecutive_nonfinite_batches} consecutive batches."
                    )
                continue
            consecutive_nonfinite_batches = 0

            objective_terms = build_objective_terms(
                config,
                self._model,
                lm_loss,
                step,
                include_rank_diagnostics=False,
            )
            total_loss = objective_terms.total_loss / grad_accum_steps
            total_loss.backward()

            if token_audit is not None:
                token_audit.update(batch, tokens_supervised=n_tokens)
            if penalty_active:
                accum_penalty_unweighted_sum += float(
                    objective_terms.penalty_term.detach().item()
                )
                accum_penalty_micro += 1
                self._last_rank_penalty_aux_metrics = {
                    "rank_penalty_weight_time": objective_terms.metrics[
                        "rank_penalty_weight_time"
                    ],
                    "rank_penalty_weight_effective": objective_terms.metrics[
                        "rank_penalty_weight_effective"
                    ],
                }

            accum_loss_sum += lm_loss.item() * n_tokens
            accum_total_sum += objective_terms.total_loss.item() * n_tokens
            accum_tokens += n_tokens
            tokens_seen += n_tokens
            accum_micro += 1
            microbatches_consumed_total += 1

            if accum_micro >= grad_accum_steps:
                last_batch_for_dump = batch
                should_stop = _apply_optimizer_step()
                if should_stop:
                    self._save_final_step_checkpoint_if_needed(
                        step,
                        tokens_seen=tokens_seen,
                        completed_epochs=completed_epochs,
                        microbatches_consumed_total=microbatches_consumed_total,
                    )
                    return
            elif preemption_requested() and accum_micro > 0:
                # Flush partial gradient accumulation so we can checkpoint at a coherent
                # optimizer boundary before SIGTERM grace expires (scale grads so the
                # step matches a full accumulation window in expectation).
                scale = float(grad_accum_steps) / float(accum_micro)
                for parameter in self._model.parameters():
                    grad = getattr(parameter, "grad", None)
                    if grad is not None:
                        grad.mul_(scale)
                last_batch_for_dump = batch
                should_stop = _apply_optimizer_step()
                if should_stop:
                    self._save_final_step_checkpoint_if_needed(
                        step,
                        tokens_seen=tokens_seen,
                        completed_epochs=completed_epochs,
                        microbatches_consumed_total=microbatches_consumed_total,
                    )
                    return

        self._save_final_step_checkpoint_if_needed(
            step,
            tokens_seen=tokens_seen,
            completed_epochs=completed_epochs,
            microbatches_consumed_total=microbatches_consumed_total,
        )

    def _run_sanity_generation(self, step: int) -> None:
        """Greedy decode from a fixed prompt; write ``samples/step_XXXXXX.txt``."""
        config = self._config
        prompt = (config.sanity_generate_prompt or "").strip()
        if not prompt:
            return
        was_training = self._model.training
        self._model.eval()
        try:
            inputs = self._tokenizer(prompt, return_tensors="pt")
            inputs = {k: v.to(self._device) for k, v in inputs.items()}
            pad_id = getattr(self._tokenizer, "pad_token_id", None) or getattr(
                self._tokenizer, "eos_token_id", None
            )
            eos_id = getattr(self._tokenizer, "eos_token_id", None)
            gen_kw: dict[str, Any] = {
                "do_sample": False,
                "max_new_tokens": config.sanity_generate_max_new_tokens,
            }
            if pad_id is not None:
                gen_kw["pad_token_id"] = pad_id
            if eos_id is not None:
                gen_kw["eos_token_id"] = eos_id
            with torch.no_grad():
                out = self._model.generate(**inputs, **gen_kw)
            text = self._tokenizer.decode(out[0], skip_special_tokens=True)
            self._writer.write_sanity_generation(step, text)
        finally:
            self._model.train(was_training)

    def _log_and_checkpoint(
        self,
        step: int,
        tokens_seen: int,
        loss_raw: float,
        loss_ema: float,
        *,
        objective_total: float | None = None,
        extra_metrics: dict[str, Any] | None = None,
        completed_epochs: int = 0,
        microbatches_consumed_total: int = 0,
    ) -> None:
        """Append metrics and run checkpoint policies."""
        config = self._config
        current_lr = self._optimizer.param_groups[0]["lr"]
        metrics: dict[str, Any] = {
            "step": step,
            "tokens_seen": tokens_seen,
            "train_loss_raw": loss_raw,
            "train_loss_ema": loss_ema,
            "lr": current_lr,
        }
        if objective_total is not None:
            metrics["objective_total"] = objective_total
            # rank_penalty = objective_total - train_loss_raw (contribution from penalty)
            metrics["rank_penalty"] = objective_total - loss_raw
            metrics["rank_penalty_type"] = config.rank_penalty_type
            if config.rank_penalty_type != "none" and config.rank_penalty_weight > 0:
                used_step = max(0, step - 1)
                metrics["rank_penalty_weight_effective"] = (
                    effective_rank_penalty_weight(config, used_step)
                )
        rank_diag: dict[str, Any] = {}
        if config.adaptation_method == "lora":
            rank_diag = get_rank_metrics_for_logging(config, self._model, step)
        elif self._ff_rank_logger is not None and should_record_rank_metrics_this_step(
            config, step
        ):
            rank_diag = self._ff_rank_logger.compute_metrics()
        if rank_diag:
            metrics.update(rank_diag)
        if extra_metrics:
            metrics.update(extra_metrics)
        self._writer.append_metrics(metrics)
        if self._fixed_step_policy and self._fixed_step_policy.should_checkpoint(step):
            ckpt_dir = self._writer.save_checkpoint(
                step=step,
                model=self._model,
                tokenizer=self._tokenizer,
                kind="step",
                metadata={"step": step},
            )
            self._last_checkpointed_step = step
            self._last_checkpoint_dir = ckpt_dir
            self._save_restart_state_at_dir(
                ckpt_dir,
                step=step,
                tokens_seen=tokens_seen,
                completed_epochs=completed_epochs,
                microbatches_consumed_total=microbatches_consumed_total,
            )
            self._maybe_promote_resume_checkpoint(
                ckpt_dir, step=step, reason="periodic"
            )

    def _evaluate_loss(
        self,
        loader: DataLoader,
        max_batches: int,
        *,
        phase: str,
        step: int | None,
        category: str | None = None,
    ) -> tuple[float | None, int, str | None]:
        acc = TokenLossAccumulator()
        saw_targets = False
        self._model.eval()
        with torch.no_grad():
            for i, batch in enumerate(loader):
                if i >= max_batches:
                    break
                batch = {k: v.to(self._device) for k, v in batch.items()}
                outputs = self._model(**batch)
                n_tokens = _count_supervised_targets(batch["labels"])
                if n_tokens == 0:
                    continue
                saw_targets = True
                if outputs.loss is None:
                    continue
                if torch.isfinite(outputs.loss).item():
                    acc.update(outputs.loss.item() * n_tokens, n_tokens)
                else:
                    self._log_nonfinite_loss_skipped(
                        phase=phase,
                        supervised_tokens=n_tokens,
                        category=category,
                        step=step,
                    )
        self._model.train()
        if acc.total_tokens:
            return acc.mean_loss, acc.total_tokens, None
        return None, 0, "no_finite_loss" if saw_targets else "zero_coverage"

    def evaluate_validation_loss(self) -> tuple[float | None, int]:
        """Compute token-weighted validation loss and the number of measured targets."""
        loss, tokens, _status = self._validation_loss_measurement(step=None)
        return loss, tokens

    def _validation_loss_measurement(
        self, *, step: int | None
    ) -> tuple[float | None, int, str | None]:
        config = self._config
        max_batches = (
            config.max_validation_batches
            if config.max_validation_batches is not None
            else 50
        )
        val_dataset = create_block_dataset_for_run(
            config,
            self._tokenizer,
            split_name=config.dataset_split_name_validation,
            cache_dir=self._cache_dir,
        )
        val_loader = DataLoader(
            val_dataset,
            batch_size=config.micro_batch_size_sequences,
            collate_fn=_collate_fn_for_config(config, self._tokenizer),
        )
        return self._evaluate_loss(
            val_loader, max_batches, phase="validation", step=step
        )

    def evaluate_control_loss(self) -> tuple[float | None, int]:
        """Compute token-weighted control loss and the number of measured targets."""
        loss, tokens, _status = self._control_loss_measurement(step=None)
        return loss, tokens

    def _control_loss_measurement(
        self, *, step: int | None
    ) -> tuple[float | None, int, str | None]:
        config = self._config
        if config.control_dataset_id is None:
            raise RuntimeError(
                "evaluate_control_loss requires config.control_dataset_id to be set"
            )
        split = (
            config.control_split_name
            if config.control_split_name is not None
            else config.dataset_split_name_validation
        )
        max_batches = (
            config.control_max_batches
            if config.control_max_batches is not None
            else (
                config.max_validation_batches
                if config.max_validation_batches is not None
                else 50
            )
        )
        pad_to_context_length = config.batch_padding == "fixed"
        ctrl_dataset = create_block_dataset_for_dataset_id(
            dataset_id=config.control_dataset_id,
            split_name=split,
            context_length_tokens=config.context_length_tokens,
            pack_documents_into_blocks=config.pack_documents_into_blocks,
            tokenizer=self._tokenizer,
            cache_dir=self._cache_dir,
            pad_to_context_length=pad_to_context_length,
            supervision_mode=config.supervision_mode,
            dataset_revisions=config.dataset_revisions,
        )
        loader = DataLoader(
            ctrl_dataset,
            batch_size=config.micro_batch_size_sequences,
            collate_fn=_collate_fn_for_config(config, self._tokenizer),
        )
        return self._evaluate_loss(loader, max_batches, phase="control", step=step)

    def evaluate_ood_losses(self, *, step: int | None = None) -> dict[str, Any]:
        """Compute mean LM loss per OOD category (token-weighted), same recipe as control eval.

        Uses ``ood_eval_datasets`` (category -> dataset id, e.g. ``local_jsonl:path``),
        ``dataset_split_name_validation`` as split name (ignored for ``local_jsonl``),
        and ``ood_max_batches`` defaulting like ``control_max_batches``.

        Returns:
            Flat dict with ``ood_loss_<cat>``, ``ood_tokens_<cat>`` and ``ood_ppl_<cat>``.
            Unavailable loss or PPL is None with a reason in ``ood_status_<cat>``.

        Note:
            ``train()`` also logs these keys once at ``step=0`` when ``ood_eval_datasets``
            is set, so metrics sinks (e.g. W&B) show ``ood/*`` before the first periodic eval.
        """
        config = self._config
        if not config.ood_eval_datasets:
            return {}
        split = config.dataset_split_name_validation
        max_batches = (
            config.ood_max_batches
            if config.ood_max_batches is not None
            else (
                config.max_validation_batches
                if config.max_validation_batches is not None
                else 50
            )
        )
        pad_to_context_length = config.batch_padding == "fixed"
        out: dict[str, Any] = {}
        for category, dataset_id in config.ood_eval_datasets.items():
            ood_dataset = create_block_dataset_for_dataset_id(
                dataset_id=dataset_id,
                split_name=split,
                context_length_tokens=config.context_length_tokens,
                pack_documents_into_blocks=config.pack_documents_into_blocks,
                tokenizer=self._tokenizer,
                cache_dir=self._cache_dir,
                pad_to_context_length=pad_to_context_length,
                supervision_mode=config.supervision_mode,
                dataset_revisions=config.dataset_revisions,
            )
            loader = DataLoader(
                ood_dataset,
                batch_size=config.micro_batch_size_sequences,
                collate_fn=_collate_fn_for_config(config, self._tokenizer),
            )
            mean_loss, finite_tokens, status = self._evaluate_loss(
                loader, max_batches, phase="ood", category=category, step=step
            )
            out[f"ood_loss_{category}"] = mean_loss
            out[f"ood_tokens_{category}"] = finite_tokens
            out[f"ood_ppl_{category}"] = (
                math.exp(mean_loss) if mean_loss is not None else None
            )
            if status is not None:
                out[f"ood_status_{category}"] = status
        return out
