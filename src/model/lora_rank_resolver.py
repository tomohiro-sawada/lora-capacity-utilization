"""Resolve the single-run LoRA rank override against the selected layer policy."""

from __future__ import annotations

_MAX_RANK_TOKEN_ALIASES = frozenset({"max", "max_rank", "max_ranks"})


def resolve_single_lora_rank_cli_value(
    *,
    base_model_id: str,
    value: str,
    trainable_parameter_policy: str,
    local_files_only: bool = False,
    revision: str | None = None,
) -> int:
    """Resolve a positive integer or the maximum feasible rank of the target layers."""
    token = value.strip()
    if not token:
        raise ValueError("LoRA rank override value is empty.")
    if "," in token:
        raise ValueError("--lora-rank expects a single token (no commas).")

    from model.model_factory import (
        infer_max_feasible_lora_rank_for_trainable_parameter_policy,
    )

    max_rank = infer_max_feasible_lora_rank_for_trainable_parameter_policy(
        base_model_id=base_model_id,
        trainable_parameter_policy=trainable_parameter_policy,
        local_files_only=local_files_only,
        revision=revision,
    )
    if max_rank < 1:
        raise ValueError(f"max_feasible_rank must be >= 1, got {max_rank}")
    if token.lower() in _MAX_RANK_TOKEN_ALIASES:
        return max_rank

    try:
        rank = int(token, 10)
    except ValueError as exc:
        raise ValueError(
            f"Invalid LoRA rank token {token!r}: expected int or one of "
            f"{sorted(_MAX_RANK_TOKEN_ALIASES)}"
        ) from exc
    if rank < 1:
        raise ValueError(f"LoRA rank must be >= 1 after resolution, got {rank}")
    if rank > max_rank:
        raise ValueError(
            f"LoRA rank {rank} exceeds max feasible rank {max_rank} "
            "(smallest min(in_features, out_features) among LoRA target layers "
            "for this base model and trainable_parameter_policy)."
        )
    return rank
