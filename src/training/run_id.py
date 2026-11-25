"""Run ID derivation for artifact directory naming.

Used by run_train.py so the run-id scheme stays consistent across runs.
Stage 6: policy slug and LoRA alpha included to prevent collisions across policies/alpha.
"""

from __future__ import annotations

from training.run_config import RunConfig

# Short slugs for run_id (no underscores in slug to keep IDs readable).
_POLICY_SLUGS = {
    "mlp_w_down_only_frozen_norms_frozen_biases": "mlp-wdown",
    "mlp_w_up_and_w_down_frozen_norms_frozen_biases": "mlp-wup-wdown",
    "mlp_w_down_and_norms_frozen_biases": "mlp-wdown-norms",
}
_POLICY_ALIASES = {
    "mlp_w_down_only": "mlp_w_down_only_frozen_norms_frozen_biases",
    "mlp_w_up_and_w_down": "mlp_w_up_and_w_down_frozen_norms_frozen_biases",
    "mlp_w_down_and_norms": "mlp_w_down_and_norms_frozen_biases",
}


def policy_slug_from_policy_id(policy_id: str) -> str:
    """Return a short slug for the policy for use in run_id."""
    canonical = _POLICY_ALIASES.get(policy_id, policy_id)
    slug = _POLICY_SLUGS.get(canonical)
    if slug is None:
        raise ValueError(
            f"Unknown trainable_parameter_policy for run_id slug: {policy_id!r}. "
            f"Supported: mlp_w_down_only, mlp_w_up_and_w_down, mlp_w_down_and_norms "
            "(and their _frozen_norms_frozen_biases variants)"
        )
    return slug


def _lr_ws_suffix(config: RunConfig) -> str:
    """Return run_id suffix for learning rate and warmup (e.g. __lr0p0001__ws100)."""
    lr = config.learning_rate
    ws = config.warmup_steps
    # Format float as decimal, e.g. 0.0001 -> 0p0001 (avoid scientific notation)
    formatted = f"{lr:.12f}".rstrip("0").rstrip(".")
    lr_str = formatted.replace(".", "p")
    return f"__lr{lr_str}__ws{ws}"


def _schedule_suffix(config: RunConfig) -> str:
    """Optional suffix for warmup+cosine schedules (e.g. __schedcosT100m0p1)."""
    if config.lr_schedule_type != "warmup_cosine":
        return ""
    t = config.lr_schedule_total_optimizer_steps
    if t is None:
        return ""
    m = config.lr_min_ratio
    m_str = f"{m:.12f}".rstrip("0").rstrip(".").replace(".", "p")
    return f"__schedcosT{t}m{m_str}"


def rank_penalty_ramp_suffix(config: RunConfig) -> str:
    """When rank penalty warmup is enabled, disambiguate ramp shape in run_id / W&B group.

    Returns e.g. ``__ramplinW50`` (classic warmup), ``__ramplinS200W50`` (late-start),
    or ``__rampcosS200W50w00p001`` (endgame boost with initial weight w0=0.001).
    Empty when rank penalty is inactive or ``rank_penalty_warmup_steps`` is 0.
    """
    if config.rank_penalty_type == "none" or config.rank_penalty_weight <= 0:
        return ""
    if config.rank_penalty_warmup_steps <= 0:
        return ""
    slug = "cos" if config.rank_penalty_schedule_type == "cosine" else "lin"
    w = config.rank_penalty_warmup_steps
    start = int(getattr(config, "rank_penalty_start_step", 0) or 0)
    w0 = getattr(config, "rank_penalty_initial_weight", None)

    def _float_slug(val: float) -> str:
        formatted = f"{float(val):.12f}".rstrip("0").rstrip(".")
        return formatted.replace(".", "p")

    s_part = f"S{start}" if start > 0 else ""
    w0_part = f"w0{_float_slug(w0)}" if w0 is not None else ""
    return f"__ramp{slug}{s_part}W{w}{w0_part}"


def _penalty_suffix(config: RunConfig) -> str:
    """Return run_id suffix for rank penalty when active (e.g. __pen-ent_w0p1)."""
    if config.rank_penalty_type == "none":
        return ""
    type_slug = (
        "ent" if config.rank_penalty_type == "entropy" else config.rank_penalty_type
    )
    w = config.rank_penalty_weight
    weight_str = f"{w:.4g}".replace(".", "p")
    return f"__pen-{type_slug}_w{weight_str}"


def run_id_from_config(config: RunConfig) -> str:
    """Derive a short run ID from config for artifact directory naming.

    Format: <base>__<dataset>__ctx<ctx>__<policy_slug>__<method>__seed<seed>[__pen-<type>_w<weight>]
    - base: last path component of base_model_id (e.g. pythia-70m)
    - dataset: last component of fine_tuning_dataset_id, hyphens→underscores, truncated to 20
    - policy_slug: short policy id (mlp-wdown, mlp-wup-wdown, mlp-wdown-norms)
    - method: ff or lora_r{rank}_a{alpha_int} (alpha included to avoid collisions)
    - optional __ramp... suffix when rank penalty is active and rank_penalty_warmup_steps > 0
    - optional __pen-<type>_w<weight> when rank_penalty_type is not "none"
    """
    base = (
        config.base_model_id.split("/")[-1]
        if "/" in config.base_model_id
        else config.base_model_id
    )
    dataset = config.fine_tuning_dataset_id.split("/")[-1].replace("-", "_")[:20]
    ctx = config.context_length_tokens
    policy_slug = policy_slug_from_policy_id(config.trainable_parameter_policy)
    method = config.adaptation_method
    if (
        method == "lora"
        and config.lora_rank is not None
        and config.lora_alpha is not None
    ):
        alpha_int = int(round(config.lora_alpha))
        method = f"lora_r{config.lora_rank}_a{alpha_int}"
    core = f"{base}__{dataset}__ctx{ctx}__{policy_slug}__{method}__seed{config.random_seed}"
    return (
        core
        + _lr_ws_suffix(config)
        + _schedule_suffix(config)
        + rank_penalty_ramp_suffix(config)
        + _penalty_suffix(config)
    )
