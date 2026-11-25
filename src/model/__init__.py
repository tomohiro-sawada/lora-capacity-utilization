"""Model construction, trainable-parameter policies, and LoRA application.

This package provides model loading, parameter freezing (trainable policy),
and LoRA adapter application so that training can build FF or LoRA models
without duplicating freezing logic.
"""

from model.lora_factory import apply_lora_to_w_down
from model.model_factory import (
    build_model_for_run,
    create_causal_lm,
    create_tokenizer,
)
from model.trainable_parameter_policy import (
    FrozenModelSummary,
    MlpWDownOnlyFrozenNormsFrozenBiasesPolicy,
    TrainableParameterPolicy,
    collect_trainable_parameter_names,
    get_trainable_parameter_policy,
)

__all__ = [
    "apply_lora_to_w_down",
    "build_model_for_run",
    "create_causal_lm",
    "create_tokenizer",
    "FrozenModelSummary",
    "MlpWDownOnlyFrozenNormsFrozenBiasesPolicy",
    "TrainableParameterPolicy",
    "collect_trainable_parameter_names",
    "get_trainable_parameter_policy",
]
