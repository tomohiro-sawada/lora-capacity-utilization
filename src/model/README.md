# Model construction

[`build_model_for_run`](model_factory.py) loads the causal LM and applies the
configured trainable-parameter policy. The public recipes use standard PEFT
LoRA, with only adapter factors trainable. The dense `ff` compatibility path
returns the base model with the selected dense parameters trainable.

- [Model factory](model_factory.py) owns model and tokenizer loading. The
  model and tokenizer use the configured Hub revision. A missing tokenizer
  pad token falls back to EOS.
- [Architecture mappings](architecture_spec.py) resolve policy targets to
  architecture-specific module names. The paper's `mlp_w_down_only` policy
  selects Qwen2 MLP `down_proj` modules.
- [Trainable policies](trainable_parameter_policy.py) select the permitted
  parameters and [LoRA construction](lora_factory.py) wraps the selected
  targets.
- [Rank resolution](lora_rank_resolver.py) handles numeric or symbolic rank
  settings. [Factor views](lora_factor_views.py) expose each module's factors
  and scaling to the penalty and diagnostic code.

See the [paper recipes](../../config/training/paper/README.md) for the
release input pins and rank/alpha settings.
