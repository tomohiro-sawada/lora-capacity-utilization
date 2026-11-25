"""Training orchestration: config, trainer, checkpoint policy, artifact writer.

This package provides the single source-of-truth RunConfig, the training loop,
loss/EMA tracking, checkpoint and early-stopping policies, and run artifact
writing. Analysis reads from artifacts/training/<run_id>/; it does not live here.
"""
