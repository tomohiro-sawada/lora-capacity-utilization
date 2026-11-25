"""1-epoch token budget: sum of supervised targets over one full train dataloader pass.

Matches the trainer's tokens_seen definition (labels[:, 1:] != -100). Used for
epoch-based stopping and logging; computation is a cheap CPU-only dry pass.
"""

from __future__ import annotations

from torch.utils.data import DataLoader

from training.trainer import _count_supervised_targets


def compute_epoch_token_budget_from_dataloader(train_loader: DataLoader) -> int:
    """Compute total supervised target count for one full pass over the train dataloader.

    Iterates over all batches (CPU tensors from collate_fn), summing the same
    count the trainer uses: positions that contribute to loss after causal shift
    (labels[..., 1:] != -100). No model forward; safe to call before training.
    The training loop will create a fresh iterator when it runs, so this does
    not consume the dataset permanently.

    Args:
        train_loader: DataLoader yielding batch dicts with "labels" (long tensor).

    Returns:
        Total number of supervised targets in one epoch.
    """
    total = 0
    for batch in train_loader:
        total += _count_supervised_targets(batch["labels"])
    return total
