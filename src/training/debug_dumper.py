"""Helpers for writing structured training-sample debug dumps."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch


@dataclass(frozen=True)
class DebugDumpEvent:
    """All information needed to materialize a debug dump."""

    kind: str
    step: int
    epoch: int
    tokens_seen: int
    batch: dict[str, torch.Tensor]
    diagnostics: dict[str, Any]


class DebugDumper:
    """Rate-limited policy for pilot and instability-triggered sample dumps."""

    def __init__(self, *, max_events: int, cooldown_optimizer_steps: int) -> None:
        self._max_events = int(max_events)
        self._cooldown_optimizer_steps = int(cooldown_optimizer_steps)
        self._events_written = 0
        self._last_dump_step: int | None = None

    @property
    def events_written(self) -> int:
        return self._events_written

    def should_dump(self, *, step: int, ignore_cooldown: bool = False) -> bool:
        if self._events_written >= self._max_events:
            return False
        if ignore_cooldown:
            return True
        if self._last_dump_step is None:
            return True
        return (step - self._last_dump_step) >= self._cooldown_optimizer_steps

    def record_dump_written(self, *, step: int) -> None:
        self._last_dump_step = step
        self._events_written += 1


def build_debug_dump_payload(
    *,
    event: DebugDumpEvent,
    tokenizer: Any,
    decode_tokens: bool,
    text_max_chars: int,
) -> dict[str, Any]:
    """Build a JSON-serializable payload for a debug dump."""
    batch_cpu = {key: value.detach().cpu() for key, value in event.batch.items()}
    labels = batch_cpu["labels"]
    attention_mask = batch_cpu["attention_mask"]
    input_ids = batch_cpu["input_ids"]
    decoded_sequences: list[str] = []
    if decode_tokens:
        for seq, mask in zip(input_ids, attention_mask, strict=False):
            active_ids = seq[mask.bool()].tolist()
            decoded = tokenizer.decode(active_ids, skip_special_tokens=False)
            decoded_sequences.append(decoded[:text_max_chars])
    label_ignore_count = int((labels == -100).sum().item())
    payload = {
        "kind": event.kind,
        "step": event.step,
        "epoch": event.epoch,
        "tokens_seen": event.tokens_seen,
        "diagnostics": event.diagnostics,
        "batch_summary": {
            "batch_size": int(input_ids.shape[0]),
            "sequence_length": int(input_ids.shape[1]),
            "input_ids_shape": list(input_ids.shape),
            "attention_mask_shape": list(attention_mask.shape),
            "labels_shape": list(labels.shape),
            "tokens_nonpad": int(attention_mask.sum().item()),
            "tokens_total": int(attention_mask.numel()),
            "label_ignore_count": label_ignore_count,
        },
        "decoded_sequences": decoded_sequences,
        "input_ids": input_ids.tolist(),
        "attention_mask": attention_mask.tolist(),
        "labels": labels.tolist(),
    }
    return payload
