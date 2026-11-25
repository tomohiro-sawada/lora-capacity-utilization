"""Structured text segments for assistant-only (masked) SFT.

``TextSegment`` splits a training document into spans with a supervision flag.
Concatenating segment texts must reproduce the flat string from the matching
``serialize_*`` function so tokenization stays aligned with full-loss training.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class TextSegment:
    """A UTF-8 text span and whether its tokens contribute to the LM loss."""

    text: str
    supervised: bool


@dataclass(frozen=True)
class SegmentedDocument:
    """One training example as segments plus EOS supervision policy."""

    segments: list[TextSegment]
    supervise_final_eos: bool

    def flat_text(self) -> str:
        """Concatenate segments; must match the corresponding ``serialize_*`` output."""
        return "".join(seg.text for seg in self.segments)


# Bump when assistant/header boundary rules change (epoch cache / provenance).
ASSISTANT_MASK_POLICY_VERSION = "v1"
