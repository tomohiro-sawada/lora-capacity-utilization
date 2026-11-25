"""Pure serialization functions for training datasets.

Each function converts a dataset example dict into a single document string
or into supervised/unsupervised text segments. No HuggingFace imports.
"""

from __future__ import annotations

from data.text_segments import SegmentedDocument, TextSegment


def serialize_wikitext_example(example: dict) -> str:
    """Serialize a plain-text row to a document string.

    Uses the `text` field as-is, with no added headers.

    Args:
        example: Dataset row with a `text` field.

    Returns:
        The document string.

    Raises:
        KeyError: If `text` is missing.
    """
    return str(example["text"])


def _section_header_for_openai_role(role: str) -> str:
    """Map OpenAI-style message roles to stable section headers."""
    r = str(role).strip().lower()
    if r == "user":
        return "### User:"
    if r in ("assistant", "gpt"):
        return "### Assistant:"
    if r == "system":
        return "### System:"
    return f"### {role}:"


def serialize_tulu_v2_example(example: dict) -> str:
    """Serialize a Tulu-v2 SFT row (``messages``: role/content) to one document.

    Loss is applied to the full serialized string by the causal-LM pipeline.

    Args:
        example: Row with ``messages`` list of dicts with ``role`` and ``content``.

    Returns:
        One document string with ``### User:`` / ``### Assistant:`` / ``### System:`` sections.

    Raises:
        KeyError: If ``messages`` is missing or a message lacks required keys.
        TypeError: If ``messages`` is not iterable.
    """
    messages = example["messages"]
    parts: list[str] = []
    for msg in messages:
        m = dict(msg)
        header = _section_header_for_openai_role(str(m["role"]))
        content = str(m["content"])
        parts.append(f"{header}\n{content}")
    return "\n\n".join(parts) + "\n"


def segment_tulu_v2_example(example: dict) -> SegmentedDocument:
    """Same flat string as ``serialize_tulu_v2_example``; mask headers / separators.

    Assistant **content** is supervised; section headers and turn separators are not.
    Final EOS is supervised iff the last message role is assistant (or ``gpt``).
    """
    msgs = list(example["messages"])
    segments: list[TextSegment] = []
    last_idx = len(msgs) - 1
    last_role_assistant = False
    for i, msg in enumerate(msgs):
        m = dict(msg)
        role = str(m["role"]).strip().lower()
        if i == last_idx:
            last_role_assistant = role in ("assistant", "gpt")
        header = _section_header_for_openai_role(str(m["role"]))
        content = str(m["content"])
        segments.append(TextSegment(f"{header}\n", supervised=False))
        segments.append(TextSegment(content, supervised=role in ("assistant", "gpt")))
        if i < last_idx:
            segments.append(TextSegment("\n\n", supervised=False))
    segments.append(TextSegment("\n", supervised=False))
    return SegmentedDocument(
        segments=segments,
        supervise_final_eos=last_role_assistant,
    )


def segment_query_response(query: str, response: str) -> SegmentedDocument:
    """Query/Response template; supervise response body and trailing newline only."""
    q = str(query)
    r = str(response)
    return SegmentedDocument(
        segments=[
            TextSegment(f"### Query:\n{q}\n\n### Response:\n", supervised=False),
            TextSegment(f"{r}\n", supervised=True),
        ],
        supervise_final_eos=True,
    )


def serialize_query_response(query: str, response: str) -> str:
    """Flat string matching ``segment_query_response`` (instruction SFT boundary).

    Use for document streams that are not chat ``messages`` (e.g. Aya ``inputs`` /
    ``targets``). Must stay byte-for-byte aligned with ``segment_query_response``
    concatenation so tokenization and assistant-only masks match ``full`` loss
    on the same flat text.
    """
    return segment_query_response(query, response).flat_text()


def segment_parallel_src_tgt(src: str, tgt: str) -> SegmentedDocument:
    """WMT-style ``src`` then ``\\n\\n`` then ``tgt`` (matches current WMT19 source)."""
    s = str(src)
    t = str(tgt)
    return SegmentedDocument(
        segments=[
            TextSegment(f"{s}\n\n", supervised=False),
            TextSegment(t, supervised=True),
        ],
        supervise_final_eos=True,
    )


def serialize_gsm8k_example(example: dict) -> str:
    """Serialize a GSM8K row (``question``, ``answer``) with the Query/Response template.

    Args:
        example: Row with ``question`` and ``answer`` strings.

    Returns:
        Query/Response formatted document.
    """
    question = example["question"]
    answer = example["answer"]
    return f"### Query:\n{question}\n\n### Response:\n{answer}\n"


def segment_gsm8k_example(example: dict) -> SegmentedDocument:
    """Same string as ``serialize_gsm8k_example``."""
    return segment_query_response(example["question"], example["answer"])
