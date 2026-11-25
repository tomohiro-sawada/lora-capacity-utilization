"""Dataset loading and iteration for training.

Provides create_block_dataset_for_run to build an iterable dataset of
fixed-length causal-LM blocks from RunConfig. Training consumes only
this interface; dataset field names stay in data/datasets and serialization.
"""

from __future__ import annotations

import zlib
from typing import TYPE_CHECKING

from data.causal_lm_block_dataset import CausalLmBlockDataset
from data.causal_lm_segment_block_dataset import CausalLmSegmentBlockDataset
from data.dataset_id_validation import validate_fine_tuning_dataset_id
from data.document_packing import DocumentBlockBuilder
from data.document_source import DatasetDocumentSource
from data.document_source_wrappers import (
    BufferShuffledDocumentSource,
    FractionalDocumentSource,
    InterleavingDocumentSource,
    TakeNDocumentsDocumentSource,
)
from data.datasets import (
    AyaLanguageDocumentSource,
    Gsm8kDocumentSource,
    LocalJsonlDocumentSource,
    LocalMessagesJsonlDocumentSource,
    Wmt19DocumentSource,
)
from data.local_dataset_id_paths import resolve_local_dataset_path_for_dataset_id
from data.segment_block_builder import SegmentBlockBuilder

if TYPE_CHECKING:
    from training.run_config import RunConfig
    from torch.utils.data import IterableDataset
    from transformers import PreTrainedTokenizerBase

_MIX_PREFIX = "mix:"


def is_infinite_epoch_budget_train_stream(config: RunConfig) -> bool:
    """True when iterating the train loader to count one epoch can run forever.

    Unbounded mixtures recycle exhausted child iterators and never terminate
    a dry epoch pass. Only ``max_train_documents`` bounds a mixture:
    ``train_dataset_fraction`` keeps every k-th document of the same endless
    stream.
    """
    ds = config.fine_tuning_dataset_id
    if ds.startswith(_MIX_PREFIX):
        return config.max_train_documents is None
    return False


def _child_shuffle_seed(interleave_seed: int, config_name: str) -> int:
    """Derive per-subset shuffle seed from the global interleave seed (decorrelate streams)."""
    h = zlib.crc32(config_name.encode("utf-8")) & 0xFFFFFFFF
    return (int(interleave_seed) ^ h) & 0x7FFFFFFF


def _parse_kv_tail(parts: list[str]) -> dict[str, str]:
    out: dict[str, str] = {}
    for raw in parts:
        seg = raw.strip()
        if not seg:
            continue
        if "=" not in seg:
            raise ValueError(
                f"Invalid optional segment in mix spec (expected key=value): {seg!r}"
            )
        k, v = seg.split("=", 1)
        out[k.strip()] = v.strip()
    return out


def _parse_shuffle_params(
    kv: dict[str, str],
    *,
    default_interleave_seed: int | None,
) -> tuple[int | None, int]:
    """Return (shuffle_buffer_size or None, interleave/shuffle base seed)."""
    if "shuffle_buffer" in kv:
        raw = kv["shuffle_buffer"].strip().lower()
        if raw in ("", "none", "0"):
            buf: int | None = None
        else:
            buf = int(raw)
            if buf < 1:
                raise ValueError("shuffle_buffer must be >= 1 when set")
    else:
        buf = 50_000

    if "seed" in kv and kv["seed"].strip() != "":
        seed = int(kv["seed"])
    elif default_interleave_seed is not None:
        seed = int(default_interleave_seed)
    else:
        seed = 0
    return buf, seed


def _parse_mix_weights(kv: dict[str, str], *, num_children: int) -> list[float] | None:
    """Parse optional ``weights=w1,w2,...`` for ``mix:`` (must match child count)."""
    if "weights" not in kv or not kv["weights"].strip():
        return None
    raw = kv["weights"].strip()
    parts = [p.strip() for p in raw.split(",") if p.strip()]
    if len(parts) != num_children:
        raise ValueError(
            f"mix: weights count must match number of child datasets "
            f"({len(parts)} != {num_children}): {raw!r}"
        )
    out: list[float] = []
    for p in parts:
        w = float(p)
        if w <= 0.0:
            raise ValueError(f"mix: weights must be positive, got {w!r} in {raw!r}")
        out.append(w)
    return out


def _parse_mix_spec(
    dataset_id: str,
    *,
    cache_dir: str | None,
    default_interleave_seed: int | None,
    dataset_revisions: dict[str, str] | None,
) -> DatasetDocumentSource:
    """Parse ``mix:<id1>|<id2>|...[::weights=w1,w2,...][::seed=N][::shuffle_buffer=...]``."""
    if not dataset_id.startswith(_MIX_PREFIX):
        raise ValueError("internal: expected mix: prefix")
    rest = dataset_id[len(_MIX_PREFIX) :].strip()
    if not rest:
        raise ValueError(f"mix: requires at least one child dataset id: {dataset_id!r}")
    parts = rest.split("::")
    children_csv = parts[0].strip()
    if not children_csv:
        raise ValueError(f"mix: child list must be non-empty: {dataset_id!r}")
    children = [c.strip() for c in children_csv.split("|") if c.strip()]
    if not children:
        raise ValueError(
            f"mix: must list at least one child dataset id: {dataset_id!r}"
        )
    kv = _parse_kv_tail(parts[1:]) if len(parts) > 1 else {}
    buf, interleave_seed = _parse_shuffle_params(
        kv, default_interleave_seed=default_interleave_seed
    )
    weights = _parse_mix_weights(kv, num_children=len(children))
    sources: list[DatasetDocumentSource] = []
    for child_id in children:
        inner = _document_source_for_dataset_id(
            child_id,
            cache_dir,
            default_mix_interleave_seed=default_interleave_seed,
            dataset_revisions=dataset_revisions,
        )
        if buf is not None:
            child_seed = _child_shuffle_seed(interleave_seed, child_id)
            inner = BufferShuffledDocumentSource(inner, buf, child_seed)
        sources.append(inner)
    versions = sorted({s.template_version for s in sources})
    return InterleavingDocumentSource(
        sources,
        seed=interleave_seed,
        weights=weights,
        recycle_exhausted=True,
        dataset_id_override=dataset_id,
        template_version_override="|".join(versions),
    )


def _document_source_for_dataset_id(
    dataset_id: str,
    cache_dir: str | None = None,
    *,
    default_mix_interleave_seed: int | None = None,
    dataset_revisions: dict[str, str] | None = None,
) -> DatasetDocumentSource:
    """Return the document source for the given dataset id."""
    dataset_id = dataset_id.strip()
    validate_fine_tuning_dataset_id(dataset_id)
    path = resolve_local_dataset_path_for_dataset_id(dataset_id)
    if path is not None:
        if dataset_id.startswith("local_messages_jsonl:"):
            return LocalMessagesJsonlDocumentSource(path)
        return LocalJsonlDocumentSource(path)
    repo_id, _, selector = dataset_id.partition(":")
    revision = (dataset_revisions or {}).get(repo_id)
    kwargs = {"cache_dir": cache_dir}
    if revision is not None:
        kwargs["revision"] = revision
    if repo_id == "openai/gsm8k":
        return Gsm8kDocumentSource(**kwargs)
    if repo_id == "wmt/wmt19":
        return Wmt19DocumentSource(subset=selector.strip(), **kwargs)
    if repo_id == "CohereLabs/aya_dataset":
        return AyaLanguageDocumentSource(language=selector.strip(), **kwargs)
    return _parse_mix_spec(
        dataset_id,
        cache_dir=cache_dir,
        default_interleave_seed=default_mix_interleave_seed,
        dataset_revisions=dataset_revisions,
    )


def create_document_source_for_dataset_id(
    dataset_id: str,
    *,
    cache_dir: str | None = None,
    default_mix_interleave_seed: int | None = None,
    dataset_revisions: dict[str, str] | None = None,
) -> DatasetDocumentSource:
    """Public helper to build a ``DatasetDocumentSource`` from a dataset id string."""
    return _document_source_for_dataset_id(
        dataset_id,
        cache_dir,
        default_mix_interleave_seed=default_mix_interleave_seed,
        dataset_revisions=dataset_revisions,
    )


def _iterable_block_dataset_for_source(
    source: DatasetDocumentSource,
    split_name: str,
    supervision_mode: str,
    context_length_tokens: int,
    pack_documents_into_blocks: bool,
    pad_to_context_length: bool,
    tokenizer: PreTrainedTokenizerBase,
    *,
    resume_skip_blocks: int = 0,
) -> IterableDataset:
    if supervision_mode == "full":
        builder = DocumentBlockBuilder(
            tokenizer=tokenizer,
            context_length_tokens=context_length_tokens,
            append_eos_to_each_document=True,
            pack_documents_into_blocks=pack_documents_into_blocks,
            pad_to_context_length=pad_to_context_length,
        )
        return CausalLmBlockDataset(
            document_source=source,
            block_builder=builder,
            split_name=split_name,
            resume_skip_blocks=resume_skip_blocks,
        )
    if supervision_mode == "assistant_only":
        builder = SegmentBlockBuilder(
            tokenizer=tokenizer,
            context_length_tokens=context_length_tokens,
            append_eos_to_each_document=True,
            pack_documents_into_blocks=pack_documents_into_blocks,
            pad_to_context_length=pad_to_context_length,
        )
        return CausalLmSegmentBlockDataset(
            document_source=source,
            block_builder=builder,
            split_name=split_name,
            resume_skip_blocks=resume_skip_blocks,
        )
    raise ValueError(f"Unknown supervision_mode: {supervision_mode!r}")


def create_block_dataset_for_dataset_id(
    dataset_id: str,
    split_name: str,
    context_length_tokens: int,
    pack_documents_into_blocks: bool,
    tokenizer: PreTrainedTokenizerBase,
    cache_dir: str | None = None,
    pad_to_context_length: bool = True,
    supervision_mode: str = "assistant_only",
    *,
    dataset_revisions: dict[str, str] | None = None,
) -> IterableDataset:
    """Build an iterable dataset for an explicit dataset id and split.

    Stage 6: Used for control-set evaluation (forgetting / perplexity drift)
    without mutating RunConfig. Same block construction as create_block_dataset_for_run.
    """
    source = _document_source_for_dataset_id(
        dataset_id,
        cache_dir,
        default_mix_interleave_seed=None,
        dataset_revisions=dataset_revisions,
    )
    return _iterable_block_dataset_for_source(
        source=source,
        split_name=split_name,
        supervision_mode=supervision_mode,
        context_length_tokens=context_length_tokens,
        pack_documents_into_blocks=pack_documents_into_blocks,
        pad_to_context_length=pad_to_context_length,
        tokenizer=tokenizer,
    )


def create_block_dataset_for_run(
    config: RunConfig,
    tokenizer: PreTrainedTokenizerBase,
    split_name: str | None = None,
    cache_dir: str | None = None,
    *,
    resume_skip_blocks: int = 0,
) -> IterableDataset:
    """Build an iterable dataset of fixed-length blocks for a training run.

    Selects the document source from config.fine_tuning_dataset_id, builds
    blocks with config's context length and packing toggle, and returns
    an iterable that yields dicts with input_ids, attention_mask, labels.

    Args:
        config: Validated run config (context_length_tokens, pack_documents,
            dataset splits, dataset id).
        tokenizer: Tokenizer for encoding and EOS/pad ids.
        split_name: Dataset split to stream (default: config.dataset_split_name_train).
        cache_dir: Optional HF dataset cache directory.

    Returns:
        IterableDataset yielding block dicts for the requested split.
    """
    config.validate()
    split = split_name if split_name is not None else config.dataset_split_name_train
    source = _document_source_for_dataset_id(
        config.fine_tuning_dataset_id,
        cache_dir,
        default_mix_interleave_seed=config.random_seed,
        dataset_revisions=config.dataset_revisions,
    )
    if split == config.dataset_split_name_train:
        if config.max_train_documents is not None:
            source = TakeNDocumentsDocumentSource(source, config.max_train_documents)
        elif config.train_dataset_fraction is not None:
            source = FractionalDocumentSource(source, config.train_dataset_fraction)
    pad_to_context_length = config.batch_padding == "fixed"
    return _iterable_block_dataset_for_source(
        source=source,
        split_name=split,
        supervision_mode=config.supervision_mode,
        context_length_tokens=config.context_length_tokens,
        pack_documents_into_blocks=config.pack_documents_into_blocks,
        pad_to_context_length=pad_to_context_length,
        tokenizer=tokenizer,
        resume_skip_blocks=resume_skip_blocks,
    )
