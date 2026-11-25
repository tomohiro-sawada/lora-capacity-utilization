"""Cache for 1-epoch token budget under cache/training/epoch_token_budget/.

One JSON file per key (SHA256 of config + tokenizer + template version, plus the
content of local training files). Each writer uses its own temporary file and an
atomic replace, so concurrent jobs computing the same key do not interfere.
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING, Any

from data.dataset_id_validation import iter_dataset_ids
from data.dataset_loader import (
    _document_source_for_dataset_id,
    is_infinite_epoch_budget_train_stream,
)
from data.local_dataset_id_paths import resolve_local_dataset_path_for_dataset_id
from data.text_segments import ASSISTANT_MASK_POLICY_VERSION
from training.epoch_token_budget import compute_epoch_token_budget_from_dataloader
from training.run_config import RunConfig

if TYPE_CHECKING:
    from torch.utils.data import DataLoader

    from transformers import PreTrainedTokenizerBase

_CACHE_SUBDIR = "cache/training/epoch_token_budget"
_KEY_PREFIX_LEN = 16


def _local_train_file_hashes(dataset_id: str) -> list[str | None]:
    """SHA-256 of each local training file named by the id, in leaf order.

    The id names a path, not its bytes; a regenerated file must miss the cache.
    """
    hashes: list[str | None] = []
    for leaf in iter_dataset_ids(dataset_id):
        path = resolve_local_dataset_path_for_dataset_id(leaf)
        if path is None:
            continue
        if not path.is_file():
            hashes.append(None)
            continue
        digest = hashlib.sha256()
        with path.open("rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                digest.update(chunk)
        hashes.append(digest.hexdigest())
    return hashes


def _build_cache_key_dict(
    config: RunConfig,
    tokenizer: PreTrainedTokenizerBase,
    cache_dir: str | None,
) -> dict[str, Any]:
    """Build a canonical dict that uniquely identifies the train data + tokenizer setup."""
    source = _document_source_for_dataset_id(
        config.fine_tuning_dataset_id,
        cache_dir,
        default_mix_interleave_seed=config.random_seed,
    )
    tokenizer_name = getattr(tokenizer, "name_or_path", None) or config.base_model_id
    local_hashes = _local_train_file_hashes(config.fine_tuning_dataset_id)
    return {
        # Present only for local files, so keys of Hub-only streams are unchanged.
        **({"local_train_file_sha256": local_hashes} if local_hashes else {}),
        "fine_tuning_dataset_id": config.fine_tuning_dataset_id,
        "dataset_split_name_train": config.dataset_split_name_train,
        "context_length_tokens": config.context_length_tokens,
        "pack_documents_into_blocks": config.pack_documents_into_blocks,
        "append_eos_to_each_document": True,
        "batch_padding": config.batch_padding,
        "supervision_mode": config.supervision_mode,
        "assistant_mask_policy_version": ASSISTANT_MASK_POLICY_VERSION,
        "tokenizer_name_or_path": tokenizer_name,
        "tokenizer_vocab_size": len(tokenizer),
        "template_version": source.template_version,
        # What bounds or orders the stream: a document cap, a thinning fraction,
        # and the seed that mixtures use by default to interleave their sources.
        "max_train_documents": config.max_train_documents,
        "train_dataset_fraction": config.train_dataset_fraction,
        "random_seed": config.random_seed,
        **RunConfig.input_revision_identity(config.to_dict()),
    }


def build_cache_key(
    config: RunConfig,
    tokenizer: PreTrainedTokenizerBase,
    cache_dir: str | None = None,
) -> str:
    """Return a short stable key for the cache file (SHA256 prefix)."""
    key_dict = _build_cache_key_dict(config, tokenizer, cache_dir)
    canonical = json.dumps(key_dict, sort_keys=True)
    return hashlib.sha256(canonical.encode()).hexdigest()[:_KEY_PREFIX_LEN]


def _cache_dir_path(project_root: Path) -> Path:
    """Path to the epoch token budget cache directory."""
    return project_root / _CACHE_SUBDIR


def _cache_file_path(project_root: Path, key: str) -> Path:
    """Path to the JSON cache file for the given key."""
    return _cache_dir_path(project_root) / f"{key}.json"


def load_cached_budget(project_root: Path, key: str) -> int | None:
    """Load cached epoch token budget if present. Returns None on miss or invalid file."""
    path = _cache_file_path(project_root, key)
    if not path.exists():
        return None
    try:
        with path.open() as f:
            data = json.load(f)
        budget = data.get("epoch_tokens_budget")
        if isinstance(budget, int) and budget >= 0:
            return budget
    except (json.JSONDecodeError, OSError):
        pass
    return None


def save_cached_budget(project_root: Path, key: str, budget: int) -> None:
    """Write budget to cache with atomic replace."""
    dir_path = _cache_dir_path(project_root)
    dir_path.mkdir(parents=True, exist_ok=True)
    path = _cache_file_path(project_root, key)
    data = {"epoch_tokens_budget": budget, "key": key}
    # A temporary name of its own: two jobs that finish the same scan together
    # must not write, or replace away, each other's file.
    fd, tmp_name = tempfile.mkstemp(dir=dir_path, prefix=f"{key}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w") as f:
            json.dump(data, f, indent=2)
        os.replace(tmp_name, path)
    except BaseException:
        Path(tmp_name).unlink(missing_ok=True)
        raise


def get_or_compute_epoch_token_budget(
    project_root: Path,
    config: RunConfig,
    tokenizer: PreTrainedTokenizerBase,
    train_loader: DataLoader,
    cache_dir: str | None = None,
) -> tuple[int | None, bool, str]:
    """Return (epoch_tokens_budget, cache_hit, cache_key).

    If a valid cache entry exists for the config+tokenizer, returns it and
    cache_hit=True. Otherwise runs a dry pass over train_loader, saves to
    cache, and returns cache_hit=False.

    When ``fine_tuning_dataset_id`` is an unbounded interleaved train stream
    (``mix:`` without ``max_train_documents``), returns ``(None, False,
    "infinite_interleaved_train_stream")`` without iterating the loader.
    """
    key = build_cache_key(config, tokenizer, cache_dir)
    cached = load_cached_budget(project_root, key)
    if cached is not None:
        return cached, True, key
    if is_infinite_epoch_budget_train_stream(config):
        return None, False, "infinite_interleaved_train_stream"
    budget = compute_epoch_token_budget_from_dataloader(train_loader)
    save_cached_budget(project_root, key, budget)
    return budget, False, key
