"""Pytest configuration for test discovery and imports."""

from __future__ import annotations

import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import pytest

# Add src directory to path for imports so src/ packages (data, model, training)
# are found before any test directory of the same name (e.g. tests/training/ shadowing src/training/).
PROJECT_ROOT = Path(__file__).parent.parent
SRC_DIR = PROJECT_ROOT / "src"
SRC_DIR_STR = str(SRC_DIR.resolve())
if SRC_DIR_STR not in sys.path:
    sys.path.insert(0, SRC_DIR_STR)


@pytest.fixture
def tiny_tokenizer_dir(tmp_path: Path) -> Path:
    """A real local tokenizer for pipeline checks that need no model weights."""
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import PreTrainedTokenizerFast

    word_level = Tokenizer(
        WordLevel({"<unk>": 0, "<pad>": 1, "<eos>": 2}, unk_token="<unk>")
    )
    word_level.pre_tokenizer = Whitespace()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=word_level,
        unk_token="<unk>",
        pad_token="<pad>",
        eos_token="<eos>",
    )
    path = tmp_path / "tokenizer"
    tokenizer.save_pretrained(path)
    return path


def pytest_configure(config: object) -> None:
    """Run at session start so src is first on sys.path before test collection."""
    if SRC_DIR_STR not in sys.path:
        sys.path.insert(0, SRC_DIR_STR)


def _utc_timestamp_from_date_cli() -> str:
    """Best-effort `date -u` so logs match shell habit; falls back to stdlib UTC."""
    try:
        completed = subprocess.run(
            ["date", "-u", "+%Y-%m-%dT%H:%M:%SZ"],
            check=True,
            capture_output=True,
            text=True,
            timeout=5,
        )
        return completed.stdout.strip()
    except (
        FileNotFoundError,
        OSError,
        subprocess.CalledProcessError,
        subprocess.TimeoutExpired,
    ):
        return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _git_session_metadata_lines() -> list[str]:
    """Short HEAD and whether the working tree is dirty (no porcelain dump)."""
    git_cmd = ["git", "--no-pager", "--no-optional-locks", "-C", str(PROJECT_ROOT)]
    try:
        head_proc = subprocess.run(
            [*git_cmd, "rev-parse", "--short", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
            timeout=10,
        )
        head = head_proc.stdout.strip()
        status_proc = subprocess.run(
            [*git_cmd, "status", "--porcelain"],
            check=True,
            capture_output=True,
            text=True,
            timeout=10,
        )
        dirty = bool(status_proc.stdout.strip())
        suffix = "dirty working tree" if dirty else "clean working tree"
        return [f"git HEAD: {head} ({suffix})"]
    except (
        FileNotFoundError,
        OSError,
        subprocess.CalledProcessError,
        subprocess.TimeoutExpired,
    ):
        return ["git: (unavailable; not a repo or git not on PATH)"]


def pytest_report_header(config: pytest.Config) -> list[str]:
    """Print once per session so logs and HTML reports show run time and tree identity."""
    return [
        f"pytest run UTC (date -u): {_utc_timestamp_from_date_cli()}",
        *_git_session_metadata_lines(),
    ]
