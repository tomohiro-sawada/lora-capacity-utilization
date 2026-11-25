"""Project-root pytest config: add src to path before any test collection.

This ensures src/ packages (data, model, training) are importable
and not shadowed by tests/data, tests/model, etc.
"""

from __future__ import annotations

import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent
_SRC = str(_PROJECT_ROOT / "src")

# Insert immediately when conftest is loaded (before any test imports)
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)


def pytest_configure(config: object) -> None:
    """Insert src at front of sys.path before collection."""
    if _SRC not in sys.path:
        sys.path.insert(0, _SRC)
