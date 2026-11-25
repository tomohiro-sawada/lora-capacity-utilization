"""Guard test: no __init__.py in test dirs that mirror src/ package names.

When tests/data/, tests/model/, tests/training/, etc. contain __init__.py,
pytest treats them as packages and they can shadow src/data, src/model, etc.
Shadowing can cause ModuleNotFoundError during test collection.
"""

from __future__ import annotations

from pathlib import Path

import pytest

# Test dirs that mirror src/ package names. If any have __init__.py, shadowing occurs.
_FORBIDDEN_INIT_PATHS = [
    "tests/data/__init__.py",
    "tests/model/__init__.py",
    "tests/training/__init__.py",
]


@pytest.mark.parametrize("init_path_str", _FORBIDDEN_INIT_PATHS)
def test_no_init_in_test_dirs_mirroring_src(init_path_str: str) -> None:
    """Assert __init__.py does not exist in test dirs that mirror src packages.

    Regression: Adding __init__.py to tests/data, tests/model, etc. caused
    ModuleNotFoundError (shadowing). Remove __init__.py from these dirs.
    """
    project_root = Path(__file__).resolve().parent.parent
    init_path = project_root / init_path_str
    assert not init_path.exists(), (
        f"{init_path_str} must not exist. "
        "Test dirs mirroring src/ package names (data, model, training, etc.) "
        "should not be packages; __init__.py causes import shadowing."
    )
