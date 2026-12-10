"""Resolve bundled workload asset paths for editable installs and wheel installs."""

from __future__ import annotations

import sys
from functools import lru_cache
from pathlib import Path

_WHEEL_DATA_DIRNAME = "polydyno"
_WHEEL_DATA_FILES = (
    "schema.sql",
    "invariants.yaml",
    "mcp_manifest.json",
    "mcp_invariants.yaml",
    "mcp_schema_churn.yaml",
)


@lru_cache(maxsize=1)
def wheel_data_root() -> Path | None:
    """Directory where setuptools ``data-files`` installs canonical workload assets."""
    bases = {Path(sys.prefix), Path(sys.base_prefix)}
    if hasattr(sys, "real_prefix"):  # pragma: no cover — legacy virtualenv
        bases.add(Path(sys.real_prefix))
    for base in bases:
        candidate = base / _WHEEL_DATA_DIRNAME
        if all((candidate / name).is_file() for name in _WHEEL_DATA_FILES):
            return candidate
    return None


def bundle_data_root(module_file: str | Path) -> Path:
    """Return directory containing bundled SQL/MCP assets (source tree or wheel data-files)."""
    local = Path(module_file).resolve().parent
    if (local / "schema.sql").is_file() and (local / "invariants.yaml").is_file():
        return local
    wheel_root = wheel_data_root()
    if wheel_root is not None:
        return wheel_root
    return local