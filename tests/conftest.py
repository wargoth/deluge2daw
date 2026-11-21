"""Pytest configuration for deluge2daw test suite."""

from __future__ import annotations

from pathlib import Path
import sys


def _ensure_venv_site_packages_on_sys_path() -> None:
    """Allow running pytest under system Python when dev dependencies are installed in `.venv`."""
    repo_root = Path(__file__).resolve().parents[1]
    for site_dir in sorted((repo_root / ".venv" / "lib").glob("python*/site-packages")):
        site_str = str(site_dir)
        if site_str not in sys.path:
            sys.path.insert(0, site_str)


_ensure_venv_site_packages_on_sys_path()
