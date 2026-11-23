"""Shared pytest fixtures for DeepLOB-TTT tests."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
import shutil
import uuid

import pytest


@pytest.fixture
def workspace_tmp_path() -> Iterator[Path]:
    """Creates a writable temporary directory inside the repository."""
    root = Path.cwd() / "test_artifacts"
    root.mkdir(parents=True, exist_ok=True)
    path = root / uuid.uuid4().hex
    path.mkdir(parents=True, exist_ok=True)
    try:
        yield path
    finally:
        shutil.rmtree(path, ignore_errors=True)
