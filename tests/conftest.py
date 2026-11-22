from __future__ import annotations

import os
import shutil
import tempfile
from pathlib import Path
from typing import Generator

# Enable x64 globally before any other JAX calls
import jax
jax.config.update("jax_enable_x64", True)

import pytest
from jaxtyping import PRNGKeyArray


@pytest.fixture
def prng_key() -> PRNGKeyArray:
    """Deterministic PRNGKey fixture for reproducibility."""
    return jax.random.PRNGKey(42)


@pytest.fixture
def temp_run_dir() -> Generator[Path, None, None]:
    """Temporary directory for run artifacts."""
    d = tempfile.mkdtemp(prefix="uwm_test_run_")
    path = Path(d)
    try:
        yield path
    finally:
        shutil.rmtree(path, ignore_errors=True)
