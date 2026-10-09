"""Fixtures for the ``integration`` suite (real datasets / weights).

Run with:  pytest -m integration

A missing dataset is a FAILURE here, never a skip: if you selected the
integration suite and the data is not there, the run must not look green.
Point each fixture at a local copy with its environment variable.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

# env var -> default location on the Surrey research cluster
_DATASETS = {
    "bslcp": ("SLTK_TEST_BSLCP_ROOT", "/vol/research/datasets/multiview/BSLCP"),
    "bobsl": (
        "SLTK_TEST_BOBSL_ROOT",
        "/vol/research/datasets/mixedmode/BOBSL/bobsl-v1-release",
    ),
    "asldict": ("SLTK_TEST_ASLDICT_ROOT", "/vol/research/datasets/singlevideo/asldict"),
    "bslcp_features": (
        "SLTK_TEST_BSLCP_FEATURES",
        "/vol/research/SignFeaturePool/features2/BSLCP2",
    ),
}


def require_dataset(name: str) -> Path:
    env, default = _DATASETS[name]
    path = Path(os.environ.get(env) or default)
    if not path.exists():
        pytest.fail(
            f"Integration dataset '{name}' not found at {path}. "
            f"Set {env} to a local copy; a plain `pytest` does not run this tier.",
            pytrace=False,
        )
    return path


@pytest.fixture(scope="session")
def bslcp_root() -> Path:
    return require_dataset("bslcp")


@pytest.fixture(scope="session")
def bobsl_root() -> Path:
    return require_dataset("bobsl")


@pytest.fixture(scope="session")
def asldict_root() -> Path:
    return require_dataset("asldict")


@pytest.fixture(scope="session")
def bslcp_features() -> Path:
    return require_dataset("bslcp_features")
