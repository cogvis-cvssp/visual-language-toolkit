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

# env var -> example default location (set the env var to your own copy)
_DATASETS = {
    "bslcp": ("VLT_TEST_BSLCP_ROOT", "/data/datasets/multiview/BSLCP"),
    "bobsl": (
        "VLT_TEST_BOBSL_ROOT",
        "/data/datasets/mixedmode/BOBSL/bobsl-v1-release",
    ),
    "asldict": ("VLT_TEST_ASLDICT_ROOT", "/data/datasets/singlevideo/asldict"),
    "bslcp_features": (
        "VLT_TEST_BSLCP_FEATURES",
        "/data/SignFeaturePool/features2/BSLCP2",
    ),
    # Real-clip parity references of the sign production metrics (vlt_refs/, not distributed)
    "eval_bt": ("VLT_TEST_EVAL_BT_ROOT", "/data/eval_bt"),
    # Hugging Face LionelLow/SignSparK_BT
    "slt_bt_models": ("VLT_TEST_SLT_BT_MODELS", "/data/signspark_bt_models"),
    # SiCLIP: the public weights folder, and ground-truth clips (not distributed)
    "siclip": ("VLT_SICLIP_ROOT", "/data/siclip"),
    "siclip_gt": ("VLT_TEST_SICLIP_GT", "/data/siclip_gt"),
    # Clone of github.com/ZechengLi19/Uni-Sign @ eed438b with pretrained_weight/mt5-base
    "unisign": ("VLT_UNISIGN_ROOT", "/data/Uni-Sign"),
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


@pytest.fixture(scope="session")
def eval_bt_root() -> Path:
    return require_dataset("eval_bt")


@pytest.fixture(scope="session")
def slt_bt_models() -> Path:
    return require_dataset("slt_bt_models")


@pytest.fixture(scope="session")
def siclip_root() -> Path:
    return require_dataset("siclip")


@pytest.fixture(scope="session")
def siclip_gt() -> Path:
    return require_dataset("siclip_gt")


@pytest.fixture(scope="session")
def unisign_root() -> Path:
    return require_dataset("unisign")
