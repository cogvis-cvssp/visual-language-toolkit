"""Tests for sltk.config path/environment configuration."""

from __future__ import annotations

from pathlib import Path

import pytest

import sltk.config as config_mod
from sltk.config import (
    ENV_ANNOTATION_ROOT,
    ENV_DATASET_ROOT,
    ENV_DATASETS_ROOT,
    ENV_FEATURE_POOL_ROOT,
    ENV_FEATURE_ROOT,
    ENV_IK_SOLVER_ROOT,
    ENV_RESEARCH_DATA_ROOT,
    ENV_VIDEO_ROOT,
    SLTKConfig,
    get_config,
    get_default_dataset_roots,
    get_ik_solver_root,
)

# Every SLTK env var the config module reads. Cleared before each test so the
# suite is hermetic regardless of the developer's shell environment.
_ALL_ENV_VARS = [
    ENV_ANNOTATION_ROOT,
    ENV_VIDEO_ROOT,
    ENV_FEATURE_ROOT,
    ENV_DATASET_ROOT,
    ENV_RESEARCH_DATA_ROOT,
    ENV_FEATURE_POOL_ROOT,
    ENV_DATASETS_ROOT,
    ENV_IK_SOLVER_ROOT,
    "SLTK_BSLCP_ROOT",
    "SLTK_BSLCP2_ROOT",
]


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    """Ensure no SLTK_* override leaks in from the host environment."""
    for var in _ALL_ENV_VARS:
        monkeypatch.delenv(var, raising=False)
    # Reset the cached global singleton so get_config() rebuilds.
    monkeypatch.setattr(config_mod, "_config", None)
    yield


# ---------------------------------------------------------------------------
# Defaults (no env vars set)
# ---------------------------------------------------------------------------


def test_annotation_root_defaults_to_package_path():
    cfg = SLTKConfig()
    expected = Path(config_mod.__file__).parent / "data" / "annotations" / "v1.0"
    assert cfg.annotation_root == expected


def test_optional_roots_default_to_none():
    cfg = SLTKConfig()
    assert cfg.video_root is None
    assert cfg.dataset_root is None


def test_feature_root_default():
    cfg = SLTKConfig()
    # Default feature root is computed from the feature pool root at import time.
    assert cfg.feature_root == config_mod.DEFAULT_FEATURE_ROOT
    assert cfg.feature_root.name == "features2"


def test_get_ik_solver_root_defaults_to_none():
    assert get_ik_solver_root() is None


# ---------------------------------------------------------------------------
# Environment overrides
# ---------------------------------------------------------------------------


def test_annotation_root_env_override(monkeypatch, tmp_path):
    monkeypatch.setenv(ENV_ANNOTATION_ROOT, str(tmp_path / "anns"))
    cfg = SLTKConfig()
    assert cfg.annotation_root == tmp_path / "anns"


def test_video_root_env_override(monkeypatch, tmp_path):
    monkeypatch.setenv(ENV_VIDEO_ROOT, str(tmp_path / "videos"))
    cfg = SLTKConfig()
    assert cfg.video_root == tmp_path / "videos"


def test_feature_root_env_override(monkeypatch, tmp_path):
    monkeypatch.setenv(ENV_FEATURE_ROOT, str(tmp_path / "feats"))
    cfg = SLTKConfig()
    assert cfg.feature_root == tmp_path / "feats"


def test_dataset_root_env_override(monkeypatch, tmp_path):
    monkeypatch.setenv(ENV_DATASET_ROOT, str(tmp_path / "ds"))
    cfg = SLTKConfig()
    assert cfg.dataset_root == tmp_path / "ds"


def test_ik_solver_root_env_override(monkeypatch, tmp_path):
    monkeypatch.setenv(ENV_IK_SOLVER_ROOT, str(tmp_path / "ik"))
    assert get_ik_solver_root() == tmp_path / "ik"


# ---------------------------------------------------------------------------
# Default-path / directory resolution branches
# ---------------------------------------------------------------------------


def test_research_data_root_default():
    assert config_mod._get_research_data_root() == Path.home() / "sltk-data"


def test_research_data_root_env_override(monkeypatch, tmp_path):
    monkeypatch.setenv(ENV_RESEARCH_DATA_ROOT, str(tmp_path))
    assert config_mod._get_research_data_root() == tmp_path


def test_datasets_root_derived_from_research_root(monkeypatch, tmp_path):
    monkeypatch.setenv(ENV_RESEARCH_DATA_ROOT, str(tmp_path))
    assert config_mod._get_datasets_root() == tmp_path / "datasets"


def test_datasets_root_direct_env_override(monkeypatch, tmp_path):
    monkeypatch.setenv(ENV_DATASETS_ROOT, str(tmp_path / "custom_ds"))
    assert config_mod._get_datasets_root() == tmp_path / "custom_ds"


def test_feature_pool_root_derived_from_research_root(monkeypatch, tmp_path):
    monkeypatch.setenv(ENV_RESEARCH_DATA_ROOT, str(tmp_path))
    assert config_mod._get_feature_pool_root() == tmp_path / "SignFeaturePool"


def test_feature_pool_root_direct_env_override(monkeypatch, tmp_path):
    monkeypatch.setenv(ENV_FEATURE_POOL_ROOT, str(tmp_path / "pool"))
    assert config_mod._get_feature_pool_root() == tmp_path / "pool"


def test_default_dataset_roots_uses_datasets_root(monkeypatch, tmp_path):
    monkeypatch.setenv(ENV_DATASETS_ROOT, str(tmp_path / "ds"))
    roots = get_default_dataset_roots()
    assert roots["singlevideo"] == tmp_path / "ds" / "singlevideo"
    assert roots["multiview"] == tmp_path / "ds" / "multiview"
    assert roots["mixedmode"] == tmp_path / "ds" / "mixedmode"


# ---------------------------------------------------------------------------
# Path-building helpers and dataset lookups
# ---------------------------------------------------------------------------


def test_get_annotation_path_appends_normalized_dataset(monkeypatch, tmp_path):
    monkeypatch.setenv(ENV_ANNOTATION_ROOT, str(tmp_path))
    cfg = SLTKConfig()
    # Dataset names are lowercased and hyphens normalized to underscores.
    assert cfg.get_annotation_path("MS-ASL") == tmp_path / "ms_asl"


def test_get_feature_path_uses_dataset_and_format(monkeypatch, tmp_path):
    monkeypatch.setenv(ENV_FEATURE_ROOT, str(tmp_path))
    cfg = SLTKConfig()
    assert cfg.get_feature_path("wlasl", "smpl") == tmp_path / "wlasl" / "smpl"
    # Default format is wilor.
    assert cfg.get_feature_path("wlasl") == tmp_path / "wlasl" / "wilor"


def test_get_dataset_path_env_override_takes_precedence(monkeypatch, tmp_path):
    monkeypatch.setenv(ENV_DATASET_ROOT, str(tmp_path / "ds"))
    cfg = SLTKConfig()
    assert cfg.get_dataset_path("bslcp") == tmp_path / "ds" / "bslcp"


def test_get_dataset_path_known_dataset():
    cfg = SLTKConfig()
    path = cfg.get_dataset_path("how2sign")
    assert path is not None
    assert path == config_mod.DATASET_PATHS["how2sign"]["root"]


def test_get_dataset_path_unknown_returns_none():
    cfg = SLTKConfig()
    assert cfg.get_dataset_path("not_a_real_dataset") is None


def test_get_dataset_info_known_and_unknown():
    cfg = SLTKConfig()
    info = cfg.get_dataset_info("bslcp")
    assert info is not None
    assert info["language"] == "bsl"
    assert info["annotation_format"] == "elan"
    assert cfg.get_dataset_info("nope") is None


def test_list_datasets_nonempty():
    cfg = SLTKConfig()
    names = cfg.list_datasets()
    assert "bslcp" in names
    assert "wlasl" in names


def test_list_datasets_by_language():
    cfg = SLTKConfig()
    bsl = cfg.list_datasets_by_language("BSL")  # case-insensitive
    assert "bslcp" in bsl
    assert all(config_mod.DATASET_PATHS[n]["language"] == "bsl" for n in bsl)


def test_list_datasets_by_format():
    cfg = SLTKConfig()
    elan = cfg.list_datasets_by_format("ELAN")  # case-insensitive
    assert "bslcp" in elan
    assert all(config_mod.DATASET_PATHS[n]["annotation_format"] == "elan" for n in elan)


# ---------------------------------------------------------------------------
# Global singleton accessor
# ---------------------------------------------------------------------------


def test_get_config_returns_singleton():
    first = get_config()
    second = get_config()
    assert first is second
    assert isinstance(first, SLTKConfig)
