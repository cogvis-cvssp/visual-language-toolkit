"""
Configuration management for SLTK.

Provides centralized path configuration for datasets, annotations,
and features with environment variable support.

This module is the single documented source of truth for every ``SLTK_*``
environment variable understood anywhere in the package. The path/runtime
vars are defined here; the model-weight override vars are owned by
:mod:`sltk.extraction.weights` (and the download/cache vars by
:mod:`sltk.weights.hub`) and re-exported below so there is one authoritative
list. See ``ALL_ENV_VARS`` for the machine-readable registry.

Path roots (defaults target the research network):
    SLTK_RESEARCH_DATA_ROOT  - Base path for research data (default: ~/sltk-data)
    SLTK_FEATURE_POOL_ROOT   - Base path for feature pool (default: <research>/SignFeaturePool)
    SLTK_DATASETS_ROOT       - Base path for datasets (default: <research>/datasets)
    SLTK_DATASET_ROOT        - General dataset root override (per-dataset subdir)
    SLTK_ANNOTATION_ROOT     - Path to unified annotation corpus (see annotation_root)
    SLTK_VIDEO_ROOT          - Override for video root
    SLTK_FEATURE_ROOT        - Path to extracted features
    SLTK_IK_SOLVER_ROOT      - Path to IK solver installation
    SLTK_BSLCP_ROOT          - BSLCP corpus root (default: <datasets>/multiview/BSLCP)
    SLTK_BSLCP2_ROOT         - BSLCP2 corpus root (default: <datasets>/multiview/BSLCP2)

Weight overrides (owned by sltk.extraction.weights.ENV_OVERRIDES; point each
at a specific file to bypass bundled/auto-downloaded weights):
    SLTK_WILOR_CHECKPOINT       - WiLoR hand pose model checkpoint
    SLTK_WILOR_DETECTOR         - YOLO hand detector for WiLoR
    SLTK_WILOR_CONFIG           - WiLoR model configuration
    SLTK_NLF_MODEL              - NLF SMPLX pose estimation model (TorchScript)
    SLTK_NLF_SMPLX              - SMPLX body model neutral shape
    SLTK_NLF_DETECTOR           - YOLOv8 body detector for NLF
    SLTK_SIGNREP_CHECKPOINT     - SignRep video embedding model checkpoint
    SLTK_SEGMENTER_CHECKPOINT   - Sign segmentation model checkpoint (resolves "segmenter")
    SLTK_SEGMENTER_V2_CHECKPOINT- Sign segmentation v2 checkpoint (resolves "segmenter_v2")
    SLTK_TEASER_CHECKPOINT      - TEASER FLAME face encoder checkpoint
    SLTK_TEASER_FACE_DETECTOR   - YOLOv8 face detector for TEASER
    SLTK_FLAME_MODEL            - FLAME 2020 generic face model (pickle)
    SLTK_FLAME_CENTROIDS        - K-means centroids for expression classification
    SLTK_FLAME_INDICES          - Lower-face vertex indices for classification
    SLTK_SMPLFX_MODEL           - SMPLX neutral body model for SMPLFX fitting
    SLTK_SMPLFX_SEGMENTATION    - SMPLX vertex segmentation JSON
    SLTK_SMPLFX_FLAME_MASKS     - FLAME vertex masks (PKL) for SMPLFX face fitting
    SLTK_SMPLFX_FLAME_CORR      - SMPLX-to-FLAME correspondence mapping (NPY)
    SLTK_DEPTH_ANYTHING_VITS    - Video Depth Anything ViT-S checkpoint
    SLTK_DEPTH_ANYTHING_VITL    - Video Depth Anything ViT-L checkpoint

Weight download / cache (owned by sltk.weights.hub):
    SLTK_WEIGHTS_DIR    - Cache dir for auto-downloaded weights (default: ~/.cache/sltk/weights)
    SLTK_AUTO_DOWNLOAD  - Set to 1/true/yes to download missing weights without prompting

Runtime flags:
    SLTK_ENABLE_MPS               - Set to 1 to allow Apple MPS device selection
    SLTK_STRICT_CHECKPOINT_LOADING- Set to 1 to forbid the unsafe torch.load fallback
"""

from __future__ import annotations

import logging
import os
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

# Environment variable names
ENV_ANNOTATION_ROOT = "SLTK_ANNOTATION_ROOT"
ENV_VIDEO_ROOT = "SLTK_VIDEO_ROOT"
ENV_FEATURE_ROOT = "SLTK_FEATURE_ROOT"
ENV_DATASET_ROOT = "SLTK_DATASET_ROOT"

# New environment variables for configurable paths
ENV_RESEARCH_DATA_ROOT = "SLTK_RESEARCH_DATA_ROOT"
ENV_FEATURE_POOL_ROOT = "SLTK_FEATURE_POOL_ROOT"
ENV_DATASETS_ROOT = "SLTK_DATASETS_ROOT"
ENV_IK_SOLVER_ROOT = "SLTK_IK_SOLVER_ROOT"

# Dataset-specific root overrides
ENV_BSLCP_ROOT = "SLTK_BSLCP_ROOT"
ENV_BSLCP2_ROOT = "SLTK_BSLCP2_ROOT"

# Runtime behaviour flags (read elsewhere; centralised here for documentation)
ENV_ENABLE_MPS = "SLTK_ENABLE_MPS"
ENV_STRICT_CHECKPOINT_LOADING = "SLTK_STRICT_CHECKPOINT_LOADING"


def _get_research_data_root() -> Path:
    """Get the research data root from environment or default."""
    p = Path(os.environ.get(ENV_RESEARCH_DATA_ROOT, Path.home() / "sltk-data"))
    if not p.exists() and ENV_RESEARCH_DATA_ROOT not in os.environ:
        logger.debug(
            "Default research data root %s not found; set %s to configure",
            p,
            ENV_RESEARCH_DATA_ROOT,
        )
    return p


def _get_datasets_root() -> Path:
    """Get the datasets root from environment or default."""
    env_val = os.environ.get(ENV_DATASETS_ROOT)
    if env_val:
        return Path(env_val)
    return _get_research_data_root() / "datasets"


def _get_feature_pool_root() -> Path:
    """Get the feature pool root from environment or default."""
    env_val = os.environ.get(ENV_FEATURE_POOL_ROOT)
    if env_val:
        return Path(env_val)
    return _get_research_data_root() / "SignFeaturePool"


# Default paths for research network (computed from environment)
def get_default_dataset_roots() -> dict[str, Path]:
    """Get default dataset root paths, configurable via environment."""
    datasets_root = _get_datasets_root()
    return {
        "singlevideo": datasets_root / "singlevideo",
        "multiview": datasets_root / "multiview",
        "mixedmode": datasets_root / "mixedmode",
    }


# Legacy compatibility - these are computed at import time
# but will respect environment variables if set
DEFAULT_DATASET_ROOTS = get_default_dataset_roots()

DEFAULT_FEATURE_ROOT = _get_feature_pool_root() / "features2"


# Dataset-specific paths on research network.
# BSLCP/BSLCP2 live under the multiview datasets root by default; override with
# SLTK_BSLCP_ROOT / SLTK_BSLCP2_ROOT to point at a local copy. No developer-
# specific absolute path is baked in here.
_BSLCP_ROOT = Path(
    os.environ.get(ENV_BSLCP_ROOT, str(DEFAULT_DATASET_ROOTS["multiview"] / "BSLCP"))
)
_BSLCP2_ROOT = Path(
    os.environ.get(ENV_BSLCP2_ROOT, str(DEFAULT_DATASET_ROOTS["multiview"] / "BSLCP2"))
)

DATASET_PATHS: dict[str, dict[str, Any]] = {
    "bslcp": {
        "root": _BSLCP_ROOT,
        "annotation_format": "elan",
        "language": "bsl",
    },
    "bslcp2": {
        "root": _BSLCP2_ROOT,
        "annotation_format": "elan",
        "language": "bsl",
    },
    "bobsl": {
        "root": DEFAULT_DATASET_ROOTS["mixedmode"] / "BOBSL",
        "annotation_format": "bobsl",  # TSV + pickle + VTT
        "language": "bsl",
    },
    "how2sign": {
        "root": DEFAULT_DATASET_ROOTS["singlevideo"] / "how2sign",
        "annotation_format": "csv",
        "language": "asl",
    },
    "how2signvids": {
        "root": DEFAULT_DATASET_ROOTS["singlevideo"] / "how2signvids",
        "annotation_format": "csv",
        "language": "asl",
    },
    "asl_citizen": {
        "root": DEFAULT_DATASET_ROOTS["singlevideo"] / "ASL_Citizen",
        "annotation_format": "csv",
        "language": "asl",
    },
    "asldict": {
        "root": DEFAULT_DATASET_ROOTS["singlevideo"] / "asldict",
        "annotation_format": "asldict_json",
        "language": "asl",
    },
    "bsldict": {
        "root": DEFAULT_DATASET_ROOTS["singlevideo"] / "bsldict",
        "annotation_format": "asldict_json",  # Same format as asldict
        "language": "bsl",
    },
    "ms_asl": {
        "root": DEFAULT_DATASET_ROOTS["singlevideo"] / "ms-asl",
        "annotation_format": "msasl_json",
        "language": "asl",
    },
    "wlasl": {
        "root": DEFAULT_DATASET_ROOTS["singlevideo"] / "wlasl2",
        "annotation_format": "wlasl_json",
        "language": "asl",
    },
    "wlasl0": {
        "root": DEFAULT_DATASET_ROOTS["singlevideo"] / "wlasl0",
        "annotation_format": "wlasl_json",
        "language": "asl",
    },
    "wlasl1": {
        "root": DEFAULT_DATASET_ROOTS["singlevideo"] / "wlasl1",
        "annotation_format": "wlasl_json",
        "language": "asl",
    },
    "wlasl2": {
        "root": DEFAULT_DATASET_ROOTS["singlevideo"] / "wlasl2",
        "annotation_format": "wlasl_json",
        "language": "asl",
    },
    "yt_asl": {
        "root": DEFAULT_DATASET_ROOTS["singlevideo"] / "YouTube-ASL",
        "annotation_format": "vtt",
        "language": "asl",
    },
    "ytsl_25": {
        "root": DEFAULT_DATASET_ROOTS["singlevideo"] / "ytsl-25",
        "annotation_format": "tsv",
        "language": "mixed",
    },
    "bslzone": {
        "root": DEFAULT_DATASET_ROOTS["singlevideo"] / "bslzone",
        "annotation_format": "bslzone",  # VTT + text scenes
        "language": "bsl",
    },
    "csl_daily": {
        "root": DEFAULT_DATASET_ROOTS["singlevideo"] / "csl-daily",
        "annotation_format": "csl_daily_json",
        "language": "csl",
    },
    "cslnews": {
        "root": DEFAULT_DATASET_ROOTS["singlevideo"] / "cslnews",
        "annotation_format": "csl_daily_json",
        "language": "csl",
    },
    "phoenix": {
        "root": DEFAULT_DATASET_ROOTS["singlevideo"] / "phoenix",
        "annotation_format": "phoenix_csv",
        "language": "dgs",
    },
    "rachel": {
        "root": DEFAULT_DATASET_ROOTS["singlevideo"] / "rachel",
        "annotation_format": "csv",
        "language": "bsl",
    },
}


@dataclass
class SLTKConfig:
    """
    Configuration container for SLTK paths and settings.

    Reads from environment variables with fallback to defaults.

    Example:
        >>> config = SLTKConfig()
        >>> print(config.annotation_root)
        PosixPath('/home/user/Projects/VLT/sltk/data/annotations/v1.0')

        >>> # Override via environment
        >>> import os
        >>> os.environ['SLTK_ANNOTATION_ROOT'] = '/custom/path'
        >>> config = SLTKConfig()
        >>> print(config.annotation_root)
        PosixPath('/custom/path')
    """

    # Default annotation root is in the SLTK package. The corpus is neither in the
    # repo nor in pip wheels (it is derived from licence-restricted data), so
    # generate it locally and set SLTK_ANNOTATION_ROOT unless it was written here.
    _default_annotation_root: Path = field(
        default_factory=lambda: Path(__file__).parent / "data" / "annotations" / "v1.0"
    )

    @property
    def annotation_root(self) -> Path:
        """Root directory for unified annotation files.

        Override with ``SLTK_ANNOTATION_ROOT``. The default resolves to the
        in-package ``data/annotations/v1.0`` directory, which is not distributed;
        it only exists if the corpus was generated there. Otherwise point the
        env var at a locally generated copy.
        """
        env_path = os.environ.get(ENV_ANNOTATION_ROOT)
        if env_path:
            return Path(env_path)
        return self._default_annotation_root

    @property
    def video_root(self) -> Path | None:
        """Root directory for video files (if overridden)."""
        env_path = os.environ.get(ENV_VIDEO_ROOT)
        if env_path:
            return Path(env_path)
        return None

    @property
    def feature_root(self) -> Path:
        """Root directory for pre-extracted features."""
        env_path = os.environ.get(ENV_FEATURE_ROOT)
        if env_path:
            return Path(env_path)
        return DEFAULT_FEATURE_ROOT

    @property
    def dataset_root(self) -> Path | None:
        """General dataset root (if overridden)."""
        env_path = os.environ.get(ENV_DATASET_ROOT)
        if env_path:
            return Path(env_path)
        return None

    def get_dataset_path(self, dataset: str) -> Path | None:
        """
        Get the root path for a specific dataset.

        Args:
            dataset: Dataset name (e.g., 'bslcp', 'wlasl')

        Returns:
            Path to dataset root, or None if not found
        """
        dataset = dataset.lower().replace("-", "_")

        # Check environment override first
        if self.dataset_root:
            return self.dataset_root / dataset

        # Look up in known paths
        if dataset in DATASET_PATHS:
            return DATASET_PATHS[dataset]["root"]

        return None

    def get_dataset_info(self, dataset: str) -> dict[str, Any] | None:
        """
        Get configuration info for a specific dataset.

        Args:
            dataset: Dataset name

        Returns:
            Dictionary with root, annotation_format, language, etc.
        """
        dataset = dataset.lower().replace("-", "_")
        return DATASET_PATHS.get(dataset)

    def get_annotation_path(self, dataset: str) -> Path:
        """
        Get the unified annotation directory for a dataset.

        Args:
            dataset: Dataset name

        Returns:
            Path to dataset's unified annotation directory
        """
        dataset = dataset.lower().replace("-", "_")
        return self.annotation_root / dataset

    def get_feature_path(self, dataset: str, format: str = "wilor") -> Path:
        """
        Get the feature directory for a dataset and format.

        Args:
            dataset: Dataset name
            format: Feature format ('wilor', 'smpl', etc.)

        Returns:
            Path to features directory
        """
        dataset = dataset.lower().replace("-", "_")
        return self.feature_root / dataset / format

    def list_datasets(self) -> list:
        """List all known dataset names."""
        return list(DATASET_PATHS.keys())

    def list_datasets_by_language(self, language: str) -> list:
        """
        List datasets for a specific sign language.

        Args:
            language: Language code ('asl', 'bsl', 'csl', 'dgs', etc.)

        Returns:
            List of dataset names
        """
        return [
            name for name, info in DATASET_PATHS.items() if info.get("language") == language.lower()
        ]

    def list_datasets_by_format(self, annotation_format: str) -> list:
        """
        List datasets using a specific annotation format.

        Args:
            annotation_format: Format name ('elan', 'csv', 'wlasl_json', etc.)

        Returns:
            List of dataset names
        """
        return [
            name
            for name, info in DATASET_PATHS.items()
            if info.get("annotation_format") == annotation_format.lower()
        ]


# Global config instance
_config: SLTKConfig | None = None
_config_lock = threading.Lock()


def get_config() -> SLTKConfig:
    """
    Get the global SLTK configuration.

    Creates the config instance on first call.
    Thread-safe using double-checked locking pattern.

    Returns:
        SLTKConfig instance
    """
    global _config
    if _config is None:
        with _config_lock:
            # Double-check after acquiring lock
            if _config is None:
                _config = SLTKConfig()
    return _config


# ============================================================================
# Model Path Helpers
# ============================================================================


def get_ik_solver_root() -> Path | None:
    """Get the IK solver installation root from environment."""
    env_val = os.environ.get(ENV_IK_SOLVER_ROOT)
    if env_val:
        return Path(env_val)
    return None


# ============================================================================
# Authoritative SLTK_* environment-variable registry
# ============================================================================
#
# Single source of truth. Path/runtime vars are defined in this module; the
# model-weight override names are owned by sltk.extraction.weights and the
# download/cache names by sltk.weights.hub, and are re-exported here (not
# redefined) so callers have one list to consult. See the module docstring for
# human-readable descriptions.


def _build_env_var_registry() -> dict[str, dict[str, str]]:
    """Collect every SLTK_* env var, grouped by category.

    Weight-override and cache var names are imported from their owning modules
    rather than duplicated, so this registry can never drift out of sync.
    """
    # Imported lazily to keep config import cheap and cycle-free; both modules
    # only depend on stdlib + sltk.exceptions.
    from sltk.extraction.weights import ENV_OVERRIDES, WEIGHT_DESCRIPTIONS

    weights = {
        env_var: WEIGHT_DESCRIPTIONS.get(name, "") for name, env_var in ENV_OVERRIDES.items()
    }

    return {
        "paths": {
            ENV_RESEARCH_DATA_ROOT: "Base path for research data (default: ~/sltk-data)",
            ENV_FEATURE_POOL_ROOT: "Base path for feature pool",
            ENV_DATASETS_ROOT: "Base path for datasets",
            ENV_DATASET_ROOT: "General dataset root override (per-dataset subdir)",
            ENV_ANNOTATION_ROOT: "Path to unified annotation corpus",
            ENV_VIDEO_ROOT: "Override for video root",
            ENV_FEATURE_ROOT: "Path to extracted features",
            ENV_IK_SOLVER_ROOT: "Path to IK solver installation",
            ENV_BSLCP_ROOT: "BSLCP corpus root",
            ENV_BSLCP2_ROOT: "BSLCP2 corpus root",
        },
        "weights": weights,
        "weights_cache": {
            "SLTK_WEIGHTS_DIR": "Cache dir for auto-downloaded weights",
            "SLTK_AUTO_DOWNLOAD": "Set to 1/true/yes to download missing weights without prompting",
        },
        "runtime": {
            ENV_ENABLE_MPS: "Set to 1 to allow Apple MPS device selection",
            ENV_STRICT_CHECKPOINT_LOADING: ("Set to 1 to forbid the unsafe torch.load fallback"),
        },
    }


# Grouped registry: {group_name: {ENV_VAR: description}}.
ENV_VARS: dict[str, dict[str, str]] = _build_env_var_registry()

# Flat list of every recognised SLTK_* env var name.
ALL_ENV_VARS: list[str] = sorted(name for group in ENV_VARS.values() for name in group)
