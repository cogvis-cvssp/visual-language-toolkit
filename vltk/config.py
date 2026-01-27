"""
Configuration management for VLTK.

Provides centralized path configuration for datasets, annotations,
and features with environment variable support.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional, Dict, Any
from dataclasses import dataclass, field


# Environment variable names
ENV_ANNOTATION_ROOT = "VLTK_ANNOTATION_ROOT"
ENV_VIDEO_ROOT = "VLTK_VIDEO_ROOT"
ENV_FEATURE_ROOT = "VLTK_FEATURE_ROOT"
ENV_DATASET_ROOT = "VLTK_DATASET_ROOT"


# Default paths for research network
DEFAULT_DATASET_ROOTS = {
    "singlevideo": Path("/vol/research/datasets/singlevideo"),
    "multiview": Path("/vol/research/datasets/multiview"),
    "mixedmode": Path("/vol/research/datasets/mixedmode"),
}

DEFAULT_FEATURE_ROOT = Path("/vol/research/SignFeaturePool/features2")


# Dataset-specific paths on research network
DATASET_PATHS: Dict[str, Dict[str, Any]] = {
    "bslcp": {
        "root": DEFAULT_DATASET_ROOTS["multiview"] / "BSLCP",
        "annotation_format": "elan",
        "language": "bsl",
    },
    "bslcp2": {
        "root": DEFAULT_DATASET_ROOTS["multiview"] / "BSLCP2",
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
class VLTKConfig:
    """
    Configuration container for VLTK paths and settings.

    Reads from environment variables with fallback to defaults.

    Example:
        >>> config = VLTKConfig()
        >>> print(config.annotation_root)
        PosixPath('/home/user/Projects/VLT/vltk/data/annotations/v1.0')

        >>> # Override via environment
        >>> import os
        >>> os.environ['VLTK_ANNOTATION_ROOT'] = '/custom/path'
        >>> config = VLTKConfig()
        >>> print(config.annotation_root)
        PosixPath('/custom/path')
    """

    # Default annotation root is in the VLTK package
    _default_annotation_root: Path = field(
        default_factory=lambda: Path(__file__).parent / "data" / "annotations" / "v1.0"
    )

    def __post_init__(self):
        # Ensure default paths are Path objects
        pass

    @property
    def annotation_root(self) -> Path:
        """Root directory for unified annotation files."""
        env_path = os.environ.get(ENV_ANNOTATION_ROOT)
        if env_path:
            return Path(env_path)
        return self._default_annotation_root

    @property
    def video_root(self) -> Optional[Path]:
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
    def dataset_root(self) -> Optional[Path]:
        """General dataset root (if overridden)."""
        env_path = os.environ.get(ENV_DATASET_ROOT)
        if env_path:
            return Path(env_path)
        return None

    def get_dataset_path(self, dataset: str) -> Optional[Path]:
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

    def get_dataset_info(self, dataset: str) -> Optional[Dict[str, Any]]:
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
            name for name, info in DATASET_PATHS.items()
            if info.get("language") == language.lower()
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
            name for name, info in DATASET_PATHS.items()
            if info.get("annotation_format") == annotation_format.lower()
        ]


# Global config instance
_config: Optional[VLTKConfig] = None


def get_config() -> VLTKConfig:
    """
    Get the global VLTK configuration.

    Creates the config instance on first call.

    Returns:
        VLTKConfig instance
    """
    global _config
    if _config is None:
        _config = VLTKConfig()
    return _config


def reset_config():
    """Reset the global configuration (useful for testing)."""
    global _config
    _config = None
