"""Base classes for index-detection backends.

Mirrors the pose-extraction / segmentation pattern (:mod:`sltk.extraction.base`,
:mod:`sltk.segmentation.base`): a config dataclass + an abstract base class. An
*index detector* classifies one sign segment (body + hand 3D keypoints) as
"index" (pointing) or "lexical".

This module is import-light and **torch-free at module scope** so ``import
sltk`` and :func:`sltk.indexing.list_index_detectors` never pull torch --
concrete backends import torch lazily.
"""

from __future__ import annotations

import os
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path

# Sign language -> released model key ("b"/"m" in the "ipn-b"/"ipn-m" weight
# folders). Each model transfers poorly to the other sign language.
LANGUAGE_TO_MODEL = {"bsl": "b", "dgs": "m"}


@dataclass
class IndexDetectorConfig:
    """Configuration for an index-detection backend.

    Attributes:
        language: Sign language of the input video -- ``"bsl"`` (British Sign
            Language) or ``"dgs"`` (German Sign Language) -- selects which
            released model to load. Each model transfers poorly to the other
            language.
        weights_dir: Explicit local folder (``config.json`` +
            ``model.safetensors``) overriding the language-based resolution.
        device: Torch device string (``"auto"`` resolves to CUDA when available).
        threshold: Index-probability decision threshold; ``None`` uses the
            value stored with the weights (0.5).
    """

    language: str = "bsl"
    weights_dir: str | Path | None = None
    device: str = "auto"
    threshold: float | None = None

    def __post_init__(self) -> None:
        from sltk.utils.device import resolve_device

        self.device = resolve_device(self.device)


class BaseIndexDetector(ABC):
    """Interface an index-detection backend exposes to the registry / CLI.

    ``ipn``'s :class:`~sltk.indexing.detector.IndexDetector` satisfies this
    interface directly (duck-typed, **not** by subclassing it) so its public
    API stays identical to the original ``ipn`` package -- see
    ``docs/extending.md``. This ABC documents the contract for future backends.
    """

    @classmethod
    @abstractmethod
    def from_pretrained(cls, name_or_path, *, device=None, threshold=None):
        """Load a backend from a local folder or a Hub repo id."""

    @abstractmethod
    def predict(self, body, right, left, threshold: float | None = None):
        """Label one segment."""

    @abstractmethod
    def predict_proba(self, body, right, left) -> float:
        """Index probability of one segment."""

    @abstractmethod
    def predict_batch(self, segments, batch_size: int = 1, threshold: float | None = None):
        """Label many segments."""

    @abstractmethod
    def predict_proba_batch(self, segments, batch_size: int = 1) -> list[float]:
        """Index probabilities of many segments."""

    @abstractmethod
    def preprocess(self, body, right, left):
        """Validate and normalise one segment's raw keypoints."""

    @property
    @abstractmethod
    def trained_on(self) -> str:
        """Training corpus of the loaded weights."""

    @property
    @abstractmethod
    def threshold(self) -> float:
        """Default index-probability decision threshold."""


_WEIGHT_FILES = ("config.json", "model.safetensors")


def _require_weight_files(folder: Path, source: str) -> Path:
    missing = [f for f in _WEIGHT_FILES if not (folder / f).exists()]
    if missing:
        raise FileNotFoundError(
            f"IPN weights folder {folder} ({source}) is missing {', '.join(missing)}"
        )
    return folder


def resolve_index_weights_dir(language: str, weights_dir: str | Path | None = None) -> Path:
    """Resolve the local weights folder (``config.json`` + ``model.safetensors``)
    for a sign language.

    Resolution order:
        1. ``weights_dir`` if given explicitly.
        2. ``SLTK_IPN_DIR`` env var -- a folder containing ``ipn-b/`` and
           ``ipn-m/`` subfolders.
        3. The SLTK weights cache, downloading from the weights hub any file
           that is missing (so an interrupted download is completed on the
           next call; see :mod:`sltk.extraction.weights`).

    Args:
        language: ``"bsl"`` or ``"dgs"``.
        weights_dir: Explicit local folder override.

    Returns:
        Path to the folder holding ``config.json`` and ``model.safetensors``.

    Raises:
        ValueError: If ``language`` is not a known IPN language.
        FileNotFoundError: If an explicit folder is incomplete, or no weights
            can be resolved.
    """
    if weights_dir is not None:
        return _require_weight_files(Path(weights_dir), "weights_dir")

    lang = language.lower()
    if lang not in LANGUAGE_TO_MODEL:
        raise ValueError(
            f"Unknown language {language!r} for the Index Proposal Network. Use 'bsl' "
            "(British Sign Language -> the B model) or 'dgs' (German Sign Language -> "
            "the M model); each model transfers poorly to the other sign language."
        )
    model_key = LANGUAGE_TO_MODEL[lang]

    env_root = os.environ.get("SLTK_IPN_DIR")
    if env_root:
        return _require_weight_files(Path(env_root) / f"ipn-{model_key}", "SLTK_IPN_DIR")

    from sltk.extraction.weights import get_weight_path

    # Resolve both files: each lookup downloads its file if it is missing, so a
    # cache holding only config.json (an interrupted download) gets repaired.
    config_path = get_weight_path(f"ipn_{model_key}_config")
    weights_path = get_weight_path(f"ipn_{model_key}_weights")
    if (
        config_path is not None
        and weights_path is not None
        and Path(config_path).parent == Path(weights_path).parent
    ):
        return Path(config_path).parent

    raise FileNotFoundError(
        f"IPN {lang.upper()} weights not found. Set SLTK_IPN_DIR=/path/to/folder "
        "(containing ipn-b/ and ipn-m/ subfolders, each with config.json and "
        "model.safetensors), or set SLTK_AUTO_DOWNLOAD=1 to download them from the "
        "SLTK weights hub."
    )
