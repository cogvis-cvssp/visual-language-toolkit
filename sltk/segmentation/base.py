"""Base classes for sign-language segmentation backends.

Mirrors the pose-extraction pattern (:mod:`sltk.extraction.base`): a config
dataclass + an abstract base class. A *segmenter* turns per-frame features into
per-frame **BIO** labels (``0=OUT``, ``1=IN``, ``2=BEGIN``); the model-agnostic
downstream layer (:mod:`sltk.segmentation.postprocess` / :mod:`.output`) converts
those labels into segments / ELAN / JSON.

This module is import-light and **torch-free at module scope** so ``import sltk``
and :func:`sltk.segmentation.list_segmenters` never pull torch — concrete
backends import torch lazily inside :meth:`BaseSegmenter.load_model`.
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:  # pragma: no cover - typing only
    import torch

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class InputSpec:
    """The per-frame feature contract a segmenter consumes.

    Modelling this declaratively (rather than hard-coding 192-dim WiLoR features)
    lets different segmenters consume different inputs while sharing the same
    ``predict`` / ``run_h5`` machinery.

    Attributes:
        feature_dim: Length of the per-frame feature vector (e.g. ``192``).
        source_format: The extractor H5 format the features are derived from
            (e.g. ``"wilor"``); :meth:`BaseSegmenter.load_features` dispatches on it.
        fps: The model's native frame rate.
        description: Human-readable note.
    """

    feature_dim: int
    source_format: str
    fps: float = 50.0
    description: str = ""


@dataclass
class SegmenterConfig:
    """Base configuration shared by all segmenters.

    Attributes:
        device: Torch device string (``"auto"`` resolves to CUDA when available).
        checkpoint_path: Explicit checkpoint path; ``None`` lets the subclass
            config resolve a bundled/HF weight in ``__post_init__``.
        include_begin: Keep ``BEGIN`` (2) labels (``True``) or merge them into
            ``IN`` (1) for plain inside/outside output (``False``).
        verbose: Emit progress logging.
        extra: Arbitrary pass-through metadata.
    """

    device: str = "auto"
    checkpoint_path: str | None = None
    include_begin: bool = True
    verbose: bool = True
    extra: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        from sltk.utils.device import resolve_device

        self.device = resolve_device(self.device)


class BaseSegmenter(ABC):
    """Abstract base class for sign-boundary segmenters.

    Subclass contract:
        * Implement :meth:`name`, :meth:`input_spec`, :meth:`load_model`,
          :meth:`predict`.
        * :meth:`predict` must return a 1-D integer tensor of per-frame BIO
          labels in ``{0, 1, 2}`` and auto-call :meth:`load_model` if needed.
        * The base provides :meth:`load_features`, :meth:`run_h5`, and the
          context-manager / :meth:`close` lifecycle.
    """

    def __init__(self, config: SegmenterConfig | None = None):
        self.config = config or SegmenterConfig()
        self._model: Any = None
        self._initialized = False

    def __del__(self):  # pragma: no cover - best-effort cleanup
        try:
            self.close()
        except Exception:
            pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def close(self) -> None:
        """Release the loaded model. Override for backend-specific cleanup."""
        self._model = None
        self._initialized = False

    @property
    @abstractmethod
    def name(self) -> str:
        """Canonical backend name (the value the registry/CLI accept)."""

    @property
    @abstractmethod
    def input_spec(self) -> InputSpec:
        """The feature contract this segmenter consumes."""

    @property
    def is_initialized(self) -> bool:
        return self._initialized

    @abstractmethod
    def load_model(self, **kwargs) -> None:
        """Load the heavy model (lazy; imports torch here)."""

    @abstractmethod
    def predict(
        self,
        features: torch.Tensor,
        include_begin: bool | None = None,
    ) -> torch.Tensor:
        """Run segmentation on a single feature tensor.

        Args:
            features: ``(num_frames, input_spec.feature_dim)`` float tensor.
            include_begin: Keep BEGIN labels. ``None`` falls back to
                ``self.config.include_begin``.

        Returns:
            ``(num_frames,)`` integer tensor of BIO labels (``0/1/2``).
        """

    # -- shared, model-agnostic helpers -------------------------------------
    def load_features(self, h5_path: str | Path) -> torch.Tensor:
        """Load the per-frame feature tensor for one H5 file.

        Dispatches on :attr:`input_spec.source_format`. Backends consuming a
        different representation override this.
        """
        fmt = self.input_spec.source_format
        if fmt == "wilor":
            from sltk.segmentation.h5_loader import h5_to_features

            return h5_to_features(Path(h5_path))
        raise NotImplementedError(
            f"No feature loader for source_format={fmt!r}; override load_features()."
        )

    def run_h5(
        self,
        input_path: str | Path,
        include_begin: bool | None = None,
    ) -> dict[str, torch.Tensor]:
        """Run inference on a single ``.h5`` file or a directory of them.

        Returns:
            ``{video_name: (num_frames,) BIO tensor}``.
        """
        input_path = Path(input_path)
        if input_path.is_file():
            files = [input_path]
        elif input_path.is_dir():
            files = sorted(input_path.glob("*.h5"))
        else:
            raise FileNotFoundError(f"Input path not found: {input_path}")

        predictions: dict[str, torch.Tensor] = {}
        for f in files:
            features = self.load_features(f)
            if self.config.verbose:
                logger.info("Segmenting %s (%d frames)", f.stem, features.shape[0])
            predictions[f.stem] = self.predict(features, include_begin=include_begin)
        return predictions
