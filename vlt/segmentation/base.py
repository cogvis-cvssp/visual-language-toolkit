"""Base classes for sign-language segmentation backends.

Mirrors the pose-extraction pattern (:mod:`vlt.extraction.base`): a config
dataclass + an abstract base class. A *segmenter* turns per-frame features into
per-frame **BIO** labels (``0=OUT``, ``1=IN``, ``2=BEGIN``); the model-agnostic
downstream layer (:mod:`vlt.segmentation.postprocess` / :mod:`.output`) converts
those labels into segments / ELAN / JSON.

This module is import-light and **torch-free at module scope** so ``import vlt``
and :func:`vlt.segmentation.list_segmenters` never pull torch — concrete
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
        from vlt.utils.device import resolve_device

        self.device = resolve_device(self.device)


# Extractor suffixes that may appear at the end of a WiLoR file stem, and the
# NLF suffixes to try after stripping them.
_WILOR_SUFFIXES = ("_wilor", "_hands", "_hand_pose", "_hand")
_NLF_SUFFIXES = ("_nlf", "_body", "_smpl", "_smplx", "_nlf_body", "")


def _is_nlf_companion(candidate: Path, wilor_file: Path) -> bool:
    """True if *candidate* exists, is not *wilor_file*, and is not tagged as another extractor.

    Legacy files with no ``extractor`` attribute are accepted.
    """
    if not candidate.is_file():
        return False
    if candidate.resolve() == wilor_file.resolve():
        return False
    try:
        import h5py

        with h5py.File(candidate, "r") as f:
            extractor = f.attrs.get("extractor")
    except OSError:
        return False
    if isinstance(extractor, bytes):
        extractor = extractor.decode()
    return extractor is None or str(extractor).lower() == "nlf"


def _resolve_nlf_path(wilor_file: Path, nlf_hint: Path) -> Path | None:
    """Return the NLF H5 file to pair with *wilor_file*, or ``None``.

    *nlf_hint* may be:
    - An existing file → returned directly.
    - A directory → searched with two strategies:
        1. Exact filename match (``nlf_hint / wilor_file.name``).
        2. Strip a known WiLoR suffix from the stem, then try NLF suffixes.

    A candidate is never *wilor_file* itself, nor a file whose ``extractor``
    attribute names another extractor, so a WiLoR file in the same folder as
    its NLF companion is not paired with itself or another WiLoR file.
    """
    if nlf_hint.is_file():
        if _is_nlf_companion(nlf_hint, wilor_file):
            return nlf_hint
        logger.warning("%s is not an NLF file for %s — skipping NLF.", nlf_hint, wilor_file.name)
        return None

    if not nlf_hint.is_dir():
        logger.warning("nlf_dir %s is neither a file nor a directory — skipping NLF.", nlf_hint)
        return None

    # Strategy 1: exact filename
    candidate = nlf_hint / wilor_file.name
    if _is_nlf_companion(candidate, wilor_file):
        return candidate

    # Strategy 2: strip WiLoR suffix, try NLF suffix variants
    stem = wilor_file.stem
    for wsuf in _WILOR_SUFFIXES:
        if stem.endswith(wsuf):
            base = stem[: -len(wsuf)]
            for nsuf in _NLF_SUFFIXES:
                candidate = nlf_hint / f"{base}{nsuf}.h5"
                if _is_nlf_companion(candidate, wilor_file):
                    return candidate
            break  # found the WiLoR suffix; no need to try others

    logger.debug("No NLF companion found for %s in %s.", wilor_file.name, nlf_hint)
    return None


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
            from vlt.segmentation.h5_loader import h5_to_features

            return h5_to_features(Path(h5_path))
        raise NotImplementedError(
            f"No feature loader for source_format={fmt!r}; override load_features()."
        )

    def run_h5(
        self,
        input_path: str | Path,
        include_begin: bool | None = None,
        nlf_dir: str | Path | None = None,
        select_primary: bool = True,
    ) -> dict[str, torch.Tensor]:
        """Run inference on a single ``.h5`` file or a directory of them.

        Args:
            input_path: Path to a ``.h5`` file or a directory of them.
            include_begin: Override ``config.include_begin``.
            nlf_dir: NLF body H5 companion — either:

                * **A file** (e.g. ``/data/BL5_nlf.h5``): used directly, regardless
                  of what the WiLoR file is named.  Most convenient for single-file
                  calls.
                * **A directory**: each WiLoR file is matched against an NLF file
                  in that directory.  Exact filename is tried first; if not found,
                  known extractor suffixes (``_wilor``, ``_hands``, …) are stripped
                  from the WiLoR stem and common NLF suffixes (``_nlf``, ``_body``,
                  ``_smpl``, …) are appended until a match is found.

                When a match is found, per-person hand assignment is performed.
                Single-person videos (or ``select_primary=True``) keep the bare
                stem key; multi-person videos produce
                ``{stem}__person_0``, ``{stem}__person_1``, … with IDs assigned
                left-to-right.
            select_primary: When multiple persons are detected, return only the
                signer closest to the frame centre as a single-person result
                (default ``True``).  Pass ``False`` to get one output tensor
                per person.

        Returns:
            ``{video_name: (num_frames,) BIO tensor}``.
        """
        input_path = Path(input_path)
        nlf_hint = Path(nlf_dir) if nlf_dir is not None else None

        if input_path.is_file():
            files = [input_path]
        elif input_path.is_dir():
            files = sorted(input_path.glob("*.h5"))
        else:
            raise FileNotFoundError(f"Input path not found: {input_path}")

        predictions: dict[str, torch.Tensor] = {}
        for f in files:
            nlf_path = _resolve_nlf_path(f, nlf_hint) if nlf_hint is not None else None
            if nlf_path is not None:
                from vlt.segmentation.h5_loader import h5_to_features_multi_person

                per_person = h5_to_features_multi_person(f, nlf_path, select_primary=select_primary)
                for suffix, features in per_person.items():
                    key = f.stem + suffix
                    if self.config.verbose:
                        label = suffix or " (single person)"
                        logger.info("Segmenting %s%s (%d frames)", f.stem, label, features.shape[0])
                    predictions[key] = self.predict(features, include_begin=include_begin)
            elif self.input_spec.source_format == "wilor":
                # No NLF companion, but a WiLoR file may itself carry a
                # ``person_id`` dataset (patched by tracking.write_person_ids);
                # split per person when present, else a single {"": tensor}.
                from vlt.segmentation.h5_loader import h5_to_features_multi_person_wilor

                per_person = h5_to_features_multi_person_wilor(f, select_primary=select_primary)
                for suffix, features in per_person.items():
                    key = f.stem + suffix
                    if self.config.verbose:
                        label = suffix or " (single person)"
                        logger.info("Segmenting %s%s (%d frames)", f.stem, label, features.shape[0])
                    predictions[key] = self.predict(features, include_begin=include_begin)
            else:
                features = self.load_features(f)
                if self.config.verbose:
                    logger.info("Segmenting %s (%d frames)", f.stem, features.shape[0])
                predictions[f.stem] = self.predict(features, include_begin=include_begin)
        return predictions
