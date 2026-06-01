"""Base classes for non-manual-signal (NMS) detection backends.

Mirrors the pose-extraction pattern: a config dataclass + an abstract base class.
An NMS detector reads a face-parameter H5 (TEASER FLAME, optionally NLF eye pose)
and emits blink + non-manual-signal events. NMS is numpy/scipy-only (no torch).

The per-*signal* detectors (blink, nod, mouth, gaze, …) have their own registry
in :mod:`sltk.nms.detectors.registry`; this module is the higher-level *backend*
layer (which model/pipeline produces the events).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:  # pragma: no cover - typing only
    from sltk.nms.models import BlinkEvent, NMSEvent, TrackingQuality


@dataclass
class NMSConfig:
    """Configuration for an NMS detector (consolidates the former ``detect_nms`` args).

    Attributes:
        person: Person group in the HDF5 file.
        detectors: Detector names to run, or ``None`` for blink-only. ``{"all"}``
            expands to every signal detector (plus blinks). Valid names:
            blink, nod, shake, tilt, mouth, eyebrow, gaze, squint, lips.
        no_adaptive: Disable adaptive thresholds.
        no_gaze: Skip eye-gaze detection (which needs NLF eye pose).
        smpl_path: Explicit NLF/SMPL H5 path for gaze.
        smpl_root: Root directory to search for the NLF/SMPL file.
        video_path: Source video path (for ELAN export metadata).
        prominence: Blink-peak prominence for the eyelid signal (``None`` = auto).
        sigma: Gaussian smoothing sigma applied to the eyelid signal.
        min_distance: Minimum frames between successive blink peaks.
        min_width: Minimum blink width in frames.
        max_width: Maximum blink width in frames.
        min_score: Minimum per-frame validity score to use a frame.
        min_segment: Minimum length (frames) of a valid run to keep.
        yaw_limit: Maximum head yaw (radians) for a frame to count as valid.
        thresholds: Per-detector threshold overrides (keys from ``THRESHOLD_DEFAULTS``).
    """

    person: str = "0"
    detectors: Iterable[str] | None = None
    no_adaptive: bool = False
    no_gaze: bool = False
    smpl_path: str | None = None
    smpl_root: str | None = None
    video_path: str | None = None
    # Blink params
    prominence: float | None = None
    sigma: float = 1.5
    min_distance: int = 5
    min_width: int = 1
    max_width: int = 18
    min_score: float = 0.50
    min_segment: int = 2
    yaw_limit: float = 0.8
    # Threshold overrides
    thresholds: dict[str, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.detectors is not None:
            from sltk.nms.constants import ALL_DETECTORS

            # Materialize once and store back. A generator passed as `detectors`
            # would otherwise be exhausted by this validation, leaving detect()
            # with an empty iterable and silently disabling NMS detection.
            self.detectors = set(self.detectors)
            valid = ALL_DETECTORS | {"blink", "all"}
            unknown = self.detectors - valid
            if unknown:
                raise ValueError(
                    f"Unknown detector name(s): {', '.join(sorted(unknown))}. "
                    f"Valid names: {', '.join(sorted(valid))}"
                )


@dataclass
class DetectionResult:
    """Result of an NMS detector run.

    Tuple-unpackable for convenience: ``blinks, events, quality = result``.
    """

    blinks: list[BlinkEvent]
    nms_events: list[NMSEvent]
    quality: TrackingQuality

    def __iter__(self) -> Iterator:
        return iter((self.blinks, self.nms_events, self.quality))


class BaseNMSDetector(ABC):
    """Abstract base class for non-manual-signal detection backends."""

    def __init__(self, config: NMSConfig | None = None):
        self.config = config or NMSConfig()

    @property
    @abstractmethod
    def name(self) -> str:
        """Canonical backend name (the value the registry/CLI accept)."""

    @abstractmethod
    def detect(self, h5_path: str | Path) -> DetectionResult:
        """Run detection on a face-parameter H5 and return a :class:`DetectionResult`."""

    @abstractmethod
    def export(
        self,
        result: DetectionResult,
        h5_path: str | Path,
        *,
        output_dir: str | None = None,
        formats: list[str] | None = None,
        participant_id: str | None = None,
        media_path: str = "",
    ) -> dict[str, str]:
        """Export a :class:`DetectionResult` to ELAN / CSV / JSON. Returns format -> path."""
