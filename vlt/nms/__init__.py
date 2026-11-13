"""Non-manual-signal (NMS) detection for sign language videos.

Backends detect blinks, head nods/shakes/tilts, mouthing, brow raises, gaze, and
squints from a TEASER FLAME H5 (optionally fused with NLF eye pose). The default
backend is ``"teaser"``.

Example:
    from vlt.nms import get_nms_detector, NMSConfig

    det = get_nms_detector("teaser", config=NMSConfig(detectors={"all"}))
    result = det.detect("clip_teaser.h5")
    blinks, events, quality = result            # DetectionResult is tuple-unpackable
    det.export(result, "clip_teaser.h5", output_dir="out/", formats=["elan"])
"""

# Light, torch-free eager imports.
from vlt.nms.base import BaseNMSDetector, DetectionResult, NMSConfig
from vlt.nms.cache import get_nms_detector, reset_nms_detectors
from vlt.nms.constants import ALL_DETECTORS, FPS, THRESHOLD_DEFAULTS
from vlt.nms.models import BlinkEvent, FrameState, NMSEvent, TrackingQuality
from vlt.nms.registry import (
    NMS_BACKENDS,
    get_nms_detector_class,
    list_nms_detectors,
    register_nms_detector,
)


def __getattr__(name):
    """Lazily import the concrete detector backend (pulls the detection pipeline)."""
    if name in ("NonManualSignalDetector", "TeaserNMSConfig"):
        from vlt.nms.teaser_detector import NonManualSignalDetector, TeaserNMSConfig

        return locals()[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    # Constants + models
    "FPS",
    "ALL_DETECTORS",
    "THRESHOLD_DEFAULTS",
    "TrackingQuality",
    "BlinkEvent",
    "FrameState",
    "NMSEvent",
    # Base + registry + cache
    "BaseNMSDetector",
    "NMSConfig",
    "DetectionResult",
    "register_nms_detector",
    "get_nms_detector_class",
    "list_nms_detectors",
    "NMS_BACKENDS",
    "get_nms_detector",
    "reset_nms_detectors",
    # Default backend
    "NonManualSignalDetector",
    "TeaserNMSConfig",
]
