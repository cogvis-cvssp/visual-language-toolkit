"""Index Proposal Network (IPN): classify sign segments as index or lexical.

Given one gloss-level sign segment as 3D pose (SMPL-X body + WiLoR hands), the
Index Proposal Network decides whether it is an **index** (pointing) sign or a
**lexical** sign. Ported from the standalone ``ipn`` package with the public
API (``IndexDetector``, ``IndexPrediction``, ``INDEX``, ``LEXICAL``,
``IndexProposalNetwork``, ``IPNConfig``, ``preprocess_segment``) unchanged.

Two released models, selected by ``language``: ``"bsl"`` (British Sign
Language, the B model) and ``"dgs"`` (German Sign Language, the M model). Each
transfers poorly to the other language.

Example:
    from sltk.indexing import get_index_detector

    detector = get_index_detector(language="bsl")   # cached; loads the model once
    pred = detector.predict(body, right, left)       # one segment
    pred.label, pred.probability                     # ("index", 0.97)

    # Straight from SLTK per-video H5 files:
    preds = detector.predict_segments("video_nlf.h5", "video_wilor.h5",
                                       segments=[(10, 34), (40, 58)])

Add a new backend via ``register_index_detector`` + the ``BaseIndexDetector``
contract (see ``docs/extending.md``).
"""

# Torch-free eager imports (base + registry + cache do not import torch).
from sltk.indexing.base import BaseIndexDetector, IndexDetectorConfig
from sltk.indexing.cache import get_index_detector, reset_index_detectors
from sltk.indexing.registry import (
    INDEX_DETECTORS,
    get_index_detector_class,
    list_index_detectors,
    register_index_detector,
)


def __getattr__(name):
    """Lazily import torch-dependent symbols so ``import sltk`` stays torch-free."""
    if name in ("IndexDetector", "IndexPrediction", "INDEX", "LEXICAL"):
        from sltk.indexing.detector import INDEX, LEXICAL, IndexDetector, IndexPrediction

        return locals()[name]

    if name in ("IndexProposalNetwork", "IPNConfig"):
        from sltk.indexing.model import IndexProposalNetwork, IPNConfig

        return locals()[name]

    if name == "preprocess_segment":
        from sltk.indexing.preprocessing import preprocess_segment

        return preprocess_segment

    if name in ("VideoPoses", "load_segment", "resolve_segment_frames", "frames_from_seconds"):
        from sltk.indexing.h5_loader import (
            VideoPoses,
            frames_from_seconds,
            load_segment,
            resolve_segment_frames,
        )

        return locals()[name]

    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    # Base classes + registry
    "BaseIndexDetector",
    "IndexDetectorConfig",
    "register_index_detector",
    "get_index_detector_class",
    "list_index_detectors",
    "INDEX_DETECTORS",
    "get_index_detector",
    "reset_index_detectors",
    # Default ("ipn") backend, ported from the original package
    "IndexDetector",
    "IndexPrediction",
    "INDEX",
    "LEXICAL",
    "IndexProposalNetwork",
    "IPNConfig",
    "preprocess_segment",
    # H5 adapter
    "VideoPoses",
    "load_segment",
    "resolve_segment_frames",
    "frames_from_seconds",
]
