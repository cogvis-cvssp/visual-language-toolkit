"""Sign language video segmentation.

Backends turn per-frame features into per-frame **BIO** labels (``OUT=0``,
``IN=1``, ``BEGIN=2``); the model-agnostic downstream layer converts those into
segments / ELAN / JSON. The default ``"transformer"`` backend is a two-stream
Transformer encoder over 192-dim WiLoR hand features.

Example:
    from sltk.segmentation import get_segmenter, save_predictions, OutputFormat

    seg = get_segmenter("transformer")          # cached; loads the model once
    predictions = seg.run_h5("features.h5")     # {name: BIO tensor}
    save_predictions(predictions, "out.eaf", OutputFormat.ELAN, fps=25.0)

Add a new segmenter via ``register_segmenter`` + a ``BaseSegmenter`` subclass
(see ``docs/extending.md``).
"""

# Torch-free eager imports (base + registry + cache do not import torch).
from sltk.segmentation.base import BaseSegmenter, InputSpec, SegmenterConfig
from sltk.segmentation.cache import get_segmenter, reset_segmenters
from sltk.segmentation.registry import (
    SEGMENTERS,
    get_segmenter_class,
    list_segmenters,
    register_segmenter,
)
from sltk.segmentation.segments_json import VideoSegments, read_segments_json


def __getattr__(name):
    """Lazily import torch-dependent symbols so ``import sltk`` stays torch-free."""
    if name in ("TransformerSegmenter", "TransformerSegmenterConfig"):
        from sltk.segmentation.transformer_segmenter import (
            TransformerSegmenter,
            TransformerSegmenterConfig,
        )

        return locals()[name]

    if name in ("OutputFormat", "save_predictions"):
        from sltk.segmentation.output import OutputFormat, save_predictions

        return locals()[name]

    if name in ("label_fixes", "extract_segments", "merge_begin_tags"):
        from sltk.segmentation.postprocess import (
            extract_segments,
            label_fixes,
            merge_begin_tags,
        )

        return locals()[name]

    if name in (
        "h5_to_features",
        "load_h5_directory",
        "h5_to_features_multi_person",
        "h5_to_features_multi_person_wilor",
    ):
        from sltk.segmentation.h5_loader import (
            h5_to_features,
            h5_to_features_multi_person,
            h5_to_features_multi_person_wilor,
            load_h5_directory,
        )

        return locals()[name]

    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    # Base classes + registry
    "BaseSegmenter",
    "SegmenterConfig",
    "InputSpec",
    "register_segmenter",
    "get_segmenter_class",
    "list_segmenters",
    "SEGMENTERS",
    "get_segmenter",
    "reset_segmenters",
    # Default backend
    "TransformerSegmenter",
    "TransformerSegmenterConfig",
    # Model-agnostic downstream layer
    "OutputFormat",
    "save_predictions",
    "read_segments_json",
    "VideoSegments",
    "label_fixes",
    "extract_segments",
    "merge_begin_tags",
    "h5_to_features",
    "h5_to_features_multi_person",
    "h5_to_features_multi_person_wilor",
    "load_h5_directory",
]
