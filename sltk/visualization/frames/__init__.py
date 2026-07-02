"""Frame-level visualization: render skeleton overlays on individual video frames.

Supports single-frame PNG output and frame-range batch rendering.
Uses the same skeleton drawing functions as the video overlay pipeline.

This package splits the original single ``frames`` module into three rendering
subsystems, while keeping every previously importable name available directly
from ``sltk.visualization.frames``:

* :mod:`~sltk.visualization.frames.overlay` — 2D skeleton overlays.
* :mod:`~sltk.visualization.frames.mesh3d` — 3D mesh reconstruction + composite.
* :mod:`~sltk.visualization.frames.avatars` — stitched 3D avatar rendering.
* :mod:`~sltk.visualization.frames._common` — shared helpers.
"""

from __future__ import annotations

# Module-level names that the legacy single-file module exposed via ``dir()``.
# Re-exported so the public surface remains a superset of the original.
import logging  # noqa: F401
import os  # noqa: F401
from pathlib import Path  # noqa: F401

import numpy as np  # noqa: F401

from sltk.visualization.frames._common import (
    _read_exact_frame,
    _umeyama_align,
    logger,
    parse_viz_spec,
)
from sltk.visualization.frames.avatars import (
    _EHM_MODEL_CACHE,
    _assemble_ehm_mesh,
    _build_flame_at_origin,
    _build_mano_hands_local,
    _build_smplx_at_origin,
    _get_ehm_model,
    _read_nlf_frame_for_ehm,
    _read_teaser_frame_for_ehm,
    _read_wilor_frame_for_ehm,
    render_composite_aligned_frame,
    render_composite_aligned_frame_ehm,
    render_stitched_avatar,
    render_stitched_avatar_ehm,
)
from sltk.visualization.frames.mesh3d import (
    _FLAME_PROCESSOR_CACHE,
    _MANO_MODEL_CACHE,
    _SMPLX_MASKED_FACES_CACHE,
    _SMPLX_MODEL_CACHE,
    _VALID_MODES,
    _compute_box_size,
    _get_flame_processor,
    _get_mano_model,
    _get_smplx_masked_faces,
    _get_smplx_model,
    _reconstruct_smplx_for_frame,
    _reconstruct_teaser_for_frame,
    _reconstruct_wilor_for_frame,
    render_composite_mesh_frame,
    render_mesh_frame,
)
from sltk.visualization.frames.overlay import (
    _draw_detections,
    _get_detections_for_frame,
    _get_mediapipe_frame,
    _get_nlf_frame,
    _get_rtmpose_frame,
    _get_teaser_frame,
    _get_wilor_frame,
    _resolve_flat_range,
    _resolve_sparse_range,
    render_frame,
    render_frames,
)

# ``hdf5plugin`` was imported (and exposed) at module level in the legacy file
# purely to register its HDF5 filters. ``_common`` performs that registration;
# re-bind the name here so it stays part of the public surface when available.
try:
    import hdf5plugin  # noqa: F401
except ImportError:
    pass

__all__ = [
    "_FLAME_PROCESSOR_CACHE",
    "_MANO_MODEL_CACHE",
    "_SMPLX_MASKED_FACES_CACHE",
    "_SMPLX_MODEL_CACHE",
    "_VALID_MODES",
    "_build_flame_at_origin",
    "_build_mano_hands_local",
    "_build_smplx_at_origin",
    "_compute_box_size",
    "_draw_detections",
    "_get_detections_for_frame",
    "_get_flame_processor",
    "_get_mano_model",
    "_get_mediapipe_frame",
    "_get_nlf_frame",
    "_get_rtmpose_frame",
    "_get_smplx_masked_faces",
    "_get_smplx_model",
    "_get_teaser_frame",
    "_get_wilor_frame",
    "_read_exact_frame",
    "_reconstruct_smplx_for_frame",
    "_reconstruct_teaser_for_frame",
    "_reconstruct_wilor_for_frame",
    "_resolve_flat_range",
    "_resolve_sparse_range",
    "_umeyama_align",
    "logger",
    "parse_viz_spec",
    "render_composite_aligned_frame",
    "render_composite_aligned_frame_ehm",
    "render_composite_mesh_frame",
    "render_frame",
    "render_frames",
    "render_mesh_frame",
    "render_stitched_avatar",
    "render_stitched_avatar_ehm",
]
