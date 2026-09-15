"""Visualization module for overlay rendering on video frames."""

from sltk.visualization.frames import (
    parse_viz_spec,
    render_composite_mesh_frame,
    render_frame,
    render_frames,
    render_mesh_frame,
)
from sltk.visualization.mesh import (
    has_mesh_deps,
    make_offscreen_renderer,
    render_flame_face,
    render_mano_hands,
    render_smplx_body,
)
from sltk.visualization.pipeline import generate_overlay_video
from sltk.visualization.skeleton import (
    draw_mediapipe_skeleton,
    draw_nlf_body,
    draw_teaser_face,
    draw_teaser_landmarks,
    draw_wilor_hands,
)

__all__ = [
    "draw_mediapipe_skeleton",
    "draw_nlf_body",
    "draw_teaser_face",
    "draw_teaser_landmarks",
    "draw_wilor_hands",
    "generate_overlay_video",
    "has_mesh_deps",
    "make_offscreen_renderer",
    "parse_viz_spec",
    "render_composite_mesh_frame",
    "render_flame_face",
    "render_frame",
    "render_frames",
    "render_mano_hands",
    "render_mesh_frame",
    "render_smplx_body",
    "render_stitched_avatar_ehm",
    "render_composite_aligned_frame_ehm",
]
