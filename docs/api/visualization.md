# Visualization Module

Skeleton and mesh overlay rendering for sign language video.

## Overview

The `vlt.visualization` package renders pose data back onto video frames as
skeleton overlays or 3D mesh projections.

| Function | Description |
|----------|-------------|
| `generate_overlay_video` | Full video overlay pipeline (video + H5 → overlay MP4) |
| `render_frame` / `render_frames` | Draw 2D skeleton(s) on frame(s) |
| `render_mesh_frame` / `render_composite_mesh_frame` | Draw 3D mesh projection(s) |
| `draw_mediapipe_skeleton` / `draw_wilor_hands` / `draw_nlf_body` / `draw_teaser_face` | Extractor-specific 2D skeletons |
| `render_mano_hands` / `render_smplx_body` / `render_flame_face` | 3D meshes (require pyrender) |

```python
from vlt.visualization import generate_overlay_video

generate_overlay_video(
    video_path="video.mp4",
    h5_path="video_wilor.h5",
    output_path="video_overlay.mp4",
    viz_type="wilor",  # "mediapipe", "wilor", "nlf", "teaser", "rtmpose"
)
```

**Supported `viz_type` values:** `mediapipe` (33-joint body + hands + face),
`wilor` (21-joint hand skeletons), `nlf` (55-joint SMPL-X body), `teaser` (FLAME
face landmarks), `rtmpose` (133 COCO-WholeBody keypoints). Use `parse_viz_spec`
to combine them (e.g. `"wilor+teaser"`).

!!! note "Optional Dependencies"
    3D mesh rendering requires `pyrender` and `trimesh`. Install with
    `pip install "visual-language-toolkit[mesh-viz]==1.0.0b1"` and check `has_mesh_deps()`.

```bash
# CLI
vlt visualize video.mp4 --poses video_wilor.h5 --type wilor -o overlay.mp4
vlt visualize video.mp4 --poses video_wilor.h5 video_teaser.h5 --type wilor+teaser -o overlay.mp4
```

---

## Overlay Pipeline

::: vlt.visualization.pipeline
    options:
      members:
        - generate_overlay_video

---

## Frame Rendering

::: vlt.visualization.frames
    options:
      members:
        - render_frame
        - render_frames
        - render_mesh_frame
        - render_composite_mesh_frame
        - parse_viz_spec

---

## 2D Skeletons

::: vlt.visualization.skeleton
    options:
      members:
        - draw_mediapipe_skeleton
        - draw_wilor_hands
        - draw_nlf_body
        - draw_teaser_face
        - draw_teaser_landmarks

---

## 3D Meshes

::: vlt.visualization.mesh
    options:
      members:
        - has_mesh_deps
        - render_mano_hands
        - render_smplx_body
        - render_flame_face
