# Visualization Module

Skeleton and mesh overlay rendering for sign language video.

## Overview

The `sltk.visualization` package renders pose data back onto video frames as skeleton overlays or 3D mesh projections.

| Function | Description |
|----------|-------------|
| `generate_overlay_video` | Full video overlay pipeline (video + H5 → overlay MP4) |
| `render_frame` | Draw 2D skeleton on a single frame |
| `render_frames` | Batch render skeletons on multiple frames |
| `render_mesh_frame` | Draw 3D mesh projection on a frame |
| `render_composite_mesh_frame` | Multi-mesh composite (hands + face + body) |
| `draw_mediapipe_skeleton` | MediaPipe 33-joint body skeleton |
| `draw_wilor_hands` | WiLoR 21-joint hand skeletons |
| `draw_nlf_body` | NLF SMPL-X 55-joint body skeleton |
| `draw_teaser_face` | TEASER FLAME face outline |
| `render_mano_hands` | 3D MANO hand mesh (requires pyrender) |
| `render_smplx_body` | 3D SMPL-X body mesh (requires pyrender) |
| `render_flame_face` | 3D FLAME face mesh (requires pyrender) |

---

## Quick Start

### Video Overlay Pipeline

Generate a complete overlay video from pose H5 data:

```python
from sltk.visualization import generate_overlay_video
from pathlib import Path

output = generate_overlay_video(
    video_path=Path("video.mp4"),
    h5_path=Path("video_wilor.h5"),
    output_path=Path("video_overlay.mp4"),
    viz_type="wilor",  # "mediapipe", "wilor", "nlf", "teaser", "rtmpose"
)
```

**Supported `viz_type` values:**

| Type | Source H5 | Overlay |
|------|-----------|---------|
| `"mediapipe"` | MediaPipe H5 | 33-joint body + hands + face |
| `"wilor"` | WiLoR H5 | 21-joint hand skeletons (both hands) |
| `"nlf"` | NLF H5 | 55-joint SMPL-X body |
| `"teaser"` | TEASER H5 | FLAME face landmarks |
| `"rtmpose"` | RTMPose H5 | 133 COCO-WholeBody keypoints |

---

## 2D Skeleton Drawing

### Single Frame

```python
import cv2
from sltk.visualization import render_frame

frame = cv2.imread("frame.jpg")
# keypoints: (N, 2) or (N, 3) — x, y[, confidence]
annotated = render_frame(frame, keypoints, format="mediapipe")
```

### Batch Rendering

```python
from sltk.visualization import render_frames

# frames: list of (H, W, 3) BGR arrays
# all_keypoints: list of (N, 2/3) arrays
annotated_frames = render_frames(frames, all_keypoints, format="wilor")
```

### Extractor-Specific Drawing

```python
from sltk.visualization import (
    draw_mediapipe_skeleton,
    draw_wilor_hands,
    draw_nlf_body,
    draw_teaser_face,
)

# Each takes a frame (H, W, 3) and keypoints, draws in-place
draw_mediapipe_skeleton(frame, body_landmarks)
draw_wilor_hands(frame, hand_keypoints, is_right=True)
draw_nlf_body(frame, smplx_joints)
draw_teaser_face(frame, flame_landmarks)
```

---

## 3D Mesh Rendering

!!! note "Optional Dependencies"
    3D mesh rendering requires `pyrender` and `trimesh`. Install with:
    ```bash
    pip install "signlangtk[mesh-viz]"
    ```

### Check Availability

```python
from sltk.visualization import has_mesh_deps

if has_mesh_deps():
    print("Mesh rendering available")
```

### Individual Mesh Types

```python
from sltk.visualization import render_mano_hands, render_smplx_body, render_flame_face

# MANO hand mesh
hand_overlay = render_mano_hands(
    frame, mano_params,
    camera_params=cam, is_right=True,
)

# SMPL-X body mesh
body_overlay = render_smplx_body(
    frame, smplx_params, camera_params=cam,
)

# FLAME face mesh
face_overlay = render_flame_face(
    frame, flame_params, camera_params=cam,
)
```

### Composite Multi-Mesh

Render hands, face, and body meshes together:

```python
from sltk.visualization import render_composite_mesh_frame

composite = render_composite_mesh_frame(
    frame,
    wilor_h5="video_wilor.h5",
    teaser_h5="video_teaser.h5",
    nlf_h5="video_nlf.h5",
    frame_idx=100,
)
```

---

## Visualization Specs

Parse visualization specification strings:

```python
from sltk.visualization import parse_viz_spec

spec = parse_viz_spec("wilor+teaser")
# Returns list of viz types to composite
```

---

## CLI

```bash
# Generate overlay video
sltk visualize video.mp4 --poses video_wilor.h5 --type wilor -o overlay.mp4

# Composite overlay (hands + face)
sltk visualize video.mp4 --poses video_wilor.h5 video_teaser.h5 \
    --type wilor+teaser -o overlay.mp4
```
