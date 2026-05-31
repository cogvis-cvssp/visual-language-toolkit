# Cropping Module

GPU-accelerated region-of-interest cropping for sign language video.

## Overview

The `sltk.cropping` package provides batched, GPU-accelerated functions for
extracting image sub-regions defined by landmarks or bounding boxes. It is
designed to be used both by the extraction pipeline and standalone by
data-loading pipelines.

| Function | Description | Input |
|----------|-------------|-------|
| `crop_roi_batched` | Generic ROI crop from bounding boxes | `(B, C, H, W)` images + `(B, 4)` bboxes |
| `landmarks_to_bboxes` | Convert landmarks to axis-aligned bounding boxes | `(B, N, 2)` landmarks |
| `crop_lips_from_landmarks` | Crop lip regions from face landmarks | `(B, C, H, W)` images + `(B, 468, 2)` face landmarks |
| `crop_lips_from_video` | Detect faces and crop lips from a video file | Video path |
| `extract_lip_landmarks` | Index lip landmarks from full face mesh | `(B, 468, 2)` face landmarks |

!!! tip "No extraction pipeline needed"
    `crop_lips_from_video` is self-contained — it uses MediaPipe FaceLandmarker
    internally and does not require any extraction pipeline setup. Data loaders
    can call it directly.

```python
from sltk.cropping import crop_lips_from_video

crops, frame_indices, bboxes = crop_lips_from_video(
    "recording.mp4", output_size=96, padding_scale=1.5, device="cuda:0",
)
print(crops.shape)  # (T_detected, 3, 96, 96)
```

The `crop_roi_batched` / `landmarks_to_bboxes` functions work with any landmark
subset (eyes, hands, …), not just lips. Lip landmark indices are exposed as
`ALL_LIP_INDICES`, `OUTER_LIP_INDICES`, and `INNER_LIP_INDICES`.

---

## API Reference

### Generic ROI cropping

::: sltk.cropping.roi
    options:
      members:
        - crop_roi_batched
        - landmarks_to_bboxes

### Lip cropping

::: sltk.cropping.lips
    options:
      members:
        - LipCropConfig
        - crop_lips_from_landmarks
        - crop_lips_from_video
        - extract_lip_landmarks
