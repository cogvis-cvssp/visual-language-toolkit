# Cropping Module

GPU-accelerated region-of-interest cropping for sign language video.

## Overview

The `sltk.cropping` package provides batched, GPU-accelerated functions for extracting image sub-regions defined by landmarks or bounding boxes. It is designed to be used both by the extraction pipeline and standalone by data-loading pipelines.

| Function | Description | Input |
|----------|-------------|-------|
| `crop_roi_batched` | Generic ROI crop from bounding boxes | `(B, C, H, W)` images + `(B, 4)` bboxes |
| `landmarks_to_bboxes` | Convert landmarks to axis-aligned bounding boxes | `(B, N, 2)` landmarks |
| `crop_lips_from_landmarks` | Crop lip regions from face landmarks | `(B, C, H, W)` images + `(B, 468, 2)` face landmarks |
| `crop_lips_from_video` | Detect faces and crop lips from a video file | Video path |
| `extract_lip_landmarks` | Index lip landmarks from full face mesh | `(B, 468, 2)` face landmarks |

!!! tip "No extraction pipeline needed"
    `crop_lips_from_video` is self-contained — it uses MediaPipe FaceLandmarker internally and does not require any extraction pipeline setup. Data loaders can call it directly.

---

## Generic ROI Cropping

### `crop_roi_batched`

Extracts axis-aligned rectangular regions from images using `F.affine_grid` / `F.grid_sample` for efficient batched bilinear interpolation.

```python
from sltk.cropping import crop_roi_batched

import torch

images = torch.rand(8, 3, 480, 640)  # (B, C, H, W)
bboxes = torch.tensor([
    [100, 100, 200, 200],
    [50, 50, 300, 300],
    # ... one per image
], dtype=torch.float32)

crops = crop_roi_batched(images, bboxes, output_size=96, padding_scale=1.5)
# crops: (8, 3, 96, 96)
```

**Parameters:**

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `images` | `Tensor (B, C, H, W)` | — | Input images (float32) |
| `bboxes` | `Tensor (B, 4)` | — | `[x_min, y_min, x_max, y_max]` in pixels |
| `output_size` | `int` | `96` | Square output crop side length |
| `padding_scale` | `float` | `1.5` | Expansion factor around the bounding box centre (1.0 = tight crop) |

**Returns:** `Tensor (B, C, output_size, output_size)`

### `landmarks_to_bboxes`

Compute axis-aligned bounding boxes from any subset of landmarks.

```python
from sltk.cropping import landmarks_to_bboxes

# Any (B, N, 2) landmarks — lip, hand, eye, etc.
bboxes = landmarks_to_bboxes(landmarks)
# bboxes: (B, 4) as [x_min, y_min, x_max, y_max]
```

---

## Lip Cropping

### From Pre-Computed Landmarks

Use `crop_lips_from_landmarks` when you already have face mesh landmarks (e.g., from a shared detector or stored in a dataset).

```python
from sltk.cropping import crop_lips_from_landmarks, LipCropConfig

config = LipCropConfig(
    output_size=96,       # 96x96 is standard for lip reading models
    padding_scale=1.5,    # 50% padding around lip bounding box
)

# face_landmarks: (B, 468, 2) pixel coordinates from MediaPipe Face Mesh
crops = crop_lips_from_landmarks(images, face_landmarks, config=config)
# crops: (B, 3, 96, 96)
```

### From Video (Standalone)

Use `crop_lips_from_video` for self-contained lip cropping without any pipeline setup. It internally runs MediaPipe FaceLandmarker to detect faces.

```python
from sltk.cropping import crop_lips_from_video

crops, frame_indices, bboxes = crop_lips_from_video(
    "recording.mp4",
    output_size=96,
    padding_scale=1.5,
    batch_size=32,
    device="cuda:0",  # or "cpu"
)

print(f"Detected lips in {len(frame_indices)} of N frames")
print(f"Crop shape: {crops.shape}")  # (T_detected, 3, 96, 96)
print(f"Bboxes: {bboxes.shape}")     # (T_detected, 4)
```

**Parameters:**

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `video_path` | `str \| Path` | — | Path to video file |
| `output_size` | `int` | `96` | Square crop side length |
| `padding_scale` | `float` | `1.5` | Bbox expansion factor |
| `batch_size` | `int` | `32` | Frames per processing batch |
| `device` | `str` | `"cpu"` | Torch device |

**Returns:** `(crops, frame_indices, bboxes)` — numpy arrays.

### Lip Landmark Constants

The module exposes MediaPipe Face Mesh landmark indices for the lip region:

```python
from sltk.cropping import ALL_LIP_INDICES, OUTER_LIP_INDICES, INNER_LIP_INDICES

print(f"Total lip landmarks: {len(ALL_LIP_INDICES)}")   # 40
print(f"Outer contour: {len(OUTER_LIP_INDICES)}")       # 20
print(f"Inner contour: {len(INNER_LIP_INDICES)}")       # 20
```

### `extract_lip_landmarks`

Extract the lip subset from full face landmarks:

```python
from sltk.cropping import extract_lip_landmarks

lip_lm = extract_lip_landmarks(face_landmarks)  # (B, 40, 2)

# Or use only outer lip contour:
from sltk.cropping import OUTER_LIP_INDICES
outer_lm = extract_lip_landmarks(face_landmarks, indices=OUTER_LIP_INDICES)
```

---

## Configuration

### `LipCropConfig`

```python
from sltk.cropping import LipCropConfig

config = LipCropConfig(
    output_size=96,       # Default: 96 (standard for LRW/LRS2/LRS3)
    padding_scale=1.5,    # Default: 1.5
)
```

---

## Integration Examples

### With a PyTorch DataLoader

```python
from torch.utils.data import Dataset
from sltk.cropping import crop_lips_from_video

class LipReadingDataset(Dataset):
    def __init__(self, video_paths):
        self.videos = video_paths
        self._cache = {}

    def __getitem__(self, idx):
        if idx not in self._cache:
            crops, indices, _ = crop_lips_from_video(
                self.videos[idx], output_size=96, device="cpu"
            )
            self._cache[idx] = crops
        return self._cache[idx]
```

### With the Extraction Pipeline

```python
import torch
from sltk.cropping import crop_lips_from_landmarks, LipCropConfig
from sltk.extraction import read_video_frames

# If you have face landmarks from another source:
frames = read_video_frames("video.mp4")
images = torch.from_numpy(frames).permute(0, 3, 1, 2).float()

# face_landmarks obtained from your detector
config = LipCropConfig(output_size=128, padding_scale=1.3)
lip_crops = crop_lips_from_landmarks(images, face_landmarks, config=config)
```

### Generic ROI for Other Body Parts

The `crop_roi_batched` function works with any bounding boxes — not just lips:

```python
from sltk.cropping import crop_roi_batched, landmarks_to_bboxes

# Crop eye regions using custom landmark indices
EYE_INDICES = [33, 133, 160, 159, 158, 144, 145, 153]  # example
eye_lm = face_landmarks[:, EYE_INDICES, :]
eye_bboxes = landmarks_to_bboxes(eye_lm)
eye_crops = crop_roi_batched(images, eye_bboxes, output_size=64, padding_scale=2.0)
```
