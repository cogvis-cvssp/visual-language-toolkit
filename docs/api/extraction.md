# Extraction Module

Pose extraction from video using various models.

## Overview

SLTK provides wrappers for multiple pose estimation models:

| Extractor | Output | GPU Required | Description |
|-----------|--------|--------------|-------------|
| `MediaPipeExtractor` | 2D/3D landmarks | No (CPU) | Body, hands, and face |
| `WiLoRExtractor` | 3D hand mesh | Yes | MANO parameters |
| `NLFExtractor` | 3D body mesh | Yes | SMPL-X parameters |
| `TeaserExtractor` | 3D face params | Yes | FLAME parameters |
| `RTMPoseExtractor` | 2D/3D keypoints | Yes | 133 COCO-WholeBody keypoints |
| `PoseUplifter` | 3D from 2D | Optional | Depth estimation |

!!! tip "Tutorial"
    For a step-by-step guide with full examples, see the [Extraction Tutorial](../tutorials/extraction.md).

---

## MediaPipe Extractor

Extract 2D/3D landmarks for body, hands, and face. CPU-only — no GPU required.

### Configuration

```python
from sltk.extraction import MediaPipeExtractor, MediaPipeConfig

config = MediaPipeConfig(
    # Components to extract
    enable_body=True,               # 33 body keypoints
    enable_hands=True,              # 21 keypoints per hand
    enable_face=False,              # 468 face landmarks (large output)

    # Model complexity: 0=lite, 1=full, 2=heavy
    model_complexity=1,

    # Detection thresholds
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5,

    # Temporal tracking
    static_image_mode=False,        # False = use tracking between frames
    use_video_mode=True,            # Use MediaPipe VIDEO running mode
)

extractor = MediaPipeExtractor(config)
```

### Usage

```python
from sltk.extraction import MediaPipeExtractor

with MediaPipeExtractor() as extractor:
    extractor.load_model()

    # Pass output_path to save results as H5 (no file is written without it)
    result = extractor.extract_from_video("video.mp4", "output_mediapipe.h5")

    if result.success:
        print(f"{result.num_frames} frames, {result.num_detections} detections")
    else:
        print(result.errors)
```

### Batch Processing

```python
from pathlib import Path

with MediaPipeExtractor() as extractor:
    extractor.load_model()

    results = extractor.process_batch(
        list(Path("videos/").glob("*.mp4")),
        output_dir="poses/",
        skip_existing=True,
        show_progress=True,
    )
```

---

## WiLoR Extractor

Extract 3D hand mesh with MANO parameters.

### Configuration

```python
from sltk.extraction import WiLoRExtractor, WiLoRConfig

config = WiLoRConfig(
    # Model paths (auto-resolved from HF Hub if None)
    checkpoint_path=None,
    detector_path=None,

    # Processing options
    device="cuda:0",
    img_batch_size=128,         # frames per GPU batch (~8 GB VRAM on 24 GB GPU)
    det_batch_size=256,         # detections per batch
    rescale_factor=2.0,         # hand bbox enlarged by 2x before cropping
    detection_confidence=0.3,   # min confidence for hand detection
    use_compile=False,          # opt-in torch.compile (~20% faster after ~60s warmup)
    use_amp=True,               # mixed precision
)

extractor = WiLoRExtractor(config)
```

### Usage

```python
from sltk.extraction import WiLoRExtractor

with WiLoRExtractor() as extractor:
    extractor.load_model()

    # Pass output_path to save results as H5 (no file is written without it)
    result = extractor.extract_from_video("video.mp4", "output_wilor.h5")

    poses = result.poses  # PoseSequence with shape (T, 42, 3) - both hands
```

### Output Format

WiLoR saves data with sparse frame indexing — each detection has an `img_idx` indicating which frame it belongs to:

```python
import h5py

with h5py.File("output_wilor.h5", "r") as f:
    # Per-detection frame index: which video frame each detection belongs to
    img_idx = f["img_idx"][:]         # (M,) int32

    # 3D keypoints: (num_detections, 21, 3)
    kpts_3d = f["kpts_3d"][:]

    # Hand side: True for right hand
    right = f["right"][:]

    # MANO parameters
    if "mano" in f:
        hand_pose = f["mano/hand_pose"][:]    # (M, 15, 3, 3)
        global_orient = f["mano/global_orient"][:]  # (M, 1, 3, 3)
        betas = f["mano/betas"][:]            # (M, 10)

    # Get detections for a specific frame
    frame = 100
    mask = img_idx == frame
    frame_kpts = kpts_3d[mask]        # (N_hands, 21, 3)
    frame_right = right[mask]         # which are right hands
```

---

## NLF Extractor

Extract full-body SMPL-X parameters using Neural Lifting Fields.

### Configuration

```python
from sltk.extraction import NLFExtractor, NLFConfig

config = NLFConfig(
    model_path=None,              # auto-resolved from HF Hub if None
    smplx_path=None,              # auto-resolved from HF Hub if None
    device="cuda:0",
    img_batch_size=64,            # frames per GPU batch
    detection_confidence=0.05,    # min confidence for person detection
    num_betas=10,                 # SMPL-X shape coefficients
    fov=60.0,                     # camera field of view in degrees
    use_amp=True,                 # mixed precision
)

extractor = NLFExtractor(config)
```

### Usage

```python
from sltk.extraction import NLFExtractor

with NLFExtractor() as extractor:
    extractor.load_model()

    # Pass output_path to save results as H5 (no file is written without it)
    result = extractor.extract_from_video("video.mp4", "output_nlf.h5")

    poses = result.poses  # PoseSequence with SMPL-X keypoints
```

---

## TEASER Extractor

Extract FLAME 3D face parameters — jaw pose, expression, shape, eyelid, and head pose — using MediaPipe face detection (full-range model) and a multi-branch MobileNetV3 encoder.

### Configuration

```python
from sltk.extraction import TeaserExtractor, TeaserConfig

config = TeaserConfig(
    # Model path (auto-resolved from HF Hub if None)
    checkpoint_path=None,

    # Processing options
    device="cuda:0",
    input_image_size=224,       # encoder input resolution (must be 224 for pretrained)
    crop_scale=1.4,             # face bbox enlarged by 1.4x to include hairline/chin
    img_batch_size=32,          # face crops per encoder batch (reduce for <8 GB VRAM)
    use_amp=True,               # mixed precision
)

extractor = TeaserExtractor(config)
```

### Usage

```python
from sltk.extraction import TeaserExtractor

with TeaserExtractor() as extractor:
    extractor.load_model()

    # Pass output_path to save results as H5 (no file is written without it)
    result = extractor.extract_from_video("video.mp4", "output_teaser.h5")

    poses = result.poses  # PoseSequence with shape (T, 361, 1) - FLAME params
```

### Output Format

TEASER saves FLAME parameters in H5:

```python
import h5py

with h5py.File("output_teaser.h5", "r") as f:
    # FLAME parameters per detection
    jaw_pose = f["flame/jaw_pose"][:]         # (N, 3)
    expression = f["flame/expression"][:]     # (N, 50)
    eyelid = f["flame/eyelid_params"][:]      # (N, 2)
    shape = f["flame/shape"][:]               # (N, 300)

    # Head pose and camera
    pose_params = f["pose_params"][:]         # (N, 3) axis-angle
    cam = f["cam"][:]                         # (N, 3)

    # Frame mapping
    frame_idx = f["frame_idx"][:]             # (T, 2) — [start_idx, count] per video frame
```

---

## RTMPose Extractor

Extract 133 COCO-WholeBody keypoints (17 body + 6 foot + 68 face + 42 hand) with optional multi-person tracking and filtering.

### Configuration

```python
from sltk.extraction import RTMPoseExtractor, RTMPoseConfig

config = RTMPoseConfig(
    # Model (auto-downloaded by openmim on first use)
    model_name="rtmw-x_8xb320-270e_cocktail14-384x288",

    device="cuda:0",
    kpt_thr=0.5,                    # keypoint confidence threshold
    bbox_thr=0.5,                   # person detection confidence
    filter=True,                    # enable person tracking / bad-detection removal
    img_batch_size=32,              # frames per decord read batch
    max_tracking_distance=150,      # max pixel distance for person correspondence
    kp_dtype_bits=16,               # 16 for float16, 32 for float32 storage
)

extractor = RTMPoseExtractor(config)
```

### Usage

```python
from sltk.extraction import RTMPoseExtractor

with RTMPoseExtractor() as extractor:
    extractor.load_model()

    # Pass output_path to save results as H5 (no file is written without it)
    result = extractor.extract_from_video("video.mp4", "output_rtmpose.h5")

    poses = result.poses  # PoseSequence with shape (T, 133, 3) - primary signer
```

### Output Format

RTMPose saves per-person keypoints in H5:

```python
import h5py

with h5py.File("output_rtmpose.h5", "r") as f:
    # Filtered mode (filter=True): dense arrays
    keypoints = f["keypoints"][:]       # (T, N_persons, 133, 3) - x, y, confidence
    bboxes = f["bboxes"][:]             # (T, N_persons, 2, 3)

    # Unfiltered mode (filter=False): per-person groups
    kp = f["person_0/keypoints"][:]     # (N_frames, 133, 3)
    sf = f["person_0/successful_frames"][:]  # frame indices with detections
```

---

## Pose Uplifter

Convert 2D poses to 3D using depth estimation.

### Methods

| Method | Description | Requirements |
|--------|-------------|--------------|
| `mlp` | MLP-based depth prediction | Trained model |
| `triangulation` | Multi-view triangulation | Multiple cameras |
| `ik` | Inverse kinematics | Skeleton definition |

### Usage

```python
from sltk.extraction import PoseUplifter, UpliftConfig

config = UpliftConfig(
    method="mlp",
    model_path="/path/to/depth_model.pt",
    skeleton="mediapipe",
)

uplifter = PoseUplifter(config)

# Uplift 2D poses to 3D
poses_2d = load_poses("mediapipe_2d.h5", format="mediapipe", fps=25.0)
poses_3d = uplifter.uplift_sequence(poses_2d)
```

---

## Common Patterns

### Pipeline with Multiple Extractors

```python
from sltk.extraction import WiLoRExtractor, TeaserExtractor, NLFExtractor

video = "input.mp4"

with WiLoRExtractor() as wilor:
    wilor.load_model()
    wilor.extract_from_video(video, "hands.h5")

with TeaserExtractor() as teaser:
    teaser.load_model()
    teaser.extract_from_video(video, "face.h5")

with NLFExtractor() as nlf:
    nlf.load_model()
    nlf.extract_from_video(video, "body.h5")
```

### Error Handling

```python
from sltk.extraction import WiLoRExtractor
from sltk.exceptions import ConfigurationError

try:
    with WiLoRExtractor() as extractor:
        extractor.load_model()
        result = extractor.extract_from_video("video.mp4", "output.h5")

        if not result.success:
            for error in result.errors:
                print(f"Error: {error}")

except ConfigurationError as e:
    print(f"Model weights not found: {e}")
except RuntimeError as e:
    print(f"GPU error (try reducing batch size): {e}")
```

### GPU Memory Management

```python
import torch
from sltk.extraction import WiLoRExtractor

with WiLoRExtractor() as extractor:
    extractor.load_model()

    for video_path in video_paths:
        result = extractor.extract_from_video(video_path, f"{video_path.stem}_wilor.h5")

        # Clear cache between videos
        torch.cuda.empty_cache()
```
