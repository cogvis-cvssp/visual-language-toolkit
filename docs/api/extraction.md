# Extraction Module

Pose extraction from video using various models.

## Overview

VLTK provides wrappers for multiple pose estimation models:

| Extractor | Output | GPU Required | Description |
|-----------|--------|--------------|-------------|
| `MediaPipeExtractor` | 2D/3D landmarks | Optional | Body, hands, and face |
| `WiLoRExtractor` | 3D hand mesh | Yes | MANO parameters |
| `NLFExtractor` | 3D body mesh | Yes | SMPL-X parameters |
| `PoseUplifter` | 3D from 2D | Optional | Depth estimation |

---

## MediaPipe Extractor

Extract 2D/3D landmarks for body, hands, and face.

### Configuration

```python
from vltk.extraction import MediaPipeExtractor, MediaPipeConfig

config = MediaPipeConfig(
    # Detection thresholds
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5,

    # Components to extract
    extract_pose=True,      # 33 body keypoints
    extract_hands=True,     # 21 keypoints per hand
    extract_face=False,     # 468 face landmarks

    # Processing options
    device="cuda:0",        # or "cpu"
    batch_size=32,
)

extractor = MediaPipeExtractor(config)
```

### Basic Usage

```python
from vltk.extraction import MediaPipeExtractor

# Initialize
extractor = MediaPipeExtractor()
extractor.load_model()

# Extract from video
result = extractor.extract_from_video("video.mp4")

# Access results
poses = result.poses        # PoseSequence
body = result.body_poses    # Body keypoints only
hands = result.hand_poses   # Hand keypoints only

# Check status
if result.success:
    poses.save("output.h5")
else:
    print(result.errors)

# Cleanup
extractor.close()
```

### Batch Processing

```python
# Process multiple videos
video_paths = list(Path("videos/").glob("*.mp4"))

results = extractor.process_batch(
    video_paths,
    output_dir="poses/",
    skip_existing=True,
    show_progress=True,
)

for path, result in zip(video_paths, results):
    if result.success:
        print(f"{path.name}: {result.poses.num_frames} frames")
```

---

## WiLoR Extractor

Extract 3D hand mesh with MANO parameters.

### Configuration

```python
from vltk.extraction import WiLoRExtractor, WiLoRConfig

config = WiLoRConfig(
    # Model paths
    checkpoint_path="/path/to/wilor_checkpoint.pth",
    detector_path="/path/to/hand_detector.pt",

    # Processing options
    device="cuda:0",
    batch_size=16,

    # Output options
    save_mano=True,         # Save MANO parameters
    save_keypoints=True,    # Save 3D keypoints
)

extractor = WiLoRExtractor(config)
```

### Usage

```python
from vltk.extraction import WiLoRExtractor

extractor = WiLoRExtractor()
extractor.load_model()

result = extractor.extract_from_video("video.mp4")

# Access hand data
poses = result.poses              # (T, 42, 3) - both hands
mano_params = result.mano_params  # MANO parameters if saved

# Save in H5 format with sparse indexing
result.save("output_wilor.h5")
```

### Output Format

WiLoR saves data with sparse frame indexing for efficiency:

```python
import h5py

with h5py.File("output_wilor.h5", "r") as f:
    # Frame index: (frame_num, start_idx, count)
    frame_idx = f["frame_idx"][:]

    # 3D keypoints: (num_detections, 21, 3)
    kpts_3d = f["kpts_3d"][:]

    # Hand side: True for right hand
    right = f["right"][:]

    # MANO parameters (if saved)
    if "mano" in f:
        hand_pose = f["mano/hand_pose"][:]
        betas = f["mano/betas"][:]
```

---

## NLF Extractor

Extract full-body SMPL-X parameters using Neural Lifting Fields.

### Configuration

```python
from vltk.extraction import NLFExtractor, NLFConfig

config = NLFConfig(
    model_path="/path/to/nlf_model.torchscript",
    smplx_path="/path/to/SMPLX_NEUTRAL.npz",
    device="cuda:0",
    batch_size=8,
)

extractor = NLFExtractor(config)
```

### Usage

```python
from vltk.extraction import NLFExtractor

extractor = NLFExtractor()
extractor.load_model()

result = extractor.extract_from_video("video.mp4")

# Access SMPL-X data
poses = result.poses               # 3D keypoints
smplx_params = result.smplx_params # Full SMPL-X parameters

# Get specific body parts
body_pose = smplx_params["body_pose"]
hand_pose = smplx_params["hand_pose"]
expression = smplx_params["expression"]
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
from vltk.extraction import PoseUplifter, UpliftConfig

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
from vltk.extraction import MediaPipeExtractor, WiLoRExtractor

# Initialize extractors
mp_extractor = MediaPipeExtractor()
wilor_extractor = WiLoRExtractor()

mp_extractor.load_model()
wilor_extractor.load_model()

# Process video
video_path = "input.mp4"

# Extract MediaPipe poses
mp_result = mp_extractor.extract_from_video(video_path)

# Extract WiLoR hands
wilor_result = wilor_extractor.extract_from_video(video_path)

# Save both
mp_result.poses.save("video_mediapipe.h5")
wilor_result.save("video_wilor.h5")

# Cleanup
mp_extractor.close()
wilor_extractor.close()
```

### Error Handling

```python
from vltk.extraction import MediaPipeExtractor

extractor = MediaPipeExtractor()
extractor.load_model()

try:
    result = extractor.extract_from_video("video.mp4")

    if result.success:
        result.poses.save("output.h5")
    else:
        for error in result.errors:
            print(f"Error: {error}")

except Exception as e:
    print(f"Extraction failed: {e}")

finally:
    extractor.close()
```

### GPU Memory Management

```python
import torch
from vltk.extraction import WiLoRExtractor

# Clear GPU memory before extraction
torch.cuda.empty_cache()

extractor = WiLoRExtractor()
extractor.load_model()

# Process videos one at a time
for video_path in video_paths:
    result = extractor.extract_from_video(video_path)
    result.save(output_path)

    # Clear cache between videos
    torch.cuda.empty_cache()

extractor.close()
```
