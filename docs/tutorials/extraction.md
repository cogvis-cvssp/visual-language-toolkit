# Pose Extraction Tutorial

This tutorial covers extracting pose data from sign language videos using SLTK's extraction module.

## Overview

SLTK provides wrappers for multiple pose estimation models:

- **MediaPipe**: Fast 2D/3D body, hand, and face landmarks
- **WiLoR**: High-quality 3D hand mesh with MANO parameters
- **NLF**: Full-body SMPL-X parameters

## Prerequisites

```bash
# Install SLTK with extraction support
pip install sltk[extraction]

# For GPU acceleration
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
```

## MediaPipe Extraction

MediaPipe provides fast, lightweight pose estimation suitable for most use cases.

### Basic Usage

```python
from sltk.extraction import MediaPipeExtractor

# Initialize extractor
extractor = MediaPipeExtractor()
extractor.load_model()

# Extract from video
result = extractor.extract_from_video("video.mp4")

# Check results
if result.success:
    print(f"Extracted {result.poses.num_frames} frames")
    print(f"Body keypoints: {result.body_poses.num_keypoints}")
    print(f"Hand keypoints: {result.hand_poses.num_keypoints}")

    # Save to H5 file
    result.poses.save("video_mediapipe.h5")
else:
    print(f"Extraction failed: {result.errors}")

# Always cleanup
extractor.close()
```

**Expected output:**
```
Extracted 150 frames
Body keypoints: 33
Hand keypoints: 42
```

!!! info "Processing time"
    MediaPipe typically processes 25-30 fps on CPU, 60-100 fps on GPU.

### Configuration Options

```python
from sltk.extraction import MediaPipeExtractor, MediaPipeConfig

config = MediaPipeConfig(
    # Detection thresholds (0.0 - 1.0)
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5,

    # Components to extract
    extract_pose=True,      # 33 body keypoints
    extract_hands=True,     # 21 keypoints per hand
    extract_face=False,     # 468 face landmarks (slow)

    # Processing
    device="cuda:0",        # "cuda:0" or "cpu"
    batch_size=32,

    # Output
    compress=True,          # LZ4 compression
)

extractor = MediaPipeExtractor(config)
```

### Accessing Results

```python
# Full holistic poses
poses = result.poses          # PoseSequence (T, 543, 3)

# Body only
body = result.body_poses      # PoseSequence (T, 33, 3)

# Hands only
hands = result.hand_poses     # PoseSequence (T, 42, 3)

# Access raw numpy arrays
body_data = body.data         # numpy array
confidence = body.confidence  # detection confidence per keypoint
```

## WiLoR Extraction

WiLoR provides high-quality 3D hand reconstruction with MANO mesh parameters.

### Basic Usage

```python
from sltk.extraction import WiLoRExtractor

extractor = WiLoRExtractor()
extractor.load_model()

result = extractor.extract_from_video("video.mp4")

# Access MANO parameters
if result.success:
    poses = result.poses              # 3D keypoints (T, 42, 3)
    mano_params = result.mano_params  # MANO parameters dict

    result.save("video_wilor.h5")
```

### Configuration

```python
from sltk.extraction import WiLoRExtractor, WiLoRConfig

config = WiLoRConfig(
    # Model paths (optional, uses defaults)
    checkpoint_path="/path/to/wilor_checkpoint.pth",
    detector_path="/path/to/hand_detector.pt",

    # Processing
    device="cuda:0",
    batch_size=16,

    # Output options
    save_mano=True,         # Save MANO parameters
    save_keypoints=True,    # Save 3D keypoints
    compress=True,
)

extractor = WiLoRExtractor(config)
```

### Output Format

WiLoR uses sparse frame indexing for efficiency:

```python
import h5py

with h5py.File("video_wilor.h5", "r") as f:
    # Frame index: sparse indexing for variable detections
    frame_idx = f["frame_idx"][:]  # (frame_num, start_idx, count)

    # 3D keypoints
    kpts_3d = f["kpts_3d"][:]      # (num_detections, 21, 3)

    # Hand side
    right = f["right"][:]          # True for right hand

    # MANO parameters (if saved)
    if "mano" in f:
        hand_pose = f["mano/hand_pose"][:]
        betas = f["mano/betas"][:]
```

## Batch Processing

Process multiple videos efficiently:

```python
from pathlib import Path
from sltk.extraction import MediaPipeExtractor

extractor = MediaPipeExtractor()
extractor.load_model()

video_dir = Path("videos/")
output_dir = Path("poses/")
output_dir.mkdir(exist_ok=True)

results = extractor.process_batch(
    video_paths=list(video_dir.glob("*.mp4")),
    output_dir=output_dir,
    skip_existing=True,       # Don't re-extract existing files
    show_progress=True,       # Progress bar
)

# Summary
for path, result in results.items():
    if result.success:
        print(f"✓ {path.name}: {result.poses.num_frames} frames")
    else:
        print(f"✗ {path.name}: {result.errors}")

extractor.close()
```

**Expected output:**
```
Processing videos: 100%|██████████| 25/25 [01:42<00:00,  4.10s/it]
✓ video_001.mp4: 156 frames
✓ video_002.mp4: 243 frames
✓ video_003.mp4: 89 frames
✗ video_004.mp4: ['No face detected in any frame']
...
```

## Multi-Extractor Pipeline

Combine multiple extractors for comprehensive pose data:

```python
from sltk.extraction import MediaPipeExtractor, WiLoRExtractor
import torch

def extract_full_pipeline(video_path, output_dir):
    """Extract poses using both MediaPipe and WiLoR."""
    output_dir = Path(output_dir)
    video_stem = Path(video_path).stem

    # MediaPipe for body poses
    mp_extractor = MediaPipeExtractor()
    mp_extractor.load_model()

    mp_result = mp_extractor.extract_from_video(video_path)
    if mp_result.success:
        mp_result.poses.save(output_dir / f"{video_stem}_mediapipe.h5")
    mp_extractor.close()

    # Clear GPU memory
    torch.cuda.empty_cache()

    # WiLoR for detailed hand mesh
    wilor_extractor = WiLoRExtractor()
    wilor_extractor.load_model()

    wilor_result = wilor_extractor.extract_from_video(video_path)
    if wilor_result.success:
        wilor_result.save(output_dir / f"{video_stem}_wilor.h5")
    wilor_extractor.close()

    return mp_result.success and wilor_result.success

# Usage
success = extract_full_pipeline("video.mp4", "output/")
```

## Error Handling

```python
from sltk.extraction import MediaPipeExtractor

extractor = MediaPipeExtractor()
extractor.load_model()

try:
    result = extractor.extract_from_video("video.mp4")

    if result.success:
        result.poses.save("output.h5")
    else:
        for error in result.errors:
            print(f"Error: {error}")

except FileNotFoundError:
    print("Video file not found")
except RuntimeError as e:
    print(f"Extraction failed: {e}")
finally:
    extractor.close()
```

## GPU Memory Management

For large videos or limited GPU memory:

```python
import torch
from sltk.extraction import WiLoRExtractor, WiLoRConfig

# Use smaller batch size
config = WiLoRConfig(
    device="cuda:0",
    batch_size=8,  # Smaller batch for memory efficiency
)

extractor = WiLoRExtractor(config)
extractor.load_model()

for video_path in video_paths:
    result = extractor.extract_from_video(video_path)
    result.save(output_path)

    # Clear cache between videos
    torch.cuda.empty_cache()

extractor.close()
```

## Next Steps

After extracting poses:

1. **Normalize poses**: See [Processing Tutorial](processing.md)
2. **Compute features**: Extract angle and HaMeR features
3. **Segment video**: Use automatic sign boundary detection
