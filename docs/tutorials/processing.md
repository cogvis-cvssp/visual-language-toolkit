# Processing Tutorial

This tutorial covers pose normalization and feature extraction for sign language analysis.

## Overview

Processing typically involves:

1. **Normalization**: Center and scale poses for consistency
2. **Resampling**: Adjust frame rate or fixed length
3. **Smoothing**: Reduce noise in pose data
4. **Feature Extraction**: Compute angles and model-compatible features

## Pose Normalization

### Center on Body Part

```python
from vltk.processing import shoulder_center, hip_center, wrist_center
from vltk.io import load_poses_h5

# Load poses
poses = load_poses_h5("video_mediapipe.h5")

# Center on mid-shoulder point
centered = shoulder_center(poses)

# Alternative centering points
centered = hip_center(poses)        # Center on hips
centered = wrist_center(poses)      # Center on wrist (for hands)
```

### Scale Normalization

```python
from vltk.processing import scale_to_unit_torso, scale_to_unit_shoulders

# Scale so torso length = 1
scaled = scale_to_unit_torso(poses)

# Or scale so shoulder width = 1
scaled = scale_to_unit_shoulders(poses)

# For hand poses
from vltk.processing import scale_to_unit_palm
hand_scaled = scale_to_unit_palm(hand_poses)
```

### Full Normalization

```python
from vltk.processing import normalize_poses

# Apply multiple normalizations
normalized = normalize_poses(
    poses,
    center="shoulder",      # "shoulder", "hip", "nose"
    scale="unit_torso",     # "unit_torso", "unit_arm", None
    align_facing=True,      # Rotate to face camera
)
```

### Face Direction Alignment

```python
from vltk.processing import align_facing_direction

# Rotate all frames to face forward
aligned = align_facing_direction(poses)
```

## Resampling

### Change Frame Rate

```python
from vltk.io import load_poses_h5

poses = load_poses_h5("video.h5")  # 30 FPS
print(f"Original: {poses.num_frames} frames at {poses.fps} FPS")

# Resample to 25 FPS
resampled = poses.resample(target_fps=25.0)
print(f"Resampled: {resampled.num_frames} frames at {resampled.fps} FPS")
```

### Fixed Length

```python
# Resample to exactly 64 frames (for model input)
fixed = poses.resample(num_frames=64)
print(f"Fixed length: {fixed.num_frames} frames")
```

### Interpolation Methods

```python
# Linear interpolation (default)
resampled = poses.resample(target_fps=25.0, method="linear")

# Cubic interpolation (smoother)
resampled = poses.resample(target_fps=25.0, method="cubic")
```

## Smoothing

### Gaussian Smoothing

```python
from vltk.io import load_poses_h5

poses = load_poses_h5("noisy_poses.h5")

# Apply Gaussian smoothing
smoothed = poses.smooth(method="gaussian", sigma=1.0)
```

### Moving Average

```python
# Moving average smoothing
smoothed = poses.smooth(method="moving_average", window_size=5)
```

### Savitzky-Golay Filter

```python
# Savitzky-Golay filter (preserves peaks)
smoothed = poses.smooth(method="savgol", window_size=7, order=3)
```

## Motion Features

### Velocity

```python
from vltk.processing import compute_velocity

# Compute frame-to-frame velocity
velocity = compute_velocity(poses)
print(f"Velocity shape: {velocity.shape}")  # (T-1, num_keypoints, 3)
```

### Acceleration

```python
from vltk.processing import compute_acceleration

acceleration = compute_acceleration(poses)
print(f"Acceleration shape: {acceleration.shape}")  # (T-2, num_keypoints, 3)
```

## Feature Extraction

### Joint Angles

Extract angles between joints:

```python
from vltk.processing import compute_body_angles, compute_hand_angles

# Body angles (22 angles)
body_angles = compute_body_angles(body_poses)
print(f"Body angles: {body_angles.shape}")  # (T, 22)

# Hand angles (41 angles per hand)
hand_angles = compute_hand_angles(hand_poses)
print(f"Hand angles: {hand_angles.shape}")  # (T, 41)
```

### Combined Angle Features

```python
from vltk.processing import compute_angle_features
import numpy as np

# Full angle feature vector
angle_features = compute_angle_features(
    body_poses,
    right_hand_poses,
    left_hand_poses,
)
print(f"Angle features: {angle_features.shape}")  # (T, 104)
```

### HaMeR Features

Extract HaMeR-compatible features for segmentation:

```python
from vltk.processing import compute_hamer_features

# Requires WiLoR poses
hamer_features = compute_hamer_features(wilor_poses)
print(f"HaMeR features: {hamer_features.shape}")  # (T, 288)
```

### Saving Features

```python
from vltk.processing import save_features

save_features(
    angle_features=angle_features,
    hamer_features=hamer_features,
    angles_path="features/angles/video.pt",
    hamer_path="features/hamer/video.lzma",
)
```

### Loading Features

```python
from vltk.processing import load_features_from_h5

# Load features computed from H5 files
angle_features, hamer_features = load_features_from_h5(
    mediapipe_path="poses/video_mediapipe.h5",
    wilor_path="poses/video_wilor.h5",
)
```

## Complete Processing Pipeline

```python
from vltk.io import load_poses_h5
from vltk.processing import (
    normalize_poses,
    compute_angle_features,
    compute_hamer_features,
    save_features,
)
from pathlib import Path

def process_video_features(
    mediapipe_path: str,
    wilor_path: str,
    output_dir: str,
    target_fps: float = 25.0,
):
    """Full feature extraction pipeline."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = Path(mediapipe_path).stem.replace("_mediapipe", "")

    # Load poses
    mp_poses = load_poses_h5(mediapipe_path)
    wilor_poses = load_poses_h5(wilor_path)

    # Normalize
    mp_poses = normalize_poses(
        mp_poses,
        center="shoulder",
        scale="unit_torso",
    )

    # Resample to consistent frame rate
    if mp_poses.fps != target_fps:
        mp_poses = mp_poses.resample(target_fps=target_fps)

    # Smooth to reduce noise
    mp_poses = mp_poses.smooth(method="gaussian", sigma=0.5)

    # Extract features
    angle_features = compute_angle_features(
        mp_poses.body_poses,
        mp_poses.right_hand_poses,
        mp_poses.left_hand_poses,
    )

    hamer_features = compute_hamer_features(wilor_poses)

    # Save
    save_features(
        angle_features=angle_features,
        hamer_features=hamer_features,
        angles_path=output_dir / "angles" / f"{stem}.pt",
        hamer_path=output_dir / "hamer" / f"{stem}.lzma",
    )

    return angle_features, hamer_features

# Usage
angle_feat, hamer_feat = process_video_features(
    "poses/video_mediapipe.h5",
    "poses/video_wilor.h5",
    "features/",
)
```

## Training Data Preparation

```python
from vltk.io import load_poses_h5
from vltk.processing import normalize_poses
import numpy as np

def prepare_training_sample(poses, target_frames=64):
    """Prepare a single sample for model training."""
    # Normalize
    poses = normalize_poses(
        poses,
        center="shoulder",
        scale="unit_torso",
    )

    # Smooth
    poses = poses.smooth(method="gaussian", sigma=0.5)

    # Fixed length
    poses = poses.resample(num_frames=target_frames)

    # Flatten for model input
    features = poses.data.reshape(target_frames, -1)

    return features.astype(np.float32)

# Batch preparation
def prepare_dataset(pose_files, target_frames=64):
    """Prepare entire dataset."""
    samples = []

    for pose_file in pose_files:
        poses = load_poses_h5(pose_file)
        features = prepare_training_sample(poses, target_frames)
        samples.append(features)

    return np.stack(samples)  # (N, T, D)
```

## Next Steps

After processing:

1. **Automatic segmentation**: Use features for sign boundary detection
2. **Similarity search**: Compute embeddings for retrieval
3. **Model training**: Use normalized features for classification
