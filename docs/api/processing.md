# Processing Module

Pose normalization and feature extraction.

## Normalization

Normalize poses for model training or comparison.

### Available Methods

| Method | Description |
|--------|-------------|
| `shoulder_centered` | Center on mid-shoulder point |
| `hip_centered` | Center on hip point |
| `nose_centered` | Center on nose/head |
| `unit_torso` | Scale to unit torso length |
| `unit_arm` | Scale to unit arm length |
| `facing_camera` | Rotate to face camera |

### Basic Usage

```python
from sltk.processing import normalize

# Normalize with defaults
normalized = normalize(poses)

# Specify method
normalized = normalize(
    poses,
    method="shoulder_centered",
    scale="unit_torso",
)

# Multiple normalizations
normalized = normalize(
    poses,
    method="shoulder_centered",
    scale="unit_torso",
    align_facing=True,
)
```

### Resampling

```python
from sltk.processing import resample

# Change frame rate
poses_30fps = resample(poses, target_fps=30.0)

# Change number of frames (fixed length)
poses_fixed = resample(poses, num_frames=64)

# Interpolation methods
poses_cubic = resample(poses, target_fps=30.0, method="cubic")
```

### Smoothing

```python
from sltk.processing import smooth_poses

# Gaussian smoothing
smoothed = smooth_poses(poses, method="gaussian", sigma=1.0)

# Moving average
smoothed = smooth_poses(poses, method="moving_average", window_size=5)

# Savitzky-Golay filter
smoothed = smooth_poses(poses, method="savgol", window_size=7, order=3)
```

---

## Feature Extraction

Extract features from poses for machine learning.

### Angle Features

Extract joint angles from poses:

```python
from sltk.processing import compute_joint_angles, compute_hand_angles

# Body joint angles
body_angles = compute_joint_angles(body_poses)
print(f"Shape: {body_angles.shape}")  # (T, num_angles)

# Hand joint angles
hand_angles = compute_hand_angles(hand_poses)

# Combine features
import numpy as np
features = np.concatenate([body_angles, hand_angles], axis=1)
```

### HaMeR Features

Extract HaMeR-compatible features:

```python
from sltk.processing import compute_hamer_features

features = compute_hamer_features(poses)
print(f"Shape: {features.shape}")  # (T, 288)
```

### Combined Features

```python
from sltk.processing import compute_features, save_features

# Compute all features
angle_features, hamer_features = compute_features(
    body_poses=body_poses,
    hand_poses=hand_poses,
)

# Save to files
save_features(
    angle_features,
    hamer_features,
    angles_path="angles.pt",
    hamer_path="hamer.lzma",
)
```

### Loading Features

```python
from sltk.processing import load_features_from_h5

# Load from H5 file
features = load_features_from_h5(
    "features.h5",
    feature_keys=["angles", "hamer"],
)

angles = features["angles"]
hamer = features["hamer"]
```

---

## Pose Transformations

### Rotation

```python
from sltk.processing import rotate_poses

# Rotate around Y axis (vertical)
rotated = rotate_poses(poses, angle=45, axis="y")

# Rotate to face direction
rotated = rotate_poses(poses, target_direction=[0, 0, 1])
```

### Mirroring

```python
from sltk.processing import mirror_poses

# Horizontal flip (swap left/right)
mirrored = mirror_poses(poses, axis="x")
```

### Alignment

```python
from sltk.processing import align_poses

# Align to reference pose
aligned = align_poses(poses, reference=reference_poses[0])

# Procrustes alignment
aligned = align_poses(poses, reference=reference, method="procrustes")
```

---

## Common Patterns

### Training Data Preprocessing

```python
from sltk.processing import normalize, resample, smooth_poses
from sltk.data import PoseSequence

def preprocess_for_training(poses: PoseSequence) -> PoseSequence:
    """Standard preprocessing pipeline."""
    # 1. Smooth to reduce noise
    poses = smooth_poses(poses, method="gaussian", sigma=0.5)

    # 2. Normalize position and scale
    poses = normalize(
        poses,
        method="shoulder_centered",
        scale="unit_torso",
    )

    # 3. Resample to fixed length
    poses = resample(poses, num_frames=64)

    return poses

# Apply to dataset
processed = [preprocess_for_training(sample.poses) for sample in dataset]
```

### Feature Pipeline

```python
from sltk.processing import (
    normalize,
    compute_joint_angles,
    compute_hand_angles,
)
import numpy as np

def extract_training_features(body_poses, hand_poses):
    """Extract features for classifier training."""
    # Normalize
    body_norm = normalize(body_poses, method="shoulder_centered")
    hand_norm = normalize(hand_poses, method="wrist_centered")

    # Extract angles
    body_angles = compute_joint_angles(body_norm)
    hand_angles = compute_hand_angles(hand_norm)

    # Flatten and concatenate
    features = np.concatenate([
        body_angles.reshape(-1),
        hand_angles.reshape(-1),
    ])

    return features
```

### Batch Processing

```python
from sltk.processing import normalize, resample
from pathlib import Path

def process_directory(input_dir, output_dir, target_fps=25.0):
    """Process all pose files in directory."""
    input_dir = Path(input_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(exist_ok=True)

    for h5_file in input_dir.glob("*.h5"):
        poses = PoseSequence.load(h5_file, fps=25.0, format="mediapipe")

        # Process
        poses = normalize(poses, method="shoulder_centered")
        poses = resample(poses, target_fps=target_fps)

        # Save
        output_file = output_dir / h5_file.name
        poses.save(output_file)

        print(f"Processed: {h5_file.name}")
```
