# Feature Processing

This tutorial covers computing pose features from H5 files and normalizing pose data for analysis and model input.

## Feature Representations

SLTK computes several feature representations from extracted pose data:

| Feature | Dims | Input | Used By |
|---------|------|-------|---------|
| WiLoR segmenter features | 192 | WiLoR H5 | Transformer segmenter |
| Angle features | 104 | Body + hand poses | General analysis |
| HaMeR features | 288 | WiLoR MANO params | Hand representation |
| Body angles from SMPLX | 22 | NLF H5 | Body analysis |
| EHM whole-body joints | (T, J, 3) | NLF + WiLoR + TEASER H5s | Unified body analysis |
| SignRep embeddings | 768 | Raw video | Spotting, similarity |

## WiLoR Segmenter Features (192-dim)

The segmenter's input features are computed from WiLoR MANO rotation matrices, converted to axis-angle and concatenated for both hands.

```python
from sltk.segmentation.h5_loader import h5_to_features

features = h5_to_features("video_wilor.h5")
print(f"Shape: {features.shape}")  # (T, 192)
# = 2 hands x 16 joints x 6 axis-angle params
```

This is what you pass to `runner.predict()` for segmentation.

## Angle Features (104-dim)

Body joint angles (22) + hand Euler angles from MANO rotations (41 per hand):

```python
from sltk.processing.features import compute_angle_features

angles = compute_angle_features(
    body_poses,            # (T, 33, 3) from MediaPipe or NLF
    right_hand_poses,      # (T, 21, 3)
    left_hand_poses,       # (T, 21, 3)
    mano_right=mano_right, # optional: MANO params dict
    mano_left=mano_left,   # optional: MANO params dict
)
print(f"Angle features: {angles.shape}")  # (T, 104)
```

## Body Angles from SMPL-X (22-dim)

If you only have NLF SMPL-X data:

```python
from sltk.processing.features import compute_body_angles_from_smplx

body_angles = compute_body_angles_from_smplx(smplx_joints)  # (T, 55, 3) → (T, 22)
```

## HaMeR Features (288-dim)

Flattened MANO rotation matrices for hand representation. Takes the raw MANO arrays from the WiLoR H5 file:

```python
from sltk.processing.features import compute_hamer_features

# Each hand needs global_orient (T, 1, 3, 3) and hand_pose (T, 15, 3, 3)
hamer = compute_hamer_features(
    mano_global_orient_right,
    mano_hand_pose_right,
    mano_global_orient_left,
    mano_hand_pose_left,
)
print(f"HaMeR features: {hamer.shape}")  # (T, 288)
# = 2 x (135 hand_pose + 9 global_orient)
```

## EHM Whole-Body Keypoints

`get_ehm_keypoints` runs the EHM forward pass in-memory from pre-extracted H5
files and returns a dense `(T, J, 3)` joint array — no separate EHM H5 file is
needed. NLF is required; WiLoR and TEASER are optional.

```python
from sltk.processing.features import get_ehm_keypoints

joints, fps = get_ehm_keypoints(
    nlf_h5="video_nlf.h5",
    wilor_h5="video_wilor.h5",   # optional — uses SMPL-X hands when absent
    teaser_h5="video_teaser.h5", # optional — uses SMPL-X head when absent
)
print(f"Joints: {joints.shape}")  # (T, J, 3) — J determined by SMPL-X assets
```

**Joint layout** (`joints[t]` is `(J, 3)` float32 in NLF camera space, metres):

| Slice | Content |
|-------|---------|
| `joints[:, :55]` | SMPL-X body joints — same layout as NLF `joints3d` |
| `joints[:, 55:]` | MediaPipe face landmarks + extra SMPL-X joints |

The first 55 joints always align with NLF, so they can feed
`compute_body_angles_from_smplx` directly:

```python
from sltk.processing.features import compute_body_angles_from_smplx

smplx_joints = joints[:, :55, :]               # (T, 55, 3)
body_angles = compute_body_angles_from_smplx(smplx_joints)  # (T, 22)
```

> **Requirements** — EHM needs SMPL-X, FLAME, and MANO asset directories.
> Set `SLTK_SMPLX_ASSETS_DIR`, `SLTK_FLAME_ASSETS_DIR`, and `SLTK_MANO_DIR`
> (or place the assets in the default weight cache). GPU is used automatically
> when available.

## Loading Combined Features from H5

Load and compute features directly from H5 file pairs:

```python
from sltk.processing.features import load_features_from_h5

# From MediaPipe body + WiLoR hands
angles, hamer = load_features_from_h5("video_mediapipe.h5", "video_wilor.h5")
# angles: (T, 104), hamer: (T, 288)
```

```python
from sltk.processing.features import load_features_from_nlf_wilor

# From NLF body + WiLoR hands
angles, hamer = load_features_from_nlf_wilor("video_nlf.h5", "video_wilor.h5")
```

## Saving Features

```python
from sltk.processing.features import save_features

save_features(
    angle_features=angles,
    hamer_features=hamer,
    angles_path="features/angles/video.pt",
    hamer_path="features/hamer/video.lzma",
)
# Supports .pt (PyTorch), .npy (NumPy), and .lzma formats
```

## Pose Normalization

### Full Normalization

```python
from sltk.processing.normalization import normalize_poses

normalized = normalize_poses(
    poses,
    method="shoulder_centered",  # or "hip_centered", "face_centered", "wrist_centered"
    scale="unit_torso",          # or "unit_shoulders", "unit_palm", "none"
    align_facing=True,
)
```

### Individual Operations

```python
from sltk.processing.normalization import (
    scale_to_unit_torso,
    scale_to_unit_shoulders,
    scale_to_unit_palm,
    align_facing_direction,
    compute_velocity,
    compute_acceleration,
)
```

Note: The individual scaling/centering functions take raw `np.ndarray` data and a `keypoint_indices` dict. For most use cases, use `normalize_poses()` which handles this automatically from the `PoseSequence` format.

## Motion Features

```python
from sltk.processing.normalization import compute_velocity, compute_acceleration

velocity = compute_velocity(poses)         # PoseSequence → (T-1, N, C)
acceleration = compute_acceleration(poses) # PoseSequence → (T-2, N, C)
```

## Next Steps

- [Segment signs](segmentation.md) using the 192-dim WiLoR features
- [Spot glosses](similarity.md) using SignRep 768-dim embeddings
- [Build a full pipeline](full_pipeline.md) from extraction to ELAN
