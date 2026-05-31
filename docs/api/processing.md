# Processing Module

Pose normalization and feature extraction.

## Overview

`sltk.processing` provides position/scale normalization, velocity/acceleration
derivatives, and angle/HaMeR feature computation for `PoseSequence` data.

```python
from sltk.processing import normalize_poses, compute_velocity

normalized = normalize_poses(poses, method="shoulder_centered", scale="unit_torso")
velocity = compute_velocity(normalized)
```

`sltk.normalize(...)` is a convenience wrapper around `normalize_poses`.

---

## Normalization

Center, scale, and align poses, and compute temporal derivatives.

::: sltk.processing.normalization
    options:
      members:
        - normalize_poses
        - shoulder_center
        - hip_center
        - face_center
        - wrist_center
        - scale_to_unit_torso
        - scale_to_unit_shoulders
        - scale_to_unit_palm
        - align_facing_direction
        - compute_velocity
        - compute_acceleration

---

## Feature Extraction

Compute joint-angle and HaMeR-style features used by the segmenter, and
load/save feature files.

::: sltk.processing.features
    options:
      members:
        - compute_angle_features
        - compute_body_angles
        - compute_body_angles_from_smplx
        - compute_hand_angles
        - compute_hamer_features
        - load_features_from_h5
        - load_features_from_nlf_wilor
        - save_features
