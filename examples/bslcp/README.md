# BSLCP Demo Sample

This directory contains sample pose features from the BSLCP (British Sign Language Corpus Project) dataset for demonstration purposes.

## Contents

```
features/
  smpl/
    L3n_nlf.h5    # SMPL-X body pose (NLF extractor)
  wilor/
    L3n_wilor.h5  # MANO hand pose (WiLoR extractor)
```

## Sample Details

- **Sample ID**: L3n
- **Frames**: ~2000
- **SMPL features**: Full body pose (55 joints) with 3D coordinates
- **WiLoR features**: Hand pose (MANO parameters) for both hands

## Usage

### Load with VLTK

```python
from vltk.data.formats import load_poses

# Load SMPL body poses
body_poses = load_poses(
    "examples/bslcp/features/smpl/L3n_nlf.h5",
    format="smplx",
    fps=25
)
print(f"Body: {body_poses.shape}")  # (T, 55, 3)

# Load WiLoR hand poses
hand_poses = load_poses(
    "examples/bslcp/features/wilor/L3n_wilor.h5",
    format="wilor",
    fps=25
)
print(f"Hands: {hand_poses.shape}")
```

### View in Frontend

1. Start the dev server: `./scripts/run_dev.sh`
2. Open http://localhost:5173
3. Navigate to Viewer
4. Select the sample file to visualize

## License

This sample is derived from the BSLCP dataset. Please refer to the original dataset license for usage terms.
