# Extraction Module

Pose extraction from video using various models.

## Overview

VLT provides wrappers for multiple pose estimation models:

| Extractor | Output | GPU | Description |
|-----------|--------|--------------|-------------|
| `MediaPipeExtractor` | 2D/3D landmarks | No (CPU) | Body, hands, and face |
| `WiLoRExtractor` | 3D hand mesh | Recommended | MANO parameters |
| `NLFExtractor` | 3D body mesh | Recommended | SMPL-X parameters |
| `TeaserExtractor` | 3D face params | Recommended | FLAME parameters |
| `RTMPoseExtractor` | 133 whole-body kpts | Optional (ONNX) | Multi-person, COCO-WholeBody |
| `SMPLFXFitter` | Optimised SMPL-X | Yes | Multi-modal fusion post-processor |
| `PoseUplifter` | 3D from 2D | Optional | Depth estimation |

The registered, CLI-selectable backends are **`mediapipe`, `wilor`, `nlf`, and
`teaser`** (`list_extractors()`). `RTMPoseExtractor` and `SMPLFXFitter` ship
in-tree but are **not registered** — see the sections below.

!!! tip "Tutorial"
    For a step-by-step guide with full examples, see the [Extraction Tutorial](../tutorials/extraction.md).
    To add a new backend, see [Extending VLT](../extending.md).

All extractors subclass `PoseExtractor`, take a config that extends
`ExtractionConfig`, and return an `ExtractionResult`. Each is lazily imported, so
`from vlt.extraction import WiLoRExtractor` does not load torch until you use it.
Whatever backend you run, read its H5 back with the one canonical call,
[`load_detections`](io.md#unified-detection-schema).

---

## Base Classes

::: vlt.extraction.base
    options:
      members:
        - PoseExtractor
        - ExtractionConfig
        - ExtractionResult
        - get_video_info
        - read_video_frames
        - decode_video_frames

---

## MediaPipe Extractor

CPU-only holistic landmarks (body, hands, face).

```python
from vlt.extraction import MediaPipeExtractor

with MediaPipeExtractor() as extractor:
    extractor.load_model()
    # Pass output_path to save results as H5 (no file is written without it)
    result = extractor.extract_from_video("video.mp4", "output_mediapipe.h5")
    if result.success:
        print(f"{result.num_frames} frames, {result.num_detections} detections")
```

::: vlt.extraction.mediapipe
    options:
      members:
        - MediaPipeExtractor
        - MediaPipeConfig
        - extract_mediapipe

---

## WiLoR Extractor

3D hand mesh with MANO parameters. Output `PoseSequence` has shape `(T, 42, 3)`
(both hands). See [I/O › Unified Detection Schema](io.md#unified-detection-schema)
for the on-disk H5 layout and how to read it with `load_detections`.

::: vlt.extraction.wilor
    options:
      members:
        - WiLoRExtractor
        - WiLoRConfig
        - extract_wilor

---

## NLF Extractor

Full-body SMPL-X parameters via Neural Lifting Fields. Output `(T, 55, 3)`.

::: vlt.extraction.nlf
    options:
      members:
        - NLFExtractor
        - NLFConfig
        - extract_nlf

---

## TEASER Extractor

FLAME 3D face parameters (jaw, expression, shape, eyelid, head pose). Output
`PoseSequence` packs the parameters into `(T, 361, 1)`; see the
[Architecture](../architecture.md) page for the H5 schema and `param_layout`.

::: vlt.extraction.teaser
    options:
      members:
        - TeaserExtractor
        - TeaserConfig
        - extract_teaser

---

## RTMPose Extractor

!!! warning "Not currently registered"
    `RTMPoseExtractor` ships in-tree but is **not registered** in
    `vlt.extraction.registry`, so it is absent from `list_extractors()`,
    `get_extractor()`, and the `vlt extract` CLI. Import directly with
    `from vlt.extraction.rtmpose import RTMPoseExtractor`. Requires
    `onnxruntime-gpu` (CUDA) or `onnxruntime` (CPU), never both. The
    `pip install "visual-language-toolkit[rtmpose]"` extra installs `onnxruntime-gpu`
    (plain `onnxruntime` on macOS). If a CUDA device is requested but
    `CUDAExecutionProvider` is unavailable, inference falls back to CPU and a
    warning is logged.

133 COCO-WholeBody keypoints (17 body + 6 foot + 68 face + 42 hand) per person
with optional multi-person tracking. Primary-signer output is `(T, 133, 3)`.

ONNX weights are downloaded from openmmlab on first use and cached locally.
Inference uses `rtmlib` (vendored) — no `mmpose`/`mmdet` required at runtime.

**Batch inference**: within each decord read batch (`img_batch_size` frames),
all detected person crops are stacked and sent to the pose ONNX session in a
single call. Control sub-batching with `pose_batch_size` (0 = whole batch at
once). The detector still runs per-frame.

**H5 output** (filtered mode):

```
video_rtmpose.h5
├── attrs
│   ├── extractor        "rtmpose"
│   ├── fps              float
│   ├── num_frames       T
│   ├── filter           bool
│   ├── kpt_thr          float
│   └── bbox_thr         float
├── keypoints            (T, N, 133, 3)   # x, y, conf per keypoint
└── bboxes               (T, N, 2, 3)    # TL/BR corner + score
```

Read with `load_detections`: returns a `DetectionSequence` where
`det.keypoints_3d` has shape `(T, N, 133, 3)` — channel 2 is confidence.

::: vlt.extraction.rtmpose
    options:
      members:
        - RTMPoseExtractor
        - RTMPoseConfig
        - extract_rtmpose

---

## SMPLFX Fitter

`SMPLFXFitter` is a **post-processing step**, not a real-time extractor. It
takes the H5 outputs of WiLoR, NLF, TEASER, and RTMPose and runs a
multi-frame SMPL-X body-model optimisation that fuses all four modalities into
a single temporally-smooth 3D body reconstruction. Install via
`pip install "visual-language-toolkit[smplfx]"`.

!!! note "Requires SMPL-X model files"
    `SMPLFXFitter` needs `SMPLX_FEMALE.npz` from
    [smpl-x.is.tue.mpg.de](https://smpl-x.is.tue.mpg.de) (license-gated;
    cannot be auto-downloaded). Place it at
    `~/.cache/vlt/weights/smplfx/smplx/SMPLX_FEMALE.npz` or set
    `VLT_SMPLFX_MODEL` to the directory containing it. The vertex
    segmentation file (`smplx_vert_segmentation.json`) is downloaded
    automatically from HF Hub as part of the `nlf` weight group.

**What it produces** (`body_smplfx.h5`):

```
body_smplfx.h5
├── attrs
│   ├── schema_version     2
│   ├── extractor          "smplfx_fitting"
│   ├── keypoint_format    "smplx_127"   (or smplx_J)
│   ├── fps                float
│   └── num_joints         int
├── valid                  (T, 1)           bool
├── keypoints_3d           (T, 1, J, 3)     # camera-space SMPL-X joints
├── location_features      (T, 1268, 3)     # 127 joints + 1141 vertices (body-centred)
├── camera/
│   └── RTs                (T, 3, 4)        # optimised camera extrinsics
└── params/
    └── smplx/
        ├── body_pose        (T, 1, 21, 3, 3)
        ├── transl           (T, 1, 3)
        ├── global_orient    (T, 1, 1, 3, 3)
        ├── betas            (T, 1, 10)
        ├── expression       (T, 1, 50)
        └── ...
```

`location_features` combines 127 SMPL-X joints with 1141 sampled surface
vertices in **body-centred** coordinates (translation and global orientation
removed). This is the input feature expected by downstream location classifiers.

::: vlt.extraction.smplfx_fitting
    options:
      members:
        - SMPLFXFitter
        - SMPLFXFittingConfig
        - FittingResult

---

## Pose Uplifter

Convert 2D poses to 3D using depth estimation.

::: vlt.extraction.uplift
    options:
      members:
        - PoseUplifter
        - UpliftConfig
        - uplift_poses

---

## Common Patterns

### Pipeline with Multiple Extractors

```python
from vlt.extraction import WiLoRExtractor, TeaserExtractor, NLFExtractor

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

Extraction failures are captured in `result.errors`, not raised. Model-weight
problems raise `ConfigurationError`; GPU OOM raises `RuntimeError` (reduce
`img_batch_size`).

```python
from vlt.extraction import WiLoRExtractor
from vlt.exceptions import ConfigurationError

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
