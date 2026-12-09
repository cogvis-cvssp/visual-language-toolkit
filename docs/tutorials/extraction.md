# Pose Extraction

This tutorial covers extracting pose data from sign language videos using VLT's extraction backends: **WiLoR** (3D hands), **NLF** (full-body SMPL-X), **TEASER** (FLAME face), **MediaPipe** (lightweight holistic), **RTMPose** (multi-person whole-body keypoints), and **SMPLFX** (multi-modal SMPL-X optimisation).

## Overview

Each extractor follows the same interface:

```python
with SomeExtractor(config) as ext:
    ext.load_model()
    result = ext.extract_from_video("video.mp4", "output.h5")
```

`extract_from_video()` returns an `ExtractionResult` with `.num_frames`, `.num_detections`, `.fps`, `.success`, and `.errors`.

Weights are downloaded from HuggingFace Hub on first use (with confirmation prompt) and cached at `~/.cache/vlt/weights/`. Set `VLT_AUTO_DOWNLOAD=1` to skip the prompt.

!!! info "API Reference"
    For complete configuration options and return types, see the [Extraction API Reference](../api/extraction.md).

### Which Extractor Should I Use?

| Use Case | Extractor | Why |
|----------|-----------|-----|
| Sign segmentation | WiLoR | Segmenter requires MANO hand features |
| Full pipeline (ELAN output) | WiLoR + TEASER + NLF | All three needed for complete tiers |
| Quick prototyping (no GPU) | MediaPipe | CPU-only, fast, lower accuracy |
| Just hands | WiLoR | Best 3D hand accuracy |
| Just face | TEASER | FLAME parametric model |
| Just body | NLF | 55-joint SMPL-X |
| Whole-body 2D + tracking | RTMPose | 133 keypoints, multi-person |
| High-quality 3D body | SMPLFX | Fuses WiLoR + NLF + TEASER + RTMPose |

### GPU Memory Requirements

| Extractor | Min VRAM | Default Batch | Reduce To (8 GB GPU) |
|-----------|----------|---------------|----------------------|
| WiLoR | ~4 GB | `img_batch_size=128` | 32 |
| NLF | ~3 GB | `img_batch_size=64` | 16 |
| TEASER | ~2 GB | `img_batch_size=32` | 8 |
| MediaPipe | CPU only | N/A | N/A |

---

## WiLoR — 3D Hand Reconstruction

WiLoR produces 21 3D keypoints per hand plus full MANO rotation matrices per frame. This is the primary input for VLT's sign segmenter.

```python
from vlt.extraction.wilor import WiLoRExtractor, WiLoRConfig

config = WiLoRConfig(
    device="cuda:0",
    img_batch_size=128,         # frames per GPU batch
    det_batch_size=256,         # detections per batch
    rescale_factor=2.5,         # enlarge hand boxes before cropping
    detection_confidence=0.3,   # hand detection threshold
    use_amp=True,               # mixed precision
)

with WiLoRExtractor(config) as ext:
    ext.load_model()
    result = ext.extract_from_video("video.mp4", "video_wilor.h5")

print(f"Frames: {result.num_frames}")
print(f"Hand detections: {result.num_detections}")
print(f"FPS: {result.fps}")
```

### H5 Output Structure

Every extractor — WiLoR included — writes the **canonical dense detection
schema** (`schema_version = 2`). Each array's leading axes are
`(num_frames, num_detections)`: frame first, then the detection *slot*. For
WiLoR, `num_detections = 2` (one slot per hand), and a `valid` mask marks which
slots are real in each frame.

```
video_wilor.h5
├── attrs
│   ├── schema_version   2
│   ├── extractor        "wilor"
│   ├── fps              float
│   ├── num_frames       T
│   ├── num_detections   2
│   ├── keypoint_format  "mano_21"
│   └── resolution       (H, W)
├── valid                (T, 2)        bool      # real (True) vs zero-padded slot
├── keypoints_3d         (T, 2, 21, 3)           # 3D hand keypoints
├── keypoints_2d         (T, 2, 21, 2)           # 2D projections
├── boxes                (T, 2, 4)               # hand bounding boxes (xyxy)
├── box_scores           (T, 2)                  # per-hand detection score
├── handedness           (T, 2)        int8      # 0=left, 1=right, -1=n/a
└── params/
    ├── mano/hand_pose      (T, 2, 15, 3, 3)     # joint rotation matrices
    ├── mano/global_orient  (T, 2, 1, 3, 3)      # wrist rotation
    └── mano/betas          (T, 2, 10)           # shape coefficients
```

Read it back with the single canonical call — `load_detections` — which works
for *any* extractor and returns a `DetectionSequence`:

```python
from vlt.io import load_detections

det = load_detections("video_wilor.h5")
print(det.num_frames, det.num_detections, det.keypoint_format)  # T 2 mano_21

# Get the real hand detections visible at frame 100 (padded slots are skipped)
for hand in det[100]:
    side = {0: "left", 1: "right"}.get(hand.handedness, "n/a")
    print(side, hand.keypoints_3d.shape)        # e.g. right (21, 3)
print(f"Frame 100: {len(det[100])} hands detected")

# Or use the raw dense arrays directly
det.keypoints_3d   # (T, 2, 21, 3)
det.valid          # (T, 2) bool mask
det.counts         # (T,) hands per frame
```

!!! note "Legacy files still work"
    `load_detections` also reads the older sparse per-extractor layouts (WiLoR/NLF
    `img_idx`, TEASER/MediaPipe `frame_idx`) and densifies them transparently, so
    older H5 files keep loading. See
    [I/O › Unified Detection Schema](../api/io.md#unified-detection-schema) for the
    full spec.

## NLF — Full-Body SMPL-X

NLF produces 55 SMPL-X joints (body + hands + face) per frame, plus full SMPL-X parameters (body pose, hand pose, shape, expression).

```python
from vlt.extraction.nlf import NLFExtractor, NLFConfig

config = NLFConfig(
    device="cuda:0",
    img_batch_size=64,
    detection_confidence=0.05,
    num_betas=10,
    fov=60.0,
    use_amp=True,
)

with NLFExtractor(config) as ext:
    ext.load_model()
    result = ext.extract_from_video("video.mp4", "video_nlf.h5")
```

NLF is used for:
- Body joint angles (22-dim) for feature computation
- Eye pose parameters for gaze-direction NMS detection
- Full SMPL-X parameters for downstream analysis

## TEASER — FLAME Face Parameters

TEASER (ICLR 2025) extracts FLAME 3D face parameters: jaw pose, expression coefficients, shape, eyelid state, and head pose. This drives NMS detection.

```python
from vlt.extraction.teaser import TeaserExtractor, TeaserConfig

config = TeaserConfig(
    device="cuda:0",
    input_image_size=224,
    crop_scale=1.4,
    img_batch_size=32,
    use_amp=True,
)

with TeaserExtractor(config) as ext:
    ext.load_model()
    result = ext.extract_from_video("video.mp4", "video_teaser.h5")
```

The TEASER H5 file contains per-frame FLAME parameters that the NMS detectors interpret:
- **Head pose** (3D rotation) → nod, shake, tilt detection
- **Expression coefficients** → mouth movement, eyebrow raise detection
- **Eyelid parameter** → blink and squint detection

## MediaPipe — Lightweight Holistic

MediaPipe provides fast CPU-friendly estimation of body (33), hands (21x2), and optionally face (468) landmarks.

```python
from vlt.extraction.mediapipe import MediaPipeExtractor, MediaPipeConfig

config = MediaPipeConfig(
    enable_body=True,
    enable_hands=True,
    enable_face=False,          # 468 face landmarks (slower)
    model_complexity=2,         # 0=lite, 1=full, 2=heavy
    use_video_mode=True,        # temporal tracking (more stable)
)

with MediaPipeExtractor(config) as ext:
    ext.load_model()
    result = ext.extract_from_video("video.mp4", "video_mediapipe.h5")
```

## RTMPose — Multi-Person Whole-Body

!!! warning "Not currently registered"
    `RTMPoseExtractor` ships in-tree but is **not registered** with
    `vlt.extraction.registry`. Import directly as shown below. Install with
    `pip install "visual-language-toolkit[rtmpose]"` which pulls in `onnxruntime` (CPU) or
    use `onnxruntime-gpu` for CUDA. No `mmpose`/`mmdet` required — inference
    runs through `rtmlib` (vendored) via ONNX.

RTMPose provides 133 COCO-WholeBody keypoints (17 body + 6 foot + 68 face +
42 hand) per person, with optional multi-person tracking and filtering.

```python
from vlt.extraction.rtmpose import RTMPoseExtractor, RTMPoseConfig

config = RTMPoseConfig(
    mode="balanced",             # "performance" / "balanced" / "lightweight"
    backend="onnxruntime",       # "onnxruntime" (default) or "opencv"
    kpt_thr=0.5,                 # per-keypoint confidence threshold
    bbox_thr=0.7,                # person detection score threshold
    filter=True,                 # enable tracking / bad-detection removal
    max_tracking_distance=150,   # max pixel distance for person correspondence
    img_batch_size=32,           # frames per decord read batch
    pose_batch_size=0,           # RTMPose crops per ONNX call (0=whole batch)
    kp_dtype_bits=16,            # 16 for float16, 32 for float32 storage
)

with RTMPoseExtractor(config) as ext:
    ext.load_model()
    result = ext.extract_from_video("video.mp4", "video_rtmpose.h5")

print(f"Frames: {result.num_frames}, detections: {result.num_detections}")
```

### H5 Output and Reading Back

```
video_rtmpose.h5
├── attrs
│   ├── extractor   "rtmpose"
│   ├── fps         float
│   ├── num_frames  T
│   ├── filter      bool
│   ├── kpt_thr     float
│   └── bbox_thr    float
├── keypoints       (T, N, 133, 3)   # x, y, conf per keypoint
└── bboxes          (T, N, 2, 3)     # TL / BR corners + score
```

`load_detections` returns a `DetectionSequence` where `keypoints_3d` is
`(T, N, 133, 3)` and channel 2 is the per-keypoint confidence score:

```python
from vlt.io import load_detections
import numpy as np

det = load_detections("video_rtmpose.h5")
print(det.keypoints_3d.shape)   # (T, N, 133, 3)

# Per-frame access
for person in det[50]:          # frame 50
    xy   = person.keypoints_3d[:, :2]   # (133, 2) pixel coords
    conf = person.keypoints_3d[:, 2]    # (133,)   per-keypoint confidence

# Keypoint layout: body(0–16) foot(17–22) face(23–90) lhand(91–111) rhand(112–132)
body  = det.keypoints_3d[:, :, :17,    :2]   # (T, N, 17, 2)
lhand = det.keypoints_3d[:, :, 91:112, :2]   # (T, N, 21, 2)
rhand = det.keypoints_3d[:, :, 112:,   :2]   # (T, N, 21, 2)
```

### Batch Inference

All detected person crops within each `img_batch_size` frame window are
stacked into a single `(N_crops, 3, H, W)` tensor and sent to the ONNX session
in one call. Use `pose_batch_size` to cap the sub-batch size if you hit GPU
memory limits:

```python
# Process 8 crops at a time through the pose ONNX model
config = RTMPoseConfig(img_batch_size=32, pose_batch_size=8)
```

## SMPLFX — Multi-Modal SMPL-X Optimisation

`SMPLFXFitter` is a **post-processing step**, not a standalone extractor. It
takes the H5 outputs of WiLoR, NLF, TEASER, and RTMPose and jointly optimises
SMPL-X body parameters across all frames using a differentiable multi-loss
fitting pipeline. The result is a temporally-smooth 3D body reconstruction that
is more accurate than any single extractor alone.

Install: `pip install "visual-language-toolkit[smplfx]"`

!!! warning "SMPL-X and FLAME model files required"
    `SMPLFXFitter` needs the license-gated SMPL-X and FLAME models (register at
    [smpl-x.is.tue.mpg.de](https://smpl-x.is.tue.mpg.de) and
    [flame.is.tue.mpg.de](https://flame.is.tue.mpg.de)). Run
    `vlt download-weights smplx flame`: it installs `SMPLX_NEUTRAL.npz` at
    `~/.cache/vlt/weights/body_models/smplx/`, the FLAME files, and the
    `smplx_vert_segmentation.json` used by the mesh-intersection loss. To use your
    own copy, set `VLT_SMPLFX_MODEL` to the directory whose `smplx/` sub-folder
    holds `SMPLX_NEUTRAL.npz`. See
    [Installation](../getting-started/installation.md#license-gated-body-models-mano-smpl-x-flame).

### Basic Usage

```python
from vlt.extraction.smplfx_fitting import SMPLFXFitter, SMPLFXFittingConfig

config = SMPLFXFittingConfig(
    device="cuda:0",
    max_iters=350,               # optimisation iterations per chunk
    chunk_size=700,              # frames per optimisation chunk
    lr=5e-3,                     # initial learning rate
    depth_weight_loss=20.0,      # set >0 to use depth supervision
    mesh_intersection_weight=100.0,  # body-part collision penalty
    optimize_hands=False,        # include hand pose in optimisation
    optimize_shape=False,        # include body shape (betas) in optimisation
    optimize_faces=True,         # include FLAME face parameters
    optimize_body_pose=True,
    nlf_person="largest",        # which NLF person to fit: "largest", "confidence", or int
    verbose=True,
)

fitter = SMPLFXFitter(config)
result = fitter.fit(
    teaser_h5="video_teaser.h5",
    rtm_h5="video_rtmpose.h5",
    nlf_h5="video_nlf.h5",
    wilor_h5="video_wilor.h5",
    output_path="video_smplfx.h5",   # writes body_smplfx.h5 here
)

print(f"Saved to: {result.smplfx_h5}")
print(f"Frames fitted: {result.num_frames}")
```

### H5 Output

```
video_smplfx.h5
├── attrs
│   ├── schema_version   2
│   ├── extractor        "smplfx_fitting"
│   ├── keypoint_format  "smplx_127"
│   └── fps              float
├── valid                (T, 1)           bool
├── keypoints_3d         (T, 1, J, 3)     # camera-space SMPL-X joints
├── location_features    (T, 1268, 3)     # 127 joints + 1141 vertices (body-centred)
├── camera/
│   └── RTs              (T, 3, 4)        # optimised camera extrinsics
└── params/
    └── smplx/
        ├── body_pose    (T, 1, 21, 3, 3)
        ├── transl       (T, 1, 3)
        ├── global_orient (T, 1, 1, 3, 3)
        ├── betas        (T, 1, 10)
        └── expression   (T, 1, 50)
```

`location_features` is `(T, 1268, 3)` — 127 SMPL-X joints concatenated with
1141 sampled surface vertices, both in **body-centred** coordinates (translation
and global orientation removed). This is the input expected by downstream
location classifiers.

```python
from vlt.io import load_detections
import numpy as np

det = load_detections("video_smplfx.h5")
print(det.keypoints_3d.shape)       # (T, 1, 127, 3)  camera-space joints

# Per-frame body joints
frame50 = det[50][0]
joints = frame50.keypoints_3d       # (127, 3)

# SMPL-X parameters
body_pose = det.params["smplx/body_pose"]   # (T, 1, 21, 3, 3)
```

### Re-Exporting from a Saved Checkpoint

If you already have an `smplfx_optimised.pt` checkpoint (written by the CLI or
a previous `fit()` call), skip re-optimisation and regenerate the H5 directly:

```python
result = fitter.export_from_optimised(
    optimised_pt="video_smplfx_optimised.pt",
    output_h5="video_smplfx_new.h5",
    fps=25.0,
)
```

### Depth Supervision

If you have a Video Depth Anything H5 (from `vlt extract depth`), pass it to
enable an additional per-vertex depth loss:

```python
result = fitter.fit(
    teaser_h5="video_teaser.h5",
    rtm_h5="video_rtmpose.h5",
    nlf_h5="video_nlf.h5",
    wilor_h5="video_wilor.h5",
    depth_h5="video_depth.h5",      # adds depth supervision
    output_path="video_smplfx.h5",
)
```

---

## Batch Processing

All extractors support batch processing via `process_batch()`:

```python
from pathlib import Path
from vlt.extraction.wilor import WiLoRExtractor

with WiLoRExtractor() as ext:
    ext.load_model()
    results = ext.process_batch(
        video_paths=list(Path("videos/").glob("*.mp4")),
        output_dir=Path("poses/"),
        skip_existing=True,
    )

for path, result in results.items():
    if result.success:
        print(f"{path}: {result.num_frames} frames")
    else:
        print(f"{path}: FAILED - {result.errors}")
```

`process_batch()` returns a `dict[str, ExtractionResult]` mapping video paths to results.

## Multi-Extractor Pipeline

Run multiple extractors on the same videos, clearing GPU memory between each:

```python
from pathlib import Path
import torch
from vlt.extraction.wilor import WiLoRExtractor
from vlt.extraction.nlf import NLFExtractor
from vlt.extraction.teaser import TeaserExtractor

videos = list(Path("videos/").glob("*.mp4"))
output_dir = Path("poses/")
output_dir.mkdir(parents=True, exist_ok=True)

for ExtractorClass in [WiLoRExtractor, NLFExtractor, TeaserExtractor]:
    with ExtractorClass() as ext:
        ext.load_model()
        results = ext.process_batch(
            video_paths=videos,
            output_dir=output_dir,
            skip_existing=True,
        )
        success = sum(1 for r in results.values() if r.success)
        print(f"{ExtractorClass.__name__}: {success}/{len(videos)} succeeded")
    torch.cuda.empty_cache()
```

## GPU Memory Tips

- Reduce `img_batch_size` if you run out of VRAM
- Use `use_amp=True` (default) for mixed-precision inference
- Clear cache between extractors with `torch.cuda.empty_cache()`
- WiLoR is the most memory-intensive; NLF and TEASER are lighter
- For very long videos, extractors automatically process in batches

## Weight Management

Weights are resolved in this order (first match wins):

1. Explicit path in config (e.g., `WiLoRConfig(checkpoint_path="...")`)
2. Environment variable (e.g., `VLT_WILOR_CHECKPOINT`)
3. Bundled at `vlt/weights/`
4. HF Hub cache at `~/.cache/vlt/weights/`
5. Download from HuggingFace Hub (with interactive confirmation)

Before downloading, VLT shows the model size and asks for confirmation. To skip the prompt:

```bash
export VLT_AUTO_DOWNLOAD=1       # always download without asking
export VLT_WEIGHTS_DIR=/my/cache  # override cache location
```

Per-model environment variables:

| Variable | Model |
|----------|-------|
| `VLT_WILOR_CHECKPOINT` | WiLoR hand pose (~2.5 GB) |
| `VLT_NLF_MODEL` | NLF full-body (~540 MB) |
| `VLT_SIGNREP_CHECKPOINT` | SignRep embedder (~350 MB) |
| `VLT_SEGMENTER_CHECKPOINT` | Sign segmenter (~180 MB) |

## Error Handling

Extraction failures are captured in `ExtractionResult.errors` rather than raised as exceptions. Always check `result.success`:

```python
from vlt.extraction.wilor import WiLoRExtractor
from vlt.exceptions import ConfigurationError

try:
    with WiLoRExtractor() as ext:
        ext.load_model()
        result = ext.extract_from_video("video.mp4", "output.h5")

        if result.success:
            print(f"{result.num_detections} hand detections")
        else:
            print(f"Extraction failed: {result.errors}")

except ConfigurationError as e:
    # Weights not found / not downloaded
    print(f"Setup error: {e}")
except RuntimeError as e:
    # CUDA out-of-memory, device errors
    print(f"GPU error (try reducing img_batch_size): {e}")
```

For batch processing, `process_batch()` handles errors per video and continues:

```python
results = ext.process_batch(videos, output_dir="poses/")
for path, result in results.items():
    if not result.success:
        print(f"Failed: {path} — {result.errors}")
```

## Next Steps

After extracting poses:

1. [Segment signs](segmentation.md) from WiLoR hand features
2. [Detect non-manual signals](nms.md) from TEASER face data
3. [Compute features](processing.md) for downstream analysis
4. [Build a full pipeline](full_pipeline.md) combining all steps into ELAN output
