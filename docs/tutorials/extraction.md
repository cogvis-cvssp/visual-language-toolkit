# Pose Extraction

This tutorial covers extracting pose data from sign language videos using SLTK's extraction backends: **WiLoR** (3D hands), **NLF** (full-body SMPL-X), **TEASER** (FLAME face), and **MediaPipe** (lightweight holistic). A fifth backend, **RTMPose** (multi-person whole-body), ships in-tree but is [not currently registered](#rtmpose-experimental-multi-person-whole-body).

## Overview

Each extractor follows the same interface:

```python
with SomeExtractor(config) as ext:
    ext.load_model()
    result = ext.extract_from_video("video.mp4", "output.h5")
```

`extract_from_video()` returns an `ExtractionResult` with `.num_frames`, `.num_detections`, `.fps`, `.success`, and `.errors`.

Weights are downloaded from HuggingFace Hub on first use (with confirmation prompt) and cached at `~/.cache/sltk/weights/`. Set `SLTK_AUTO_DOWNLOAD=1` to skip the prompt.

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

### GPU Memory Requirements

| Extractor | Min VRAM | Default Batch | Reduce To (8 GB GPU) |
|-----------|----------|---------------|----------------------|
| WiLoR | ~4 GB | `img_batch_size=128` | 32 |
| NLF | ~3 GB | `img_batch_size=64` | 16 |
| TEASER | ~2 GB | `img_batch_size=32` | 8 |
| MediaPipe | CPU only | N/A | N/A |

---

## WiLoR — 3D Hand Reconstruction

WiLoR produces 21 3D keypoints per hand plus full MANO rotation matrices per frame. This is the primary input for SLTK's sign segmenter.

```python
from sltk.extraction.wilor import WiLoRExtractor, WiLoRConfig

config = WiLoRConfig(
    device="cuda:0",
    img_batch_size=128,         # frames per GPU batch
    det_batch_size=256,         # detections per batch
    rescale_factor=2.0,         # upscale input for better detection
    detection_confidence=0.3,   # hand detection threshold
    use_amp=True,               # mixed precision
    use_gpu_decode=True,        # decode video on GPU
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
from sltk.io import load_detections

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
from sltk.extraction.nlf import NLFExtractor, NLFConfig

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
from sltk.extraction.teaser import TeaserExtractor, TeaserConfig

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
from sltk.extraction.mediapipe import MediaPipeExtractor, MediaPipeConfig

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

## RTMPose (experimental) — Multi-Person Whole-Body

!!! warning "Not currently registered"
    The RTMPose wrapper ships in-tree but is **not registered** with
    `sltk.extraction.registry`, so it does not appear in `list_extractors()`,
    `get_extractor()`, or the `sltk extract` CLI. The example below still works
    if you import the classes directly and have installed `signlangtk[rtmpose]`
    (`mmpose`, `mmdet`, `mmcv`); to make it CLI-selectable, add a
    `register_extractor("rtmpose", ...)` call as described in
    [Extending SLTK](../extending.md#new-extractor-backend).

RTMPose provides 133 COCO-WholeBody keypoints (17 body + 6 foot + 68 face + 42 hand) per person, with multi-person tracking.

```python
from sltk.extraction.rtmpose import RTMPoseExtractor, RTMPoseConfig

config = RTMPoseConfig(
    device="cuda:0",
    kpt_thr=0.5,                 # keypoint confidence threshold
    bbox_thr=0.5,                # person detection confidence
    filter=True,                 # enable person tracking
    max_tracking_distance=150,   # pixels
    kp_dtype_bits=16,            # float16 for smaller output
)

with RTMPoseExtractor(config) as ext:
    ext.load_model()
    result = ext.extract_from_video("video.mp4", "video_rtmpose.h5")
```

RTMPose requires `mmpose`, `mmdet`, `mmengine`, and `mmcv`. Install via: `pip install "signlangtk[rtmpose]"` then `mim install mmcv mmdet`.

## Batch Processing

All extractors support batch processing via `process_batch()`:

```python
from pathlib import Path
from sltk.extraction.wilor import WiLoRExtractor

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
from sltk.extraction.wilor import WiLoRExtractor
from sltk.extraction.nlf import NLFExtractor
from sltk.extraction.teaser import TeaserExtractor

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
2. Environment variable (e.g., `SLTK_WILOR_CHECKPOINT`)
3. Bundled at `sltk/weights/`
4. HF Hub cache at `~/.cache/sltk/weights/`
5. Download from HuggingFace Hub (with interactive confirmation)

Before downloading, SLTK shows the model size and asks for confirmation. To skip the prompt:

```bash
export SLTK_AUTO_DOWNLOAD=1       # always download without asking
export SLTK_WEIGHTS_DIR=/my/cache  # override cache location
```

Per-model environment variables:

| Variable | Model |
|----------|-------|
| `SLTK_WILOR_CHECKPOINT` | WiLoR hand pose (~2.5 GB) |
| `SLTK_NLF_MODEL` | NLF full-body (~540 MB) |
| `SLTK_SIGNREP_CHECKPOINT` | SignRep embedder (~350 MB) |
| `SLTK_SEGMENTOR_V2_CHECKPOINT` | Sign segmenter (~180 MB) |

## Error Handling

Extraction failures are captured in `ExtractionResult.errors` rather than raised as exceptions. Always check `result.success`:

```python
from sltk.extraction.wilor import WiLoRExtractor
from sltk.exceptions import ConfigurationError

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
