# Extraction Module

Pose extraction from video using various models.

## Overview

SLTK provides wrappers for multiple pose estimation models:

| Extractor | Output | GPU Required | Description |
|-----------|--------|--------------|-------------|
| `MediaPipeExtractor` | 2D/3D landmarks | No (CPU) | Body, hands, and face |
| `WiLoRExtractor` | 3D hand mesh | Yes | MANO parameters |
| `NLFExtractor` | 3D body mesh | Yes | SMPL-X parameters |
| `TeaserExtractor` | 3D face params | Yes | FLAME parameters |
| `RTMPoseExtractor` | 2D/3D keypoints | Yes | 133 COCO-WholeBody keypoints |
| `PoseUplifter` | 3D from 2D | Optional | Depth estimation |

!!! tip "Tutorial"
    For a step-by-step guide with full examples, see the [Extraction Tutorial](../tutorials/extraction.md).
    To add a new backend, see [Extending SLTK](../extending.md).

All extractors subclass `PoseExtractor`, take a config that extends
`ExtractionConfig`, and return an `ExtractionResult`. Each is lazily imported, so
`from sltk.extraction import WiLoRExtractor` does not load torch until you use it.

---

## Base Classes

::: sltk.extraction.base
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
from sltk.extraction import MediaPipeExtractor

with MediaPipeExtractor() as extractor:
    extractor.load_model()
    # Pass output_path to save results as H5 (no file is written without it)
    result = extractor.extract_from_video("video.mp4", "output_mediapipe.h5")
    if result.success:
        print(f"{result.num_frames} frames, {result.num_detections} detections")
```

::: sltk.extraction.mediapipe
    options:
      members:
        - MediaPipeExtractor
        - MediaPipeConfig
        - extract_mediapipe

---

## WiLoR Extractor

3D hand mesh with MANO parameters. Output `PoseSequence` has shape `(T, 42, 3)`
(both hands). See [I/O](io.md) for the sparse-indexed H5 schema.

::: sltk.extraction.wilor
    options:
      members:
        - WiLoRExtractor
        - WiLoRConfig
        - extract_wilor

---

## NLF Extractor

Full-body SMPL-X parameters via Neural Lifting Fields. Output `(T, 55, 3)`.

::: sltk.extraction.nlf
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

::: sltk.extraction.teaser
    options:
      members:
        - TeaserExtractor
        - TeaserConfig
        - extract_teaser

---

## RTMPose Extractor

133 COCO-WholeBody keypoints (17 body + 6 foot + 68 face + 42 hand) with optional
multi-person tracking. Output `(T, 133, 3)` for the primary signer.

::: sltk.extraction.rtmpose
    options:
      members:
        - RTMPoseExtractor
        - RTMPoseConfig
        - extract_rtmpose

---

## Pose Uplifter

Convert 2D poses to 3D using depth estimation.

::: sltk.extraction.uplift
    options:
      members:
        - PoseUplifter
        - UpliftConfig
        - uplift_poses

---

## Common Patterns

### Pipeline with Multiple Extractors

```python
from sltk.extraction import WiLoRExtractor, TeaserExtractor, NLFExtractor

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
from sltk.extraction import WiLoRExtractor
from sltk.exceptions import ConfigurationError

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
