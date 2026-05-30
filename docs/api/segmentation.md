# Segmentation Module

Automatic sign boundary detection in continuous videos.

> **See also:** [Segmentation Tutorial](../tutorials/segmentation.md) for usage examples and configuration.

## Overview

The segmentation module (v2) uses a Transformer encoder with two-stream hand
processing on **WiLoR hand-pose features** (192-dim H5 files) to detect where
individual signs start and end. It produces BIO frame labels — `OUT=0`, `IN=1`,
`BEGIN=2` — which are post-processed into `Segment`s.

| Token | Value | Description |
|-------|-------|-------------|
| `OUT` | 0 | Background / no sign |
| `IN` | 1 | Inside an active sign |
| `BEGIN` | 2 | Sign boundary marker |

### Quick start

```python
from sltk.segmentation import get_runner, segment_h5

# One-shot: WiLoR features H5 -> predictions (optionally written to output.json)
predictions = segment_h5("video_wilor.h5", "output.json")

# Reusable runner (loads the model once)
runner = get_runner()
predictions = runner.run_h5("features_dir/")
```

---

## Inference

The `InferenceRunner` loads the checkpoint once and runs segmentation;
`get_runner` returns a cached singleton; `segment_h5` / `segment_features` are
convenience one-shots.

::: sltk.segmentation.runner
    options:
      members:
        - InferenceRunner
        - get_runner
        - segment_h5
        - segment_features

---

## Post-processing

Convert frame-level BIO predictions into clean segments.

::: sltk.segmentation.postprocess
    options:
      members:
        - extract_segments
        - merge_begin_tags
        - label_fixes

---

## Output

::: sltk.segmentation.output
    options:
      members:
        - OutputFormat
        - save_predictions

See the [Segmentation Tutorial](../tutorials/segmentation.md) for an end-to-end
walkthrough.
