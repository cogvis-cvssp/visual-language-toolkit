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
from sltk.segmentation import get_segmenter, save_predictions, OutputFormat

seg = get_segmenter("transformer")          # cached; loads the model once
predictions = seg.run_h5("video_wilor.h5")  # {name: BIO tensor}
save_predictions(predictions, "out.json", OutputFormat.JSON, fps=25.0)
```

Add a new segmenter by subclassing `BaseSegmenter` and calling
`register_segmenter(...)` — see [Extending SLTK](../extending.md#new-segmenter).

---

## Backends, base class & registry

Segmenters mirror the extraction pattern: a `BaseSegmenter` ABC + a
`SegmenterConfig`, registered lazily by name and resolved through a cached
`get_segmenter(name, config=...)` accessor. The default backend is
`"transformer"` (`TransformerSegmenter`).

::: sltk.segmentation.base
    options:
      members:
        - BaseSegmenter
        - SegmenterConfig
        - InputSpec

::: sltk.segmentation.cache
    options:
      members:
        - get_segmenter

::: sltk.segmentation.registry
    options:
      members:
        - register_segmenter
        - get_segmenter_class
        - list_segmenters

::: sltk.segmentation.transformer_segmenter
    options:
      members:
        - TransformerSegmenter
        - TransformerSegmenterConfig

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

Read a JSON written by `sltk segment -f json` back in, for example to gloss the segments
with [SignSeek](signseek.md):

::: sltk.segmentation.segments_json
    options:
      members:
        - read_segments_json
        - VideoSegments

See the [Segmentation Tutorial](../tutorials/segmentation.md) for an end-to-end
walkthrough.
