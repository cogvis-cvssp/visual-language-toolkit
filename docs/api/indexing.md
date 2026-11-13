# Indexing Module

Classify sign segments as **index** (pointing) or **lexical** signs.

## Overview

The `vlt.indexing` package integrates the **Index Proposal Network (IPN)**: a
pose-based classifier that labels one gloss-level sign segment as *index*
(pointing) or *lexical*, from 3D body (SMPL-X) and hand (WiLoR) keypoints,
using an SL-GCN encoder. It is ported from the standalone `ipn` package with
its public API (`IndexDetector`, `IndexPrediction`, `IndexProposalNetwork`,
`IPNConfig`, `preprocess_segment`) unchanged, so training checkpoints load
with `strict=True`.

Two released models, selected by `language`:

| Language | Model | Trained on |
|----------|-------|------------|
| `"bsl"` | B model | BSLCP (British Sign Language) |
| `"dgs"` | M model | MDGS (German Sign Language) |

Each model transfers poorly to the other sign language.

### Quick start

```python
from vlt.indexing import get_index_detector

detector = get_index_detector(language="bsl")   # cached; loads the model once
pred = detector.predict(body, right, left)       # body (T,55,3), right/left (T,21,3)
pred.label, pred.probability, pred.is_index      # ("index", 0.97, True)

preds = detector.predict_batch(segments, batch_size=64)  # many segments
```

Straight from VLT's per-video H5 files (NLF body + WiLoR hands):

```python
preds = detector.predict_segments(
    "video_nlf.h5", "video_wilor.h5",
    segments=[(10, 34), (40, 58)],   # inclusive (start_frame, end_frame) tuples
)
```

Add a new backend via `register_index_detector` + the `BaseIndexDetector`
contract -- see [Extending VLT](../extending.md).

---

## Backends, base class & registry

Index detectors mirror the extraction/segmentation pattern: a config
dataclass + a registry, resolved through a cached
`get_index_detector(name, language=..., ...)` accessor. The default (and only
built-in) backend is `"ipn"` (`IndexDetector`).

::: vlt.indexing.base
    options:
      members:
        - BaseIndexDetector
        - IndexDetectorConfig
        - resolve_index_weights_dir

::: vlt.indexing.cache
    options:
      members:
        - get_index_detector

::: vlt.indexing.registry
    options:
      members:
        - register_index_detector
        - get_index_detector_class
        - list_index_detectors

---

## The `ipn` backend

::: vlt.indexing.detector
    options:
      members:
        - IndexDetector
        - IndexPrediction
        - INDEX
        - LEXICAL

::: vlt.indexing.model
    options:
      members:
        - IndexProposalNetwork
        - IPNConfig

::: vlt.indexing.preprocessing
    options:
      members:
        - preprocess_segment

---

## H5 adapter

Reads a segment's raw keypoints straight out of VLT's per-video H5 files
(NLF body + WiLoR hands), matching hands by `handedness` and filling missing
per-frame detections by nearest-valid-frame hold. A hand with no detection in
the whole segment (a one-handed sign, or a resting hand out of frame) is
filled with zeros and a warning is logged. `VideoPoses` reads each file once,
so use it (or `predict_segments`, which does) when loading many segments of
one video. Frame ranges are
**inclusive** on both ends, matching
`vlt.segmentation.postprocess.extract_segments` and the
`start_frame`/`end_frame` fields written by `vlt segment`.

::: vlt.indexing.h5_loader
    options:
      members:
        - VideoPoses
        - load_segment
        - resolve_segment_frames
        - frames_from_seconds

---

## Weights

Weight folders (`config.json` + `model.safetensors`) are resolved through the
VLT weights hub, same as the other backends:

1. An explicit `weights_dir` (or `IndexDetectorConfig.weights_dir`).
2. `VLT_IPN_DIR` -- a folder containing `ipn-b/` and `ipn-m/` subfolders.
3. HF-cached / auto-downloaded weights (`vlt.extraction.weights`,
   `vlt.weights.hub`), under the `"ipn"` model group. A missing file (e.g.
   from an interrupted download) is downloaded on the next call.

Install the extra dependencies with:

```bash
pip install "visual-language-toolkit[indexing]==1.0.0b1"
```

The `ipn` backend needs **torch >= 2.9**: its forward pass disables TF32 with
the per-op `fp32_precision` API, exactly as the original `ipn` package does.

---

## CLI

```bash
vlt index video_nlf.h5 video_wilor.h5 -s segments.json -l bsl -o index.json
```

See the [CLI reference](cli.md#index) for all options and the
[Index Detection tutorial](../tutorials/indexing.md) for a walkthrough.
