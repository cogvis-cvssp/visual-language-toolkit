# Indexing Module

Classify sign segments as **index** (pointing) or **lexical** signs.

## Overview

The `sltk.indexing` package integrates the **Index Proposal Network (IPN)**: a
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
from sltk.indexing import get_index_detector

detector = get_index_detector(language="bsl")   # cached; loads the model once
pred = detector.predict(body, right, left)       # body (T,55,3), right/left (T,21,3)
pred.label, pred.probability, pred.is_index      # ("index", 0.97, True)

preds = detector.predict_batch(segments, batch_size=64)  # many segments
```

Straight from SLTK's per-video H5 files (NLF body + WiLoR hands):

```python
preds = detector.predict_segments(
    "video_nlf.h5", "video_wilor.h5",
    segments=[(10, 34), (40, 58)],   # inclusive (start_frame, end_frame) tuples
)
```

Add a new backend via `register_index_detector` + the `BaseIndexDetector`
contract -- see [Extending SLTK](../extending.md).

---

## Backends, base class & registry

Index detectors mirror the extraction/segmentation pattern: a config
dataclass + a registry, resolved through a cached
`get_index_detector(name, language=..., ...)` accessor. The default (and only
built-in) backend is `"ipn"` (`IndexDetector`).

::: sltk.indexing.base
    options:
      members:
        - BaseIndexDetector
        - IndexDetectorConfig
        - resolve_index_weights_dir

::: sltk.indexing.cache
    options:
      members:
        - get_index_detector

::: sltk.indexing.registry
    options:
      members:
        - register_index_detector
        - get_index_detector_class
        - list_index_detectors

---

## The `ipn` backend

::: sltk.indexing.detector
    options:
      members:
        - IndexDetector
        - IndexPrediction
        - INDEX
        - LEXICAL

::: sltk.indexing.model
    options:
      members:
        - IndexProposalNetwork
        - IPNConfig

::: sltk.indexing.preprocessing
    options:
      members:
        - preprocess_segment

---

## H5 adapter

Reads a segment's raw keypoints straight out of SLTK's per-video H5 files
(NLF body + WiLoR hands), matching hands by `handedness` and filling missing
per-frame detections by nearest-valid-frame hold. A hand with no detection in
the whole segment (a one-handed sign, or a resting hand out of frame) is
filled with zeros and a warning is logged. `VideoPoses` reads each file once,
so use it (or `predict_segments`, which does) when loading many segments of
one video. Frame ranges are
**inclusive** on both ends, matching
`sltk.segmentation.postprocess.extract_segments` and the
`start_frame`/`end_frame` fields written by `sltk segment`.

::: sltk.indexing.h5_loader
    options:
      members:
        - VideoPoses
        - load_segment
        - resolve_segment_frames
        - frames_from_seconds

---

## Weights

Weight folders (`config.json` + `model.safetensors`) are resolved through the
SLTK weights hub, same as the other backends:

1. An explicit `weights_dir` (or `IndexDetectorConfig.weights_dir`).
2. `SLTK_IPN_DIR` -- a folder containing `ipn-b/` and `ipn-m/` subfolders.
3. HF-cached / auto-downloaded weights (`sltk.extraction.weights`,
   `sltk.weights.hub`), under the `"ipn"` model group. A missing file (e.g.
   from an interrupted download) is downloaded on the next call.

Install the extra dependencies with:

```bash
pip install "signlangtk[indexing]"
```

The `ipn` backend needs **torch >= 2.9**: its forward pass disables TF32 with
the per-op `fp32_precision` API, exactly as the original `ipn` package does.

---

## CLI

```bash
# From a sltk segment JSON:
sltk index video_nlf.h5 video_wilor.h5 -s segments.json -l bsl -o index.json

# From an ELAN tier:
sltk index video_nlf.h5 video_wilor.h5 --eaf video.eaf --tier Segmentation -l dgs

# Also write an "Index" ELAN tier:
sltk index video_nlf.h5 video_wilor.h5 -s segments.json -l bsl --eaf-out video.eaf
```

`--eaf-out` replaces the file's "Index" tier if it already has one, so running
the command again does not duplicate annotations.

In a multi-person recording, `--person-id` picks the signer: both that
person's segments (in a multi-person `sltk segment` JSON, whose `persons` keys
are person ids) and their H5 detections. It defaults to the primary signer
recorded in the NLF file.

A segment with no body detection anywhere in its frames is skipped with a
warning; a hand that is missing for a whole segment is filled with zeros.
