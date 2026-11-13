# Index Detection

This tutorial covers classifying sign segments as **index** (pointing) or
**lexical** signs with the Index Proposal Network (IPN). IPN reads the 3D body
(SMPL-X, from NLF) and hand (WiLoR) keypoints of one gloss-level segment and
returns an index probability, using an SL-GCN encoder.

## How It Works

```
video.mp4
    │
    ├─ vlt extract nlf ───► video_nlf.h5    (T, 55, 3) SMPL-X body joints
    ├─ vlt extract wilor ─► video_wilor.h5  (T, 21, 3) per hand
    │
    ├─ vlt segment ───────► segments.json   [(start_frame, end_frame), ...]
    │
    └─ vlt index ─────────► index.json      "index" / "lexical" per segment
                             (+ optional "Index" ELAN tier)
```

Each segment's body and both hands are normalised and resampled to a fixed
length, then classified. A segment is labelled `"index"` when its index
probability is at or above the decision threshold (0.5 by default).

## Prerequisites

Install the indexing extra (it is also included in `visual-language-toolkit[all]`):

```bash
pip install "visual-language-toolkit[indexing]==1.0.0b1"
```

!!! warning "torch >= 2.9"
    The `ipn` backend needs **torch >= 2.9**. Its forward pass disables TF32
    with the per-op `fp32_precision` API, so a segment gets the same result
    alone or in a batch, on CPU or GPU. Importing `vlt.indexing.detector` on
    an older torch raises an `ImportError` that tells you to upgrade.

You also need NLF body and WiLoR hand H5 files for the video, and the sign
segments to classify. See the [extraction](extraction.md) and
[segmentation](segmentation.md) tutorials:

```bash
vlt extract nlf video.mp4 -o video_nlf.h5
vlt extract wilor video.mp4 -o video_wilor.h5
vlt segment video_wilor.h5 -o segments.json -f json
```

The model weights (~60 MB for both models) download from HuggingFace Hub the
first time you use them. See [Weights](#weights) to use a local copy.

## Choosing a Model

There are two released models. Pick one with `language`:

| `language` | Model | Trained on |
|------------|-------|------------|
| `"bsl"` | B model (`ipn-b`) | BSLCP (British Sign Language) |
| `"dgs"` | M model (`ipn-m`) | MDGS (German Sign Language) |

Use the model that matches the sign language in the video. Each model
**transfers poorly** to the other language, and neither has been validated on
other sign languages.

## Quick Start (CLI)

```bash
vlt index video_nlf.h5 video_wilor.h5 -s segments.json -l bsl -o index.json
```

```
Loading IPN (bsl) model...
Classifying 42 segment(s)...
  7 index, 35 lexical
  Output: index.json
```

`index.json` has one entry per classified segment:

```json
[
  {
    "start_frame": 10,
    "end_frame": 34,
    "label": "index",
    "probability": 0.9731,
    "threshold": 0.5
  },
  ...
]
```

Without `-o`, the output goes next to the NLF file as `<nlf stem>_index.json`
(e.g. `video_nlf_index.json`).

### Reading segments from ELAN

If your segments are in an ELAN file (from `vlt segment -f elan`, or from
hand annotation), pass `--eaf` and the tier to read:

```bash
vlt index video_nlf.h5 video_wilor.h5 --eaf video.eaf --tier Segmentation -l dgs
```

If the file has only one tier, you can leave out `--tier`. To list a file's
tiers, run `vlt from-elan video.eaf`. ELAN times are in seconds, so VLT
converts them to frames using the NLF file's `fps`.

### Writing an "Index" ELAN tier

Add `--eaf-out` to also write the predictions as an `Index` tier, with one
`index` or `lexical` annotation per segment:

```bash
vlt index video_nlf.h5 video_wilor.h5 --eaf video.eaf --tier Segmentation \
    -l bsl --eaf-out video.eaf
```

If the `.eaf` file already exists, VLT updates it in place, so you can pass
the same file as `--eaf`. If the file already has an `Index` tier, VLT
replaces it, so running the command again does not duplicate annotations.

See the [CLI reference](../api/cli.md#index) for every option.

## Python API

### From H5 files

`get_index_detector` returns a cached, loaded detector: the model loads once
per `(name, language, weights_dir, device, threshold)`, and later calls reuse
it. `predict_segments` reads the segments straight out of the H5 files:

```python
from vlt.indexing import get_index_detector

detector = get_index_detector(language="bsl")

preds = detector.predict_segments(
    "video_nlf.h5", "video_wilor.h5",
    segments=[(10, 34), (40, 58)],   # inclusive (start_frame, end_frame)
    batch_size=64,
)

for (start, end), p in zip([(10, 34), (40, 58)], preds):
    print(start, end, p.label, round(p.probability, 3))
```

Each result is an `IndexPrediction` with these fields:

| Field | Type | Meaning |
|-------|------|---------|
| `label` | `str` | `"index"` or `"lexical"` (also exported as `INDEX` / `LEXICAL`) |
| `probability` | `float` | p(index) |
| `threshold` | `float` | The decision threshold that was used |
| `is_index` | `bool` | `label == "index"` |

`segments` can also contain `vlt.data.core.Segment` objects (start and end in
seconds), which are converted to frames using the NLF file's `fps`.

### Using `vlt segment` output

`vlt segment -f json` writes `start_frame` / `end_frame` fields, and their
convention (inclusive end) is the one IPN expects, so you can pass them
straight through:

```python
import json

data = json.load(open("segments.json"))
video = next(iter(data.values()))          # single-video file
segments = [(s["start_frame"], s["end_frame"]) for s in video["segments"]]

preds = detector.predict_segments("video_nlf.h5", "video_wilor.h5", segments)
```

For a multi-person recording, the segments are under
`video["persons"][<person id>]["segments"]`. Pass the same id as `person_id`
(see [Multi-person recordings](#multi-person-recordings)).

### From your own keypoints

If you already have keypoint arrays (numpy or torch), call `predict` or
`predict_batch` directly:

```python
pred = detector.predict(body, right, left)
# body:  (T, 55, 3) SMPL-X joints3d
# right: (T, 21, 3) WiLoR right-hand keypoints
# left:  (T, 21, 3) WiLoR left-hand keypoints

# Many segments: (body, right, left) tuples or {"body", "right", "left"} dicts,
# from a list or a generator. Results come back in input order.
preds = detector.predict_batch(segments, batch_size=64)

# Probabilities only
probs = detector.predict_proba_batch(segments, batch_size=64)
```

Each hand stream must have at least as many frames as the body stream.

### Loading many segments from one video

`predict_segments` reads each H5 file once per call. If you want the raw
keypoints, or you load segments in several passes, use `VideoPoses` so the
files are read only once:

```python
from vlt.indexing import VideoPoses

poses = VideoPoses("video_nlf.h5", "video_wilor.h5")
body, right, left = poses.segment(10, 34)       # inclusive frame range
print(poses.fps, body.shape, right.shape)
```

To load a single segment, `load_segment(nlf_h5, wilor_h5, start, end)` is a
one-off shortcut.

### Changing the threshold

The default threshold (0.5) is stored with the weights. You can override it
per detector or per call:

```python
detector = get_index_detector(language="bsl", threshold=0.7)
pred = detector.predict(body, right, left, threshold=0.3)   # this call only
```

On the CLI, pass `--threshold 0.7`.

## Things to Know

**Frame ranges are inclusive** at both ends. This matches
`vlt.segmentation.postprocess.extract_segments` and the
`start_frame` / `end_frame` fields that `vlt segment` writes. When you
convert seconds to frames, `frames_from_seconds` treats the end time as
`(last_frame + 1) / fps`, which matches ELAN and `Segment`.

**Missing detections** in individual frames are filled by holding the
nearest valid frame. If a hand has no detection anywhere in a segment (a
one-handed sign, or a resting hand out of frame), it is filled with zeros and
a warning is logged.

**Segments with no body detection** in any of their frames can't be
classified. The CLI skips them with a warning and reports how many were
skipped. `predict_segments` raises a `ValueError` instead.

### Multi-person recordings

In a multi-person recording, `--person-id` (CLI) or `person_id=` (Python)
picks the signer to classify. On the CLI, the id selects both that person's
segments in a multi-person `vlt segment` JSON (whose `persons` keys are
person ids) and their H5 detections. If you don't give an id, VLT uses the
primary signer recorded in the NLF file.

## Weights

VLT looks for the weight folders (`config.json` + `model.safetensors`) in
this order:

1. An explicit `weights_dir` (`get_index_detector(weights_dir=...)` or
   `IndexDetectorConfig.weights_dir`)
2. `VLT_IPN_DIR`: a folder that contains `ipn-b/` and `ipn-m/` subfolders
3. The VLT weights cache. Any missing file is downloaded from HuggingFace
   Hub, including files left out by an interrupted download.

```bash
export VLT_IPN_DIR=/path/to/ipn    # contains ipn-b/ and ipn-m/
```

## Next Steps

- [Indexing API reference](../api/indexing.md): every class and function in
  `vlt.indexing`
- [ELAN Annotation Files](elan.md): work with the `Index` tier alongside your
  other annotations
- [Extending VLT](../extending.md#new-index-detection-backend): add your own
  index-detection backend
