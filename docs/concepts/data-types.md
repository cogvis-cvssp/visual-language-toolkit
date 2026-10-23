# Core Data Types

Everything in SLTK flows through a small set of data structures. Loaders
convert *to* them, tools consume them, and exporters serialise *from* them.
Learn these five and the rest of the toolkit reads the same everywhere.

| Type | Lives in | What it is |
|------|----------|------------|
| [`PoseSequence`](#posesequence) | `sltk.data.core` | A `(T, N, C)` array of keypoints/parameters over time |
| [`Segment`](#segment-and-segmentlist) / [`SegmentList`](#segment-and-segmentlist) | `sltk.data.core` | Labelled temporal intervals (a sign, a blink, a gloss) |
| [`Sample`](#sample) | `sltk.data.core` | One dataset item (video + poses + segments + text) |
| [`DetectionSequence`](#detectionsequence-and-detection) / [`Detection`](#detectionsequence-and-detection) | `sltk.io.detections` | The dense, per-frame detection container read from extractor H5 |
| [`ExtractionResult`](#extractionresult-and-extractionconfig) / [`ExtractionConfig`](#extractionresult-and-extractionconfig) | `sltk.extraction.base` | The return value and the settings of an extractor run |

The first three are re-exported from the top level:

```python
from sltk import PoseSequence, Segment, SegmentList, Sample
```

---

## `PoseSequence`

The canonical pose container. A single `(T, N, C)` numpy array — `T` frames,
`N` keypoints, `C` coordinates — plus `fps`, a `format` id, optional
`confidence`, and free-form `metadata`.

```python
from sltk import PoseSequence
import numpy as np

poses = PoseSequence(
    data=np.zeros((300, 42, 3), dtype=np.float32),  # 300 frames, 42 hand keypoints, xyz
    fps=25.0,
    format="wilor",
)

poses.num_frames     # 300
poses.num_keypoints  # 42
poses.num_coords     # 3
poses.duration       # 12.0  (seconds)
poses.shape          # (300, 42, 3)
```

**Slicing returns a copy, never a view** — mutating a slice can never corrupt
the parent sequence:

```python
clip   = poses[10:50]                 # frames 10–49 as a new PoseSequence
last   = poses[-1]                    # a 1-frame PoseSequence
window = poses.slice_time(0.5, 1.5)   # by seconds
```

Frame/time conversions and format round-trips:

```python
poses.frame_to_time(75)     # 3.0
poses.time_to_frame(3.0)    # 75

PoseSequence.load("hands.h5", format="wilor", fps=25.0)   # read
poses.save("hands.h5")                                     # write
poses.to_format("smplx")                                   # relabel/convert
poses.numpy()                                              # raw (T, N, C) array
```

!!! note "Validation"
    `__post_init__` enforces a positive, finite `fps` and a 2-D/3-D `data`
    array, warns on NaNs, and (if `strict_validation=True`) raises once the NaN
    ratio exceeds `nan_threshold` (default 5%). Confidence outside `[0, 1]` is
    warned, not rejected.

See the [Data API reference](../api/data.md) for every method.

---

## `Segment` and `SegmentList`

A `Segment` is a labelled time interval in **seconds**. A `SegmentList` is an
ordered, list-like collection of them — the lingua franca for signs, glosses,
blinks, and any other annotation tier.

```python
from sltk import Segment, SegmentList

seg = Segment(start=1.5, end=2.3, label="HELLO", tier="Gloss", confidence=0.91)
seg.duration   # 0.8
seg.midpoint   # 1.9
seg.overlaps(Segment(2.0, 3.0))      # True
seg.iou(Segment(2.0, 3.0))           # intersection-over-union
seg.to_frames(fps=25.0)              # (37, 57)
Segment.from_frames(37, 57, fps=25.0)
```

!!! note "Seconds vs. frame indices"
    Times are right-open: a segment covers `[start, end)`. Frame ranges
    (`start_frame`, `end_frame` on segmentation tuples, `BlinkEvent`, `NMSEvent`,
    spotting results) are **inclusive** of the last frame. Convert with
    `start = start_frame / fps` and `end = (end_frame + 1) / fps`, so a one-frame
    event at frame 10 spans `10/fps` to `11/fps`. This is what the segmentation
    JSON/ELAN output (`end_sec`, `end_ms`) does. Note that `Segment.from_frames`
    and `Segment.to_frames` do plain `frame / fps` and `int(t * fps)`, so pass
    them `end_frame + 1` for an inclusive frame range.

`end` may be `inf` ("until end of video"); `start`/`end`/`confidence` are
validated in `__post_init__`.

`SegmentList` supports `len`, iteration, and slicing (slicing returns a
`SegmentList`), plus filtering, aggregates, and I/O:

```python
segments = SegmentList([
    Segment(0.0, 1.0, "A", tier="Gloss"),
    Segment(1.5, 2.0, "B", tier="Gloss"),
])

# Filter (each returns a new SegmentList)
segments.filter_by_tier("Gloss")
segments.filter_by_label(["A", "B"])
segments.filter_by_confidence(0.8)
segments.filter_by_duration(min_duration=0.3)

# Aggregate
segments.tiers           # ['Gloss']
segments.unique_labels   # ['A', 'B']
segments.total_duration  # 1.5
segments.span            # (0.0, 2.0)

# I/O
segments.to_elan("out.eaf", video_path="clip.mp4")
SegmentList.from_elan("in.eaf")
segments.to_dataframe()   # pandas (optional dependency)
```

---

## `Sample`

A unified dataset item. Datasets populate only the fields they have; everything
else stays `None`. This is what `dataset[i]` yields from any
[built-in loader](../datasets/overview.md).

```python
from sltk.data.datasets import WLASLDataset

dataset = WLASLDataset(root="/path/to/wlasl", split="train", num_classes=100)
sample = dataset[0]

sample.id            # unique id
sample.video_path    # Path | None
sample.poses         # PoseSequence | None
sample.segments      # SegmentList | None
sample.glosses       # list[str] | None
sample.text          # sentence translation | None
sample.signer_id     # str | None

sample.has_poses(), sample.has_video(), sample.has_segments(), sample.has_text()
sample.duration      # from poses, else from segments span
```

---

## `DetectionSequence` and `Detection`

When an extractor writes an H5 file, you read it back as a `DetectionSequence`
(from `sltk.io.detections`, re-exported from `sltk.io`). This is the **dense,
per-frame view of raw model output** — *before* it is flattened into a
`PoseSequence`. It is the right type when you care about *which* detection
(left vs. right hand, which person) a keypoint belongs to.

```python
from sltk.io import load_detections

det = load_detections("recording_wilor.h5")   # one call for ANY extractor
det.num_frames        # 300
det.num_detections    # 2   (max hands in any frame; the fixed "slot" count, D)
det.keypoint_format   # 'mano_21'
det.counts            # (T,) real detections per frame

# Index by frame -> list[Detection] (zero-padded slots are skipped)
for d in det[100]:
    d.slot            # 0 or 1
    d.handedness      # 0=left, 1=right, -1/None=n/a
    d.keypoints_3d    # (21, 3)
    d.box             # (4,) xyxy or None
    d.params          # {'mano/global_orient': ..., 'mano/betas': ...}
```

A `DetectionSequence` also exposes the **raw dense arrays** (`keypoints_2d`,
`keypoints_3d`, `boxes`, `valid`, `handedness`, `params[...]`), each with
leading axes `(num_frames, num_detections, …)`, and a `valid` `(T, D)` boolean
mask marking real vs. padded slots.

Flatten the detection axis into the keypoint axis to get a `PoseSequence` for
`(T, N, C)` consumers:

```python
poses = det.to_pose_sequence()   # WiLoR both-hands -> PoseSequence (T, 42, 3)
```

`DetectionSequence` vs. `PoseSequence`, in one line: **`DetectionSequence`
keeps detections separate (`(T, D, K, C)` + `valid`); `PoseSequence` is the
flattened `(T, N, C)` array the segmenter, metrics, and visualisers expect.**
The full on-disk schema is documented in
[I/O › Unified Detection Schema](../api/io.md#unified-detection-schema).

---

## `ExtractionResult` and `ExtractionConfig`

Every extractor takes an `ExtractionConfig` (or a backend-specific subclass)
and returns an `ExtractionResult`.

`ExtractionConfig` holds the run settings shared by all backends:

```python
from sltk.extraction.base import ExtractionConfig

cfg = ExtractionConfig(
    device="auto",            # resolved to "cuda:0"/"cpu" in __post_init__
    batch_size=32,
    confidence_threshold=0.5,
    compress=True,            # LZ4 (or gzip fallback) when writing H5
    verbose=True,
)
```

Each backend subclasses it to add model-specific knobs (e.g.
`WiLoRConfig.img_batch_size`). See the
[Extraction API](../api/extraction.md).

`ExtractionResult` is what comes back:

```python
from sltk.extraction import WiLoRExtractor

with WiLoRExtractor() as ext:
    result = ext.extract_from_video("clip.mp4", "clip_wilor.h5")

result.poses          # PoseSequence | None
result.num_frames     # frames in the source video
result.num_detections # frames with at least one detection
result.fps
result.metadata       # {'source_video', 'video_info', 'extractor', ...}
result.errors         # list[str] — non-empty means it (partly) failed
result.success        # poses is not None AND errors is empty
```

!!! warning "Failures don't raise"
    Extractors capture problems in `result.errors` rather than raising, so a
    bad video in a batch doesn't abort the whole run. **Always check
    `result.success`** before using `result.poses`.

---

## Where to go next

- **[Runners](runners.md)** — how these types are produced and consumed by the
  extractor, segmenter, NMS, and embedding pipelines.
- **[Data API reference](../api/data.md)** — full method listings for
  `PoseSequence` / `Segment` / `SegmentList` / `Sample`.
- **[I/O reference](../api/io.md)** — `load_detections`, the H5 schema, ELAN,
  and converters.
