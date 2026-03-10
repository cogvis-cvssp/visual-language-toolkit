# Sign Segmentation

This tutorial covers automatic sign boundary detection using SLTK's Transformer-based segmenter. The model reads WiLoR hand features and predicts per-frame BIO labels to identify where individual signs begin and end.

## How It Works

```
WiLoR H5 file
    │
    ├─ h5_to_features() ──► (T, 192) MANO axis-angle features
    │
    ├─ runner.predict() ──► (T,) BIO labels: 0=OUT, 1=IN_SIGN, 2=BEGIN
    │
    └─ extract_segments() ─► [(start_frame, end_frame), ...]
```

The 192-dim feature vector is computed by converting MANO rotation matrices to axis-angle representation and concatenating both hands (2 hands x 16 joints x 6 params = 192).

## Prerequisites

You need WiLoR H5 files. See the [extraction tutorial](extraction.md) for how to produce them:

```python
from sltk.extraction.wilor import WiLoRExtractor

with WiLoRExtractor() as ext:
    ext.load_model()
    ext.extract_from_video("video.mp4", "video_wilor.h5")
```

## Quick Start

### High-Level API

Segment a file (or directory) directly to ELAN or JSON output:

```python
from sltk.segmentation.runner import segment_h5
from sltk.segmentation.output import OutputFormat

# Single file → ELAN
segment_h5(
    "video_wilor.h5",
    output_path="video_segments.eaf",
    output_format=OutputFormat.ELAN,
    fps=25.0,
    media_path="video.mp4",
)

# Single file → JSON
segment_h5(
    "video_wilor.h5",
    output_path="video_segments.json",
    output_format=OutputFormat.JSON,
    fps=25.0,
)

# Entire directory
segment_h5(
    "/data/poses/",
    output_path="/data/segments/",
    output_format=OutputFormat.JSON,
    fps=25.0,
)
```

`segment_h5()` returns a `dict[str, torch.Tensor]` mapping video names to prediction tensors.

### Low-Level API

For more control, use the individual functions:

```python
from sltk.segmentation.runner import get_runner
from sltk.segmentation.h5_loader import h5_to_features
from sltk.segmentation.postprocess import extract_segments

# 1. Load WiLoR H5 → 192-dim features (torch.Tensor)
features = h5_to_features("video_wilor.h5")
print(f"Features: {features.shape}")  # (num_frames, 192)

# 2. Run the Transformer model
runner = get_runner()  # singleton, loads checkpoint once
labels = runner.predict(features)
print(f"Labels: {labels.shape}")  # (num_frames,) with values 0, 1, 2

# 3. Extract segment boundaries
segments = extract_segments(labels)
print(f"Found {len(segments)} segments")
for start, end in segments[:5]:
    print(f"  Frame {start} - {end} ({(end-start)/25:.2f}s)")
```

## Understanding the Output

### BIO Labels

| Value | Label | Meaning |
|-------|-------|---------|
| 0 | OUT | Not in a sign (transition, rest) |
| 1 | IN_SIGN | Inside a sign |
| 2 | BEGIN | Start of a new sign |

### Segment Extraction

`extract_segments()` converts the label sequence into `(start_frame, end_frame)` tuples by finding BEGIN boundaries and grouping contiguous IN_SIGN frames.

### Post-Processing

Apply additional cleanup to the raw predictions:

```python
from sltk.segmentation.postprocess import extract_segments, merge_begin_tags, label_fixes

# Clean up label transitions (two-pass BIO correction)
labels = label_fixes(labels)

# Optionally merge BEGIN tags into IN
labels = merge_begin_tags(labels)

segments = extract_segments(labels)
```

`label_fixes()` accepts optional `min_segment_len` (default 2) and `min_start_len` (default 6) parameters.

## Writing Segments to ELAN

For more control over the ELAN output (e.g., adding segments alongside other tiers):

```python
from sltk.io.elan_roundtrip import ElanDocument

doc = ElanDocument.new(video_path="video.mp4")
doc.add_tier("Segmentation")

fps = 25.0
for start_frame, end_frame in segments:
    doc.add_segment("Segmentation", start_frame / fps, end_frame / fps, "SIGN")

doc.save("video_segments.eaf")
```

## JSON Output Format

When using `OutputFormat.JSON`:

```json
{
  "video_name": {
    "fps": 25.0,
    "num_frames": 3000,
    "segments": [
      {"start_frame": 12, "end_frame": 45, "start_sec": 0.48, "end_sec": 1.80},
      {"start_frame": 50, "end_frame": 82, "start_sec": 2.00, "end_sec": 3.28}
    ]
  }
}
```

## Batch Processing

Process a directory of WiLoR H5 files:

```python
from pathlib import Path
from sltk.segmentation.runner import get_runner
from sltk.segmentation.h5_loader import h5_to_features
from sltk.segmentation.postprocess import extract_segments
from sltk.io.elan_roundtrip import ElanDocument

runner = get_runner()
h5_dir = Path("poses/")
output_dir = Path("segments/")
output_dir.mkdir(exist_ok=True)

for h5_file in sorted(h5_dir.glob("*_wilor.h5")):
    stem = h5_file.stem.replace("_wilor", "")

    features = h5_to_features(str(h5_file))
    labels = runner.predict(features)
    segments = extract_segments(labels)

    doc = ElanDocument.new(video_path=f"videos/{stem}.mp4")
    doc.add_tier("Segmentation")
    for s, e in segments:
        doc.add_segment("Segmentation", s / 25.0, e / 25.0, "SIGN")
    doc.save(str(output_dir / f"{stem}.eaf"))

    print(f"{stem}: {len(segments)} segments")
```

## Evaluation

Compare predictions against ground-truth ELAN annotations:

```python
from sltk.metrics.segmentation import segmentation_metrics
from sltk.io import read_eaf

predictions = read_eaf("output/video_segments.eaf")
references = read_eaf("annotations/video_ground_truth.eaf")

results = segmentation_metrics(predictions, references, tolerance_sec=0.1)

print(f"Boundary Precision: {results['boundary_precision']:.3f}")
print(f"Boundary Recall:    {results['boundary_recall']:.3f}")
print(f"Boundary F1:        {results['boundary_f1']:.3f}")
print(f"Mean IoU:           {results['mean_iou']:.3f}")
```

## Model Checkpoint

The segmenter checkpoint (~180 MB) is downloaded from HuggingFace Hub on first use (with confirmation prompt). Override with `SLTK_SEGMENTOR_V2_CHECKPOINT` environment variable, or set `SLTK_AUTO_DOWNLOAD=1` to skip the prompt.

The model architecture is a 4-layer Transformer encoder with:
- Hidden size: 512
- Feed-forward size: 1024
- 4 attention heads
- Input: 25-frame windows of 192-dim features

## Next Steps

After segmentation:

1. [Spot glosses](similarity.md) — match segments to a dictionary of known signs
2. [Build a full ELAN file](full_pipeline.md) — combine segments with NMS and gloss tiers
3. [Detect NMS](nms.md) — add non-manual signal tiers
