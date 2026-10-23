# Sign Segmentation

This tutorial covers automatic sign boundary detection using SLTK's Transformer-based segmenter. The model reads WiLoR hand features and predicts per-frame BIO labels to identify where individual signs begin and end.

## How It Works

```
WiLoR H5 file
    │
    ├─ seg.load_features() ─► (T, 192) MANO axis-angle features
    │
    ├─ seg.predict() ──────► (T,) BIO labels: 0=OUT, 1=IN_SIGN, 2=BEGIN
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

Run the segmenter on a file (or directory), then write the predictions to ELAN
or JSON:

```python
from sltk.segmentation import get_segmenter, save_predictions, OutputFormat

seg = get_segmenter("transformer")          # cached; loads the checkpoint once

# Single file → ELAN
preds = seg.run_h5("video_wilor.h5")        # {video_name: (T,) BIO tensor}
save_predictions(preds, "video_segments.eaf", OutputFormat.ELAN,
                 fps=25.0, media_path="video.mp4")

# Single file → JSON
preds = seg.run_h5("video_wilor.h5")
save_predictions(preds, "video_segments.json", OutputFormat.JSON, fps=25.0)

# Entire directory (run_h5 accepts a directory of *.h5)
preds = seg.run_h5("/data/poses/")
save_predictions(preds, "/data/segments/", OutputFormat.JSON, fps=25.0)
```

`run_h5()` returns a `dict[str, torch.Tensor]` mapping video names to prediction
tensors. `get_segmenter("transformer")` returns a process-wide cached instance
keyed on `(name, checkpoint, device)`, so repeated calls reuse the loaded model.
`"transformer"` is the default backend; `list_segmenters()` lists registered
ones.

The same flow is available from the CLI, with `--segmenter` selecting the
backend (defaults to `transformer`):

```bash
sltk segment video_wilor.h5 -o video_segments.eaf -f elan --video video.mp4 --segmenter transformer
```

### Low-Level API

For more control, drive the segmenter's `load_features` / `predict` directly:

```python
from sltk.segmentation import get_segmenter
from sltk.segmentation.postprocess import extract_segments

seg = get_segmenter("transformer")  # cached; loads checkpoint once

# 1. Load WiLoR H5 → 192-dim features (torch.Tensor)
features = seg.load_features("video_wilor.h5")
print(f"Features: {features.shape}")  # (num_frames, 192)

# 2. Run the Transformer model
labels = seg.predict(features)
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
    doc.add_segment("Segmentation", start_frame / fps, (end_frame + 1) / fps, "SIGN")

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
from sltk.segmentation import get_segmenter
from sltk.segmentation.postprocess import extract_segments
from sltk.io.elan_roundtrip import ElanDocument

seg = get_segmenter("transformer")
h5_dir = Path("poses/")
output_dir = Path("segments/")
output_dir.mkdir(exist_ok=True)

for h5_file in sorted(h5_dir.glob("*_wilor.h5")):
    stem = h5_file.stem.replace("_wilor", "")

    features = seg.load_features(str(h5_file))
    labels = seg.predict(features)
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

The segmenter checkpoint (~180 MB) is downloaded from HuggingFace Hub on first use (with confirmation prompt). Override with the `SLTK_SEGMENTER_CHECKPOINT` environment variable (resolved by `TransformerSegmenterConfig.__post_init__` when `checkpoint_path` is `None`), or pass `get_segmenter("transformer", config=TransformerSegmenterConfig(checkpoint_path="my.ckpt"))`. Set `SLTK_AUTO_DOWNLOAD=1` to skip the prompt.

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
4. [Classify index signs](indexing.md) — label each segment as index (pointing) or lexical
