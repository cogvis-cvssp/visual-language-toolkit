# Command Line Interface

SLTK provides a comprehensive CLI for the full pipeline — from pose extraction to ELAN output — without writing any Python.

The subcommand reference below is hand-maintained because the CLI is built with
`argparse`; the programmatic entry point is `sltk.cli.main:main` (installed as the
`sltk` console script). To add a subcommand, edit `sltk/cli/main.py`.

::: sltk.cli.main
    options:
      members:
        - main

## Installation

The `sltk` command is installed automatically:

```bash
pip install signlangtk
sltk --version
```

---

## pipeline

Run the complete extraction → segmentation → NMS → ELAN pipeline in a single command.

```bash
# Full pipeline: all three extractors + segmentation + NMS
sltk pipeline video.mp4 -o output/
# → output/video.eaf  (10+ annotation tiers)

# Skip body extraction for speed (hands + face only)
sltk pipeline video.mp4 -o output/ --skip-nlf

# Skip NMS detection (segmentation only)
sltk pipeline video.mp4 -o output/ --skip-nms

# Skip everything except extraction
sltk pipeline video.mp4 -o output/ --skip-nms --skip-segment
```

**Options:**

| Option | Description |
|--------|-------------|
| `-o, --output` | Output directory (required) |
| `--skip-nlf` | Skip NLF body extraction |
| `--skip-nms` | Skip non-manual signal detection |
| `--skip-segment` | Skip sign segmentation |
| `--device` | CUDA device (default: `cuda:0`) |

**What it produces:**

```
output/
├── video_wilor.h5       # 3D hand keypoints + MANO rotations
├── video_nlf.h5         # 55-joint SMPL-X body pose
├── video_teaser.h5      # FLAME face parameters
└── video.eaf            # Multi-tier ELAN annotation file
```

---

## extract

Extract pose data from video using a specific backend.

```bash
# WiLoR — 3D hand reconstruction
sltk extract wilor video.mp4 -o video_wilor.h5

# NLF — full-body SMPL-X
sltk extract nlf video.mp4 -o video_nlf.h5

# TEASER — FLAME face parameters
sltk extract teaser video.mp4 -o video_teaser.h5

# MediaPipe — lightweight CPU-only holistic
sltk extract mediapipe video.mp4 -o video_mediapipe.h5

# With options
sltk extract wilor video.mp4 -o video_wilor.h5 \
    --device cuda:1 \
    --batch-size 64
```

**Positional arguments:**

| Argument | Description |
|----------|-------------|
| `backend` | Extraction backend: `wilor`, `nlf`, `teaser`, `mediapipe` |
| `video` | Input video file |

**Options:**

| Option | Description |
|--------|-------------|
| `-o, --output` | Output H5 file path (required) |
| `--device` | CUDA device (default: `cuda:0`) |
| `--batch-size` | Frames per GPU batch |

---

## segment

Detect sign boundaries from WiLoR hand features.

```bash
# From H5 file → ELAN
sltk segment video_wilor.h5 -o segments.eaf -f elan --video video.mp4

# From H5 file → JSON
sltk segment video_wilor.h5 -o segments.json -f json

# From video directly (auto-extracts WiLoR first)
sltk segment video.mp4 -o segments.eaf -f elan
```

**Options:**

| Option | Description |
|--------|-------------|
| `-o, --output` | Output file path (required) |
| `-f, --format` | Output format: `elan` or `json` (default: `json`) |
| `--video` | Source video to link in ELAN output |
| `--fps` | Video frame rate (default: auto-detect from H5) |

---

## nms

Detect non-manual signals (blinks, head nods, mouth movements, etc.) from TEASER face data.

```bash
# All NMS detectors
sltk nms video_teaser.h5 -o nms_output/

# With NLF data for gaze detection
sltk nms video_teaser.h5 -o nms_output/ --smpl video_nlf.h5

# Specific detectors only
sltk nms video_teaser.h5 -o nms_output/ --detectors blink,nod,shake
```

**Options:**

| Option | Description |
|--------|-------------|
| `-o, --output` | Output directory (required) |
| `--smpl` | NLF H5 file for gaze detection |
| `--detectors` | Comma-separated detector list (default: all) |
| `--format` | Output formats: `elan`, `json`, `csv` (default: `elan`) |
| `--video` | Source video to link in ELAN output |

**Output:**

```
nms_output/
├── video_teaser_nms.eaf   # ELAN file with NMS tiers
└── video_teaser_nms.json  # JSON with blink and NMS event details
```

---

## index

Classify sign segments as index (pointing) or lexical signs with the Index
Proposal Network (IPN). Needs `pip install "signlangtk[indexing]"` (torch >= 2.9).
See the [Index Detection tutorial](../tutorials/indexing.md).

```bash
# Segments from a `sltk segment -f json` file
sltk index video_nlf.h5 video_wilor.h5 -s segments.json -l bsl -o index.json

# Segments from an ELAN tier
sltk index video_nlf.h5 video_wilor.h5 --eaf video.eaf --tier Segmentation -l dgs

# Also write an "Index" ELAN tier
sltk index video_nlf.h5 video_wilor.h5 -s segments.json -l bsl --eaf-out video.eaf
```

**Arguments:** `NLF_H5` (body poses from `sltk extract nlf`) and `WILOR_H5`
(hand poses from `sltk extract wilor`).

**Options:**

| Option | Description |
|--------|-------------|
| `-s, --segments` | Segments JSON from `sltk segment -f json`, or a bare list of `{start_frame, end_frame}` dicts |
| `--eaf` | Read segments from an ELAN file instead of `--segments` (give exactly one of the two) |
| `--tier` | ELAN tier to read with `--eaf` (only needed if the file has more than one tier) |
| `--video-key` | Which video's entry to use in a multi-video `--segments` JSON |
| `--person-id` | Signer to classify in a multi-person recording: selects both their segments and their H5 detections (default: primary signer in the NLF file) |
| `-l, --language` | `bsl` or `dgs`, which selects the model (required) |
| `--threshold` | Index-probability decision threshold (default: value stored with the weights, 0.5) |
| `-d, --device` | Torch device (default: `auto`) |
| `-b, --batch-size` | Inference batch size (default: `8`) |
| `-o, --output` | Output JSON path (default: `<nlf stem>_index.json` next to the NLF file) |
| `--eaf-out` | Also write an `Index` tier to this `.eaf` file. Updates the file in place if it exists and replaces any existing `Index` tier |

**Output:** a JSON list with one entry per classified segment:

```json
[{"start_frame": 10, "end_frame": 34, "label": "index", "probability": 0.97, "threshold": 0.5}]
```

Segments with no body detection anywhere in their frames are skipped with a
warning. A hand that is missing for a whole segment is filled with zeros.

---

## spot

Match detected segments to a dictionary of known signs using SignRep or
SignMatch embeddings.

```bash
sltk spot video.mp4 \
    --segments segments.json \
    --dictionary /data/dictionaries/bsldict/signrep/ \
    -o spotted.eaf
```

**Options:**

| Option | Description |
|--------|-------------|
| `--segments` | JSON file with segment boundaries |
| `--dictionary` | Directory of .npz dictionary files, or of dictionary videos (embedded on the fly) |
| `-o, --output` | Output ELAN file |
| `--top-k` | Number of top matches per segment (default: 10) |
| `--spotter` | Spotter backend: `signrep` (default) or `signmatch` |
| `--embedder` | Embedder backend (default: the spotter's own) |
| `--stride` | Frames between windows (default: 4 for signrep, 16 for signmatch) |

```bash
sltk spot video.mp4 -s segments.json -D dictionary_videos/ --spotter signmatch
```

See [Matching Dictionary Signs with SignMatch](../tutorials/signmatch.md).

---

## convert

Convert poses between formats.

```bash
# Convert MediaPipe to H5
sltk convert input.npy output.h5 --from mediapipe --to h5

# Specify frame rate
sltk convert input.npy output.h5 --from mediapipe --to h5 --fps 30.0
```

**Options:**

| Option | Description |
|--------|-------------|
| `--from` | Source pose format (required) |
| `--to` | Target pose format (required) |
| `--fps` | Frames per second (default: 25.0) |

---

## evaluate

Evaluate predictions against ground truth.

```bash
# Segmentation evaluation
sltk evaluate predictions.eaf references.eaf --task segmentation

# Translation evaluation (default: BLEU-1 through BLEU-4 + ROUGE-L)
sltk evaluate predictions.txt references.txt --task translation

# Translation with specific metrics
sltk evaluate preds.txt refs.txt --task translation -m bleu4 -m chrf -m ter -m meteor

# Production (pose) evaluation
sltk evaluate pred.h5 ref.h5 --task production
sltk evaluate pred.h5 ref.h5 --task production -m mpjpe -m pck --pck-threshold 0.1

# Save results to JSON
sltk evaluate preds.eaf refs.eaf --task segmentation -o results.json

# Adjust boundary tolerance
sltk evaluate preds.eaf refs.eaf --task segmentation --tolerance 0.2
```

**Options:**

| Option | Description |
|--------|-------------|
| `--task` | Evaluation task: `translation`, `segmentation`, or `production` (required) |
| `-m, --metrics` | Metrics to compute (repeatable). See below for available names. |
| `-o, --output` | Output JSON file for results |
| `--tolerance` | Boundary tolerance in seconds (segmentation only, default: 0.1) |
| `--pck-threshold` | PCK distance threshold (production only, default: 0.05) |
| `--encoding` | File encoding for text files (default: utf-8) |

**Available metric names:**

| Task | Metrics |
|------|---------|
| `translation` | `bleu1`, `bleu2`, `bleu3`, `bleu4`, `rouge_l`, `chrf`, `ter`, `meteor`, `bleurt`, `bertscore` |
| `production` | `mpjpe`, `pa_mpjpe`, `pck`, `dtw_mje`, `ape_mean` |

**Output example (segmentation):**

```
Results:
  boundary_f1: 0.8523
  boundary_precision: 0.8765
  boundary_recall: 0.8294
  mean_iou: 0.7845
```

**Output example (production):**

```
Results:
  mpjpe: 0.0423
  pa_mpjpe: 0.0312
  pck: 0.7845
```

---

## to-elan

Export segments to ELAN format.

```bash
# Basic export
sltk to-elan segments.json -o output.eaf

# Link to video and set tier name
sltk to-elan segments.json -o output.eaf --video source.mp4 --tier Gloss
```

**Input format (JSON):**

```json
[
  {"start": 0.0, "end": 1.5, "label": "HELLO"},
  {"start": 1.5, "end": 3.0, "label": "WORLD"}
]
```

**Options:**

| Option | Description |
|--------|-------------|
| `-o, --output` | Output .eaf file (required) |
| `--video` | Source video to link |
| `--tier` | ELAN tier name (default: `"default"`) |

---

## from-elan

Import segments from ELAN format.

```bash
# View tiers and segment counts
sltk from-elan annotations.eaf

# Export specific tiers to JSON
sltk from-elan annotations.eaf --tier Gloss --tier Translation -o segments.json
```

**Options:**

| Option | Description |
|--------|-------------|
| `-o, --output` | Output JSON file |
| `--tier` | Tiers to extract (repeatable) |

---

## Unified-annotation commands

These commands convert raw third-party dataset annotations into SLTK's
dataset-agnostic *unified annotation JSON* and inspect the result. (Distinct
from `to-elan` / `from-elan`, which work with single `.eaf` files.)

### convert-annotations

Convert a raw dataset's annotations to unified JSON, then (by default) build a
`manifest.json`.

```bash
sltk convert-annotations wlasl --source raw/wlasl/ --output unified/wlasl/
sltk convert-annotations bslcp --source raw/bslcp/ --output unified/bslcp/ --format elan
```

**Argument:** `dataset` — dataset name (e.g. `wlasl`, `how2sign`, `bslcp`).

**Options:**

| Option | Description |
|--------|-------------|
| `-s, --source` | Source directory with raw annotations (required) |
| `-o, --output` | Output directory for unified annotations (required) |
| `-f, --format` | Source format (auto-detected if omitted; see `annotation-formats`) |
| `--generate-manifest / --no-manifest` | Build `manifest.json` after conversion (default: on) |

### validate-annotations

Validate one unified annotation JSON file or a whole directory.

```bash
sltk validate-annotations unified/wlasl/
sltk validate-annotations unified/wlasl/00001.json --strict
```

**Argument:** `path` — a JSON file or directory.
**Option:** `--strict / --no-strict` — full JSON-schema validation (needs `jsonschema`).

### generate-manifest

(Re)build a `manifest.json` index for a unified annotation directory.

```bash
sltk generate-manifest unified/wlasl/ --dataset wlasl
```

**Argument:** `annotation_dir`.
**Options:** `-d, --dataset` (required), `-f, --format` (original source format).

### annotation-formats

List the annotation formats `convert-annotations` understands (backed by
`list_converters()`).

```bash
sltk annotation-formats
```

### annotation-info

Summarise a unified annotation file, a `manifest.json`, or a directory.

```bash
sltk annotation-info unified/wlasl/manifest.json
sltk annotation-info unified/wlasl/00001.json
```

**Argument:** `path`.

---

## info

Show information about a pose H5 or ELAN file.

```bash
sltk info video_wilor.h5
sltk info annotations.eaf
```

**Output example (H5):**

```
H5 File: video_wilor.h5
  Format: wilor
  Frames: 2500
  Detections: 857
  FPS: 25.0
```

**Output example (ELAN):**

```
ELAN File: annotations.eaf
  Tiers: Segmentation, BLINK, HEAD-NOD, HEAD-SHAKE
  Total segments: 43
    Segmentation: 12 segments
    BLINK: 15 segments
    HEAD-NOD: 8 segments
    HEAD-SHAKE: 8 segments
```

---

## formats

List supported pose formats.

```bash
sltk formats
```

---

## Usage Examples

### Full Pipeline (One Command)

```bash
sltk pipeline recording.mp4 -o output/
# Creates: output/recording_wilor.h5, output/recording_teaser.h5,
#          output/recording_nlf.h5, output/recording.eaf
```

### Step-by-Step Processing

```bash
# 1. Extract poses
sltk extract wilor recording.mp4 -o poses/recording_wilor.h5
sltk extract teaser recording.mp4 -o poses/recording_teaser.h5

# 2. Segment signs
sltk segment poses/recording_wilor.h5 -o segments/recording.eaf \
    -f elan --video recording.mp4

# 3. Detect non-manual signals
sltk nms poses/recording_teaser.h5 -o nms/ --video recording.mp4

# 4. Classify index (pointing) vs lexical signs (needs NLF + WiLoR poses)
sltk extract nlf recording.mp4 -o poses/recording_nlf.h5
sltk segment poses/recording_wilor.h5 -o segments/recording.json -f json
sltk index poses/recording_nlf.h5 poses/recording_wilor.h5 \
    -s segments/recording.json -l bsl -o index/recording.json
```

### Batch Processing

```bash
# Extract all videos in a directory
for f in videos/*.mp4; do
    stem=$(basename "${f%.mp4}")
    sltk extract wilor "$f" -o "poses/${stem}_wilor.h5"
    sltk extract teaser "$f" -o "poses/${stem}_teaser.h5"
done

# Segment all
for f in poses/*_wilor.h5; do
    stem=$(basename "${f%_wilor.h5}")
    sltk segment "$f" -o "segments/${stem}.eaf" -f elan --video "videos/${stem}.mp4"
done
```

---

## Environment Variables

```bash
# Skip weight download confirmation
export SLTK_AUTO_DOWNLOAD=1

# Override weight cache location
export SLTK_WEIGHTS_DIR=/path/to/weights

# Per-model weight overrides
export SLTK_WILOR_CHECKPOINT=/path/to/wilor_final.ckpt
export SLTK_NLF_MODEL=/path/to/nlf_model.torchscript
export SLTK_SIGNREP_CHECKPOINT=/path/to/signrep.pt
export SLTK_SEGMENTOR_V2_CHECKPOINT=/path/to/segmentor.ckpt
export SLTK_IPN_DIR=/path/to/ipn            # contains ipn-b/ and ipn-m/
```

---

## Exit Codes

| Code | Description |
|------|-------------|
| 0 | Success |
| 1 | General error |
| 2 | Invalid arguments |

---

## Help

```bash
sltk --help
sltk pipeline --help
sltk extract --help
sltk segment --help
sltk nms --help
```
