# Command Line Interface

VLT provides a comprehensive CLI for the full pipeline — from pose extraction to ELAN output — without writing any Python.

The subcommand reference below is hand-maintained because the CLI is built with
`argparse`; the programmatic entry point is `vlt.cli.main:main` (installed as the
`vlt` console script). To add a subcommand, edit `vlt/cli/main.py`.

::: vlt.cli.main
    options:
      members:
        - main

## Installation

The `vlt` command is installed automatically:

```bash
pip install visual-language-toolkit
vlt --version
```

---

## pipeline

Run the complete extraction → segmentation → NMS → ELAN pipeline in a single command.

```bash
# Full pipeline: all three extractors + segmentation + NMS
vlt pipeline video.mp4 -o output/
# → output/video.eaf  (10+ annotation tiers)

# Skip body extraction for speed (hands + face only)
vlt pipeline video.mp4 -o output/ --skip-nlf

# Skip NMS detection (segmentation only)
vlt pipeline video.mp4 -o output/ --skip-nms

# Skip everything except extraction
vlt pipeline video.mp4 -o output/ --skip-nms --skip-segment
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
vlt extract wilor video.mp4 -o video_wilor.h5

# NLF — full-body SMPL-X
vlt extract nlf video.mp4 -o video_nlf.h5

# TEASER — FLAME face parameters
vlt extract teaser video.mp4 -o video_teaser.h5

# MediaPipe — lightweight CPU-only holistic
vlt extract mediapipe video.mp4 -o video_mediapipe.h5

# With options
vlt extract wilor video.mp4 -o video_wilor.h5 \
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
vlt segment video_wilor.h5 -o segments.eaf -f elan --video video.mp4

# From H5 file → JSON
vlt segment video_wilor.h5 -o segments.json -f json

# From video directly (auto-extracts WiLoR first)
vlt segment video.mp4 -o segments.eaf -f elan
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
vlt nms video_teaser.h5 -o nms_output/

# With NLF data for gaze detection
vlt nms video_teaser.h5 -o nms_output/ --smpl video_nlf.h5

# Specific detectors only
vlt nms video_teaser.h5 -o nms_output/ --detectors blink,nod,shake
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
Proposal Network (IPN). Needs `pip install "visual-language-toolkit[indexing]"` (torch >= 2.9).
See the [Index Detection tutorial](../tutorials/indexing.md).

```bash
# Segments from a `vlt segment -f json` file
vlt index video_nlf.h5 video_wilor.h5 -s segments.json -l bsl -o index.json

# Segments from an ELAN tier
vlt index video_nlf.h5 video_wilor.h5 --eaf video.eaf --tier Segmentation -l dgs

# Also write an "Index" ELAN tier
vlt index video_nlf.h5 video_wilor.h5 -s segments.json -l bsl --eaf-out video.eaf
```

**Arguments:** `NLF_H5` (body poses from `vlt extract nlf`) and `WILOR_H5`
(hand poses from `vlt extract wilor`).

**Options:**

| Option | Description |
|--------|-------------|
| `-s, --segments` | Segments JSON from `vlt segment -f json`, or a bare list of `{start_frame, end_frame}` dicts |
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

## retrieve

Look up isolated sign clips in a dictionary with SignSeek: each query is embedded
and the closest **glosses** are returned (a gloss scores its best-matching clip).
With `--segments`, gloss each segment of a continuous video instead.
Needs `pip install "visual-language-toolkit[signseek]"` and the SignSeek weights
(`VLT_SIGNSEEK_DIR`; see the [SignSeek reference](signseek.md#weights)).
Queries are pose files: a video is rejected with a pointer to `vlt extract rtmpose`
(or to [`vlt spot`](#spot) for SignRep and SignMatch). See
[Matching Signs to a Dictionary](../concepts/sign-matching.md).

```bash
vlt retrieve query.h5 -D dictionary/ -k 5
vlt retrieve queries/ -D dictionary/ --store dict_embeddings.h5 -o results.json
vlt retrieve query.h5 -D dict_embeddings.h5      # reuse a saved store
vlt retrieve video_rtmpose.h5 -D dict_embeddings.h5 -s video_segments.json --eaf-out video.eaf
```

**Arguments:** `QUERIES`, one or more pose H5 files or directories (searched
recursively): RTMPose files from `vlt extract rtmpose --kpt-thr 0.3`, or
SignSeek-format H5 files. One sign per file.

**Options:**

| Option | Description |
|--------|-------------|
| `-D, --dictionary` | Dictionary: pose H5 files or directories (repeatable), or a single saved store `.h5` (required) |
| `--gloss-csv` | `stem,gloss` CSV labelling the dictionary clips (default: the file stem without its numeric suffix, `HOUSE-12` → `HOUSE`, or SignSeek's trailing `_<n>`, `LOOK_2` → `LOOK`; a gloss ending in `-<digits>` such as `COVID-19` needs the CSV) |
| `-k, --top-k` | Glosses per query (default: `5`) |
| `--store` | Save the dictionary embeddings here and reuse them next time. Entries are re-embedded when a file or the weights change; the file is rewritten to match the dictionary |
| `--weights-dir` | Folder with `config.json` + `model.safetensors` (default: `$VLT_SIGNSEEK_DIR`) |
| `-d, --device` | Torch device (default: `auto`) |
| `--dtype` | Model precision: `fp32` (default), `bf16` or `fp16`. SignSeek's own retrieval evaluation runs in bf16. A saved `--store` is only reused with the same dtype |
| `-b, --batch-size` | Max clips per forward pass (default: `1`). Only clips of identical length are batched, because padding changes SignSeek embeddings |
| `--person` | Person slot to embed in query files (default: the slot with the most valid frames); dictionary files always use their default slot |
| `-s, --segments` | Gloss the segments of a continuous video: a `vlt segment -f json` file (or a bare list of `{start_frame, end_frame}`). `QUERIES` must then be the video's single pose file |
| `--video-key` | Which video's segments to use when the `--segments` file holds several |
| `--segments-person` | Which person's segments to use when the `--segments` file holds several. These ids are not the pose file's slots; choose the slot with `--person` |
| `--eaf-out` | With `--segments`, also write **Gloss** (best gloss) and **Gloss candidates** (top-k with scores) tiers to this `.eaf`; an existing file is updated in place |
| `-o, --output` | Write the results JSON here (default: print it to stdout; status messages go to stderr) |

**Output:** a JSON list with one entry per query. A query's own clip (the same file)
is left out of the dictionary search.

```json
[{"query": "query.h5",
  "results": [{"gloss": "HOUSE", "score": 0.83, "stem": "HOUSE-12"}]}]
```

Files that cannot be read or embedded are skipped with a warning naming them. A
warning is also printed for files extracted with `kpt_thr` above 0.3.

**Output with `--segments`:** one JSON object for the video. Segment frames are those of
the segments file; `frame_offset` places them in the pose file (`vlt segment --start`).
Segments that cannot be glossed are listed under `skipped` with a reason.

```json
{"query": "video_rtmpose.h5", "person": 0, "fps": 25.0, "frame_offset": 0,
 "segments": [{"start_frame": 120, "end_frame": 151, "start_sec": 4.8, "end_sec": 6.08,
               "results": [{"gloss": "HOUSE", "score": 0.83, "stem": "HOUSE-2"}]}],
 "skipped": []}
```

---

## spot

Match detected segments to a dictionary of known signs using SignRep or
SignMatch embeddings. The input is RGB video. For RTMPose files (SignSeek), use
[`vlt retrieve --segments`](#retrieve) instead; `vlt spot` rejects an `.h5` input
and points you there. See [Matching Signs to a Dictionary](../concepts/sign-matching.md).

Segments from `vlt segment --start` are shifted by the `start_frame_offset` recorded
in the file, so they line up with the whole video.

```bash
vlt spot video.mp4 \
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
vlt spot video.mp4 -s segments.json -D dictionary_videos/ --spotter signmatch
```

See [Matching Dictionary Signs with SignMatch](../tutorials/signmatch.md).

---

## convert

Convert poses between formats.

```bash
# Convert MediaPipe to H5
vlt convert input.npy output.h5 --from mediapipe --to h5

# Specify frame rate
vlt convert input.npy output.h5 --from mediapipe --to h5 --fps 30.0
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
vlt evaluate predictions.eaf references.eaf --task segmentation

# Translation evaluation (default: BLEU-1 through BLEU-4 + ROUGE-L)
vlt evaluate predictions.txt references.txt --task translation

# Translation with specific metrics
vlt evaluate preds.txt refs.txt --task translation -m bleu4 -m chrf -m ter -m meteor

# Production (pose) evaluation
vlt evaluate pred.h5 ref.h5 --task production
vlt evaluate pred.h5 ref.h5 --task production -m mpjpe -m pck --pck-threshold 0.1

# Save results to JSON
vlt evaluate preds.eaf refs.eaf --task segmentation -o results.json

# Adjust boundary tolerance
vlt evaluate preds.eaf refs.eaf --task segmentation --tolerance 0.2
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
vlt to-elan segments.json -o output.eaf

# Link to video and set tier name
vlt to-elan segments.json -o output.eaf --video source.mp4 --tier Gloss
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
vlt from-elan annotations.eaf

# Export specific tiers to JSON
vlt from-elan annotations.eaf --tier Gloss --tier Translation -o segments.json
```

**Options:**

| Option | Description |
|--------|-------------|
| `-o, --output` | Output JSON file |
| `--tier` | Tiers to extract (repeatable) |

---

## Unified-annotation commands

These commands convert raw third-party dataset annotations into VLT's
dataset-agnostic *unified annotation JSON* and inspect the result. (Distinct
from `to-elan` / `from-elan`, which work with single `.eaf` files.)

### convert-annotations

Convert a raw dataset's annotations to unified JSON, then (by default) build a
`manifest.json`.

```bash
vlt convert-annotations wlasl --source raw/wlasl/ --output unified/wlasl/
vlt convert-annotations bslcp --source raw/bslcp/ --output unified/bslcp/ --format elan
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
vlt validate-annotations unified/wlasl/
vlt validate-annotations unified/wlasl/00001.json --strict
```

**Argument:** `path` — a JSON file or directory.
**Option:** `--strict / --no-strict` — full JSON-schema validation (needs `jsonschema`).

### generate-manifest

(Re)build a `manifest.json` index for a unified annotation directory.

```bash
vlt generate-manifest unified/wlasl/ --dataset wlasl
```

**Argument:** `annotation_dir`.
**Options:** `-d, --dataset` (required), `-f, --format` (original source format).

### annotation-formats

List the annotation formats `convert-annotations` understands (backed by
`list_converters()`).

```bash
vlt annotation-formats
```

### annotation-info

Summarise a unified annotation file, a `manifest.json`, or a directory.

```bash
vlt annotation-info unified/wlasl/manifest.json
vlt annotation-info unified/wlasl/00001.json
```

**Argument:** `path`.

---

## info

Show information about a pose H5 or ELAN file.

```bash
vlt info video_wilor.h5
vlt info annotations.eaf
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
vlt formats
```

---

## Usage Examples

### Full Pipeline (One Command)

```bash
vlt pipeline recording.mp4 -o output/
# Creates: output/recording_wilor.h5, output/recording_teaser.h5,
#          output/recording_nlf.h5, output/recording.eaf
```

### Step-by-Step Processing

```bash
# 1. Extract poses
vlt extract wilor recording.mp4 -o poses/recording_wilor.h5
vlt extract teaser recording.mp4 -o poses/recording_teaser.h5

# 2. Segment signs
vlt segment poses/recording_wilor.h5 -o segments/recording.eaf \
    -f elan --video recording.mp4

# 3. Detect non-manual signals
vlt nms poses/recording_teaser.h5 -o nms/ --video recording.mp4

# 4. Classify index (pointing) vs lexical signs (needs NLF + WiLoR poses)
vlt extract nlf recording.mp4 -o poses/recording_nlf.h5
vlt segment poses/recording_wilor.h5 -o segments/recording.json -f json
vlt index poses/recording_nlf.h5 poses/recording_wilor.h5 \
    -s segments/recording.json -l bsl -o index/recording.json
```

### Batch Processing

```bash
# Extract all videos in a directory
for f in videos/*.mp4; do
    stem=$(basename "${f%.mp4}")
    vlt extract wilor "$f" -o "poses/${stem}_wilor.h5"
    vlt extract teaser "$f" -o "poses/${stem}_teaser.h5"
done

# Segment all
for f in poses/*_wilor.h5; do
    stem=$(basename "${f%_wilor.h5}")
    vlt segment "$f" -o "segments/${stem}.eaf" -f elan --video "videos/${stem}.mp4"
done
```

---

## Environment Variables

```bash
# Skip weight download confirmation
export VLT_AUTO_DOWNLOAD=1

# Override weight cache location
export VLT_WEIGHTS_DIR=/path/to/weights

# Per-model weight overrides
export VLT_WILOR_CHECKPOINT=/path/to/wilor_final.ckpt
export VLT_NLF_MODEL=/path/to/nlf_model.torchscript
export VLT_SIGNREP_CHECKPOINT=/path/to/signrep.pt
export VLT_SEGMENTOR_V2_CHECKPOINT=/path/to/segmentor.ckpt
export VLT_IPN_DIR=/path/to/ipn            # contains ipn-b/ and ipn-m/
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
vlt --help
vlt pipeline --help
vlt extract --help
vlt segment --help
vlt nms --help
```
