# Command Line Interface

VLTK provides a command-line interface for common operations.

## Installation

The CLI is installed automatically with VLTK:

```bash
pip install vltk
```

Verify installation:

```bash
vltk --version
```

---

## Commands

### convert

Convert poses between formats.

```bash
# Convert MediaPipe to WiLoR format
vltk convert input.h5 output.h5 --from mediapipe --to wilor

# Specify frame rate
vltk convert input.npy output.h5 --from mediapipe --to h5 --fps 30.0
```

**Options:**
| Option | Description |
|--------|-------------|
| `--from` | Source pose format (required) |
| `--to` | Target pose format (required) |
| `--fps` | Frames per second (default: 25.0) |

---

### evaluate

Evaluate predictions against ground truth.

```bash
# Evaluate segmentation
vltk evaluate predictions.eaf references.eaf --task segmentation

# Evaluate translation
vltk evaluate predictions.txt references.txt --task translation

# Save results to file
vltk evaluate preds.eaf refs.eaf --task segmentation -o results.json

# Adjust boundary tolerance
vltk evaluate preds.eaf refs.eaf --task segmentation --tolerance 0.2
```

**Options:**
| Option | Description |
|--------|-------------|
| `--task` | Evaluation task: `segmentation` or `translation` (required) |
| `-o, --output` | Output JSON file for results |
| `--tolerance` | Boundary tolerance in seconds (segmentation only, default: 0.1) |

**Output example (segmentation):**
```
Results:
  boundary_f1: 0.8523
  boundary_precision: 0.8765
  boundary_recall: 0.8294
  mean_iou: 0.7845
```

---

### to-elan

Export segments to ELAN format.

```bash
# Basic export
vltk to-elan segments.json -o output.eaf

# Link to video
vltk to-elan segments.json -o output.eaf --video source.mp4

# Specify tier name
vltk to-elan segments.json -o output.eaf --tier Gloss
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
| `--tier` | ELAN tier name (default: "default") |

---

### from-elan

Import segments from ELAN format.

```bash
# View tiers and counts
vltk from-elan annotations.eaf

# Export to JSON
vltk from-elan annotations.eaf -o segments.json

# Filter specific tiers
vltk from-elan annotations.eaf --tier Gloss --tier Translation -o output.json
```

**Output example:**
```
Loaded 245 segments from 3 tiers:
  Gloss: 200 segments
  Translation: 40 segments
  NonManual: 5 segments
```

**Options:**
| Option | Description |
|--------|-------------|
| `-o, --output` | Output JSON file |
| `--tier` | Tiers to extract (can be specified multiple times) |

---

### info

Show information about a file.

```bash
# H5 pose file
vltk info poses.h5

# ELAN file
vltk info annotations.eaf
```

**Output example (H5):**
```
H5 File: video_mediapipe.h5
  Format: mediapipe
  Frames: 2500
  Features: body_pose, left_hand, right_hand, face
```

**Output example (ELAN):**
```
ELAN File: annotations.eaf
  Author: researcher
  Tiers: Gloss, Translation
  Total segments: 150
    Gloss: 120 segments
    Translation: 30 segments
```

---

### formats

List supported pose formats.

```bash
vltk formats
```

**Output:**
```
Supported pose formats:

  mediapipe
    Google MediaPipe holistic landmarks
    Capabilities: load, save

  wilor
    WiLoR hand mesh keypoints
    Capabilities: load, save

  nlf
    NLF SMPL-X body model
    Capabilities: load, save

  openpose
    OpenPose body/hand/face keypoints
    Capabilities: load
```

---

## Examples

### Full Pipeline

```bash
# 1. Check input file
vltk info source_video.h5

# 2. Convert format if needed
vltk convert source_video.h5 converted.h5 --from openpose --to mediapipe

# 3. Run segmentation (via Python, not CLI)
# ...

# 4. Export to ELAN
vltk to-elan segments.json -o output.eaf --video source.mp4

# 5. Evaluate results
vltk evaluate output.eaf ground_truth.eaf --task segmentation -o results.json
```

### Batch Processing

```bash
# Convert multiple files
for f in poses/*.npy; do
    vltk convert "$f" "converted/$(basename ${f%.npy}.h5)" --from mediapipe --to h5
done

# Evaluate multiple predictions
for f in predictions/*.eaf; do
    name=$(basename "$f")
    vltk evaluate "$f" "references/$name" --task segmentation -o "results/${name%.eaf}.json"
done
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

Get help for any command:

```bash
vltk --help
vltk convert --help
vltk evaluate --help
```
