# Visual Language Toolkit (VLTK)

A research toolkit for sign language video analysis: workspace management, pose extraction, automatic segmentation, ELAN annotation editing, and a REST API serving a React annotation workstation.

## Installation

```bash
# Core (data loading, formats, ELAN I/O)
pip install -e .

# With pose extraction
pip install -e ".[mediapipe]"

# With web API + frontend
pip install -e ".[api]"

# Everything
pip install -e ".[all]"

# Development (includes pytest, black, ruff, mypy)
pip install -e ".[dev]"
```

Requires Python 3.10+.

## Quick Start

### Running the API

```bash
# Start FastAPI backend (port 8000) + Vite frontend (port 5173)
bash scripts/run_dev.sh

# Or run the backend only
uvicorn vltk.api.main:app --host 0.0.0.0 --port 8000
```

Interactive docs at `http://localhost:8000/docs` (Swagger UI).

### Python Library

```python
from vltk.data import PoseSequence, Segment, SegmentList
from vltk.io import read_eaf, write_eaf

# Load poses from H5 file
poses = PoseSequence.load("video_wilor.h5", format="wilor", fps=25)

# Load ELAN annotations
segments = read_eaf("annotations.eaf", tiers=["Gloss"])

# Create segments and export to ELAN
new_segments = SegmentList([
    Segment(start=0.0, end=1.5, label="HELLO", tier="Gloss"),
    Segment(start=1.5, end=3.0, label="WORLD", tier="Gloss"),
])
write_eaf(new_segments, "output.eaf", video_path="source.mp4")
```

### CLI

```bash
vltk convert input.npy output.h5 --from mediapipe --to wilor --fps 25
vltk evaluate predictions.txt references.txt --task translation
vltk to-elan segments.json --video source.mp4 --output annotations.eaf
vltk from-elan annotations.eaf --output segments.json --tier Gloss
```

---

## Architecture

```
vltk/
├── api/                  # FastAPI REST API (16 routers, 88+ endpoints)
│   ├── main.py           # App init, middleware, router registration
│   ├── models.py         # Pydantic request/response schemas
│   ├── routers/          # Route handlers (see API Reference below)
│   ├── dependencies.py   # Path validation, security
│   └── security.py       # Security headers, CORS
├── io/                   # File I/O
│   ├── elan.py           # ELAN .eaf read/write
│   ├── elan_roundtrip.py # XML-preserving ELAN editing (round-trip safe)
│   ├── h5.py             # HDF5 pose data I/O
│   └── safe_write.py     # Atomic file operations
├── extraction/           # Pose extraction (MediaPipe, WiLoR, NLF)
├── segmentation/         # Transformer-based sign segmentation
├── visualization/        # Skeleton overlay video generation
├── processing/           # Feature computation, normalization
├── analysis/             # Clustering, embeddings, statistics
├── data/                 # Core types (PoseSequence, Segment, Sample)
│   └── datasets/         # Dataset loaders (BOBSL, How2Sign, BSLCP, etc.)
└── config.py             # Configuration and environment
frontend/                 # React/Vite annotation workstation
scripts/
└── run_dev.sh            # Dev server launcher
```

---

## API Reference

Base URL: `http://localhost:8000`

### Workspace Management — `/api/workspace`

Multi-workspace system for organizing videos and annotation files. Persists to `~/.vltk/workspaces.json`.

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/list` | List all workspaces |
| `POST` | `/create` | Create a new workspace |
| `POST` | `/switch` | Switch active workspace |
| `POST` | `/scan` | Scan directory for videos + ELAN files |
| `GET` | `/status` | Current workspace status |
| `PUT` | `/rename` | Rename workspace |
| `DELETE` | `/clear` | Clear active workspace |
| `DELETE` | `/{name}` | Delete workspace by name |
| `PATCH` | `/match` | Override video-ELAN matching |
| `POST` | `/rescan` | Rescan for new files |

### Videos — `/api/videos` `/api/video`

| Method | Endpoint | Description |
|--------|----------|-------------|
| `POST` | `/videos/discover` | Discover videos in directory (recursive) |
| `GET` | `/videos/info` | Video metadata (fps, resolution, duration) |
| `GET` | `/video/stream` | Stream video with HTTP Range support |

### Audio — `/api/audio`

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/waveform` | Extract waveform peaks. Params: `path`, `samples` (default 8000) |

### Segments & Annotations — `/api/segments`

ELAN annotation editing with session-based undo, batch operations, and AI-assisted segmentation.

**Sessions:**

| Method | Endpoint | Description |
|--------|----------|-------------|
| `POST` | `/session` | Create annotation session |
| `GET` | `/session` | List all sessions |
| `GET` | `/session/{id}` | Get session details |
| `PATCH` | `/session/{id}/{segment_id}` | Update segment |
| `DELETE` | `/session/{id}/{segment_id}` | Delete segment |
| `POST` | `/session/{id}/add` | Add segment |
| `POST` | `/session/{id}/batch` | Batch operations (max 500) |
| `DELETE` | `/session/{id}` | Delete session |

**ELAN I/O:**

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/load` | Load segments from `.eaf`. Params: `path`, `tiers` (optional filter) |
| `GET` | `/elan-info` | ELAN file metadata |
| `GET` | `/tiers` | List tiers in file |
| `POST` | `/new-annotation` | Create new ELAN document |
| `POST` | `/export` | Export segments to `.eaf` |
| `POST` | `/safe-add-tier` | Add tier (never overwrites, versioned output) |
| `POST` | `/merge-tiers` | Merge segments into new tier |

**Save & Conflict:**

| Method | Endpoint | Description |
|--------|----------|-------------|
| `POST` | `/save` | Save session to file |
| `POST` | `/save-as` | Save session to new file |
| `GET` | `/conflict` | Check for external file modifications |

**Tier Management:**

| Method | Endpoint | Description |
|--------|----------|-------------|
| `POST` | `/session/{id}/tiers` | Create tier |
| `PUT` | `/session/{id}/tiers/{name}` | Rename tier |
| `DELETE` | `/session/{id}/tiers/{name}` | Delete tier |

**Evaluation:**

| Method | Endpoint | Description |
|--------|----------|-------------|
| `POST` | `/evaluate` | Evaluate predictions vs references (boundary/IoU/label) |
| `POST` | `/validate` | Validate segment data |
| `POST` | `/detect` | Auto-segment using AI model |
| `GET` | `/detect/job/{id}` | Poll segmentation job |

### Extraction — `/api/extraction`

Pose extraction jobs (MediaPipe, WiLoR, NLF/SMPL-X).

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/status/{job_id}` | Poll extraction progress |
| `POST` | `/cancel/{job_id}` | Cancel extraction |
| `GET` | `/jobs` | List all extraction jobs |
| `GET` | `/logs/{job_id}` | Job logs (last 1000 entries) |

### Poses — `/api/poses`

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/load` | Load pose data from H5 file |
| `GET` | `/metadata` | Pose metadata (frames, keypoints, format) |
| `GET` | `/frame` | Single frame pose data |
| `GET` | `/statistics` | Pose statistics |

### Visualization — `/api/visualization`

Skeleton overlay video generation from H5 pose data.

| Method | Endpoint | Description |
|--------|----------|-------------|
| `POST` | `/generate` | Generate overlay. Body: `{video_path, h5_path, viz_type}` |
| `GET` | `/status/{job_id}` | Poll generation progress |
| `GET` | `/check` | Check if cached overlay exists |

`viz_type`: `"mediapipe"`, `"wilor"`, or `"nlf"`

### Datasets — `/api/datasets`

| Method | Endpoint | Description |
|--------|----------|-------------|
| `POST` | `/connect` | Register dataset connection |
| `GET` | `/connections` | List connected datasets |
| `GET` | `/list` | List available datasets |
| `GET` | `/{name}/videos` | Videos in dataset |
| `DELETE` | `/connections/{name}` | Remove connection |

### Features — `/api/features`

| Method | Endpoint | Description |
|--------|----------|-------------|
| `POST` | `/detect` | Detect features in video |
| `GET` | `/scan` | Scan for feature files |
| `GET` | `/datasets/{name}/features/summary` | Feature summary for dataset |

### Analysis — `/api/analysis`

Research-oriented endpoints for vocabulary, statistics, and linguistic analysis.

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/vocabulary` | Extract vocabulary from dataset |
| `POST` | `/batch/statistics` | Batch statistical analysis |
| `POST` | `/research/vocabulary-mapping` | Map glosses across datasets |
| `POST` | `/research/compare-datasets` | Compare two datasets |
| `POST` | `/research/find-gloss-examples` | Find gloss examples |
| `POST` | `/linguistic/concordance` | Gloss concordance |
| `POST` | `/linguistic/cooccurrence` | Co-occurrence analysis |
| `POST` | `/linguistic/ngrams` | N-gram frequency |
| `POST` | `/linguistic/duration-analysis` | Duration statistics |

### Embeddings — `/api/embeddings`

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/status/{dataset}` | Embedding generation status |
| `DELETE` | `/cache/{dataset}` | Clear embeddings |
| `GET` | `/signrep/status` | SignRep model status |

### Linguistics — `/api/linguistics`

Inter-rater reliability and phonological analysis.

| Method | Endpoint | Description |
|--------|----------|-------------|
| `POST` | `/reliability/kappa` | Cohen's kappa |
| `POST` | `/reliability/krippendorff` | Krippendorff's alpha |
| `POST` | `/reliability/boundary-agreement` | Boundary agreement |
| `POST` | `/reliability/confusion-matrix` | Confusion matrix |
| `POST` | `/phonological-form` | Extract phonological form |
| `POST` | `/phonological-distance` | Phonological distance |

### Jobs — `/api/jobs`

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/status` | Job system status |
| `GET` | `/gpu` | GPU status and memory |
| `GET` | `/list` | List active jobs |
| `POST` | `/{job_id}/cancel` | Cancel job |

### Settings — `/api/settings`

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/` | Get app settings |
| `POST` | `/` | Update settings |
| `GET` | `/info` | System info |
| `GET` | `/system/weights` | Model weights info |

---

## Middleware & Security

The API applies the following middleware (in order):

1. **GZip** — compresses responses >500 bytes
2. **Security headers** — `X-Frame-Options: DENY`, `X-Content-Type-Options: nosniff`, CSP, Permissions-Policy
3. **CORS** — configurable via `VLTK_CORS_ORIGINS` env var (default: `localhost:5173,localhost:3000`)
4. **Path validation** — whitelist check against `VLTK_ALLOWED_PATHS`, directory traversal prevention

## Configuration

Environment variables (set in `.env` or shell):

| Variable | Description | Default |
|----------|-------------|---------|
| `VLTK_CORS_ORIGINS` | Allowed CORS origins (comma-separated) | `http://localhost:5173,http://localhost:3000` |
| `VLTK_ALLOWED_PATHS` | Allowed filesystem paths for API access | `/vol/research,/home` |
| `VLTK_RESEARCH_DATA_ROOT` | Root for research data | `/vol/research` |
| `VLTK_DATASETS_ROOT` | Root for raw datasets | `/vol/research/datasets` |
| `VLTK_FEATURE_ROOT` | Root for extracted features | `/vol/research/SignFeaturePool/features2` |
| `VLTK_NLF_MODEL_PATH` | Path to NLF model weights | — |
| `VLTK_WILOR_MODEL_PATH` | Path to WiLoR model weights | — |
| `VLTK_SIGNREP_CHECKPOINT` | Path to SignRep checkpoint | — |
| `VLTK_SEGMENTOR_PATH` | Path to segmentor checkpoint | — |

## Supported Pose Formats

| Format | Joints | Description |
|--------|--------|-------------|
| **MediaPipe** | 33 body + 21x2 hands + 468 face | Holistic pose estimation |
| **WiLoR** | 21 per hand | MANO hand model with rotation matrices |
| **NLF/SMPL-X** | 55 joints | Full body with axis-angle rotations |

All stored as HDF5 (`.h5`) files.

## Testing

```bash
# Run full suite (1429 tests)
pytest

# With coverage
pytest --cov=vltk --cov-report=html

# Specific markers
pytest -m api          # API tests only
pytest -m "not slow"   # Skip slow tests
pytest -m gpu          # GPU tests only
```

## CI

GitHub Actions runs on every push/PR to `main`:
- **Lint**: black + ruff
- **Type check**: mypy
- **Tests**: pytest across Python 3.10, 3.11, 3.12 (coverage threshold: 40%)
- **Frontend**: npm build

## License

MIT
