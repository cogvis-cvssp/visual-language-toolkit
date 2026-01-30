# REST API

FastAPI-based REST API for VLTK functionality.

## Overview

The VLTK REST API provides HTTP endpoints for all toolkit functionality, designed for integration with web applications and the VLTK frontend.

## Starting the Server

```bash
# Using uvicorn directly
uvicorn vltk.api.main:app --host 0.0.0.0 --port 8000

# With auto-reload for development
uvicorn vltk.api.main:app --reload --port 8000
```

## Configuration

Configure via environment variables:

| Variable | Default | Description |
|----------|---------|-------------|
| `VLTK_CORS_ORIGINS` | `http://localhost:5173,http://localhost:3000` | Allowed CORS origins |
| `VLTK_ALLOWED_PATHS` | `/vol/research,/home` | Directories accessible via API |

---

## Endpoints

### Video Discovery

#### POST /api/videos/discover
Discover videos in a directory.

**Request:**
```json
{
  "root_path": "/path/to/videos",
  "recursive": true,
  "extensions": [".mp4", ".mov", ".avi"]
}
```

**Response:**
```json
{
  "root_path": "/path/to/videos",
  "videos": [
    {
      "path": "/path/to/videos/video1.mp4",
      "name": "video1.mp4",
      "size_mb": 125.5,
      "duration_sec": 120.0,
      "fps": 25.0,
      "width": 1920,
      "height": 1080
    }
  ],
  "total_count": 1,
  "total_size_mb": 125.5
}
```

#### GET /api/videos/info
Get info about a single video.

```bash
curl "http://localhost:8000/api/videos/info?path=/path/to/video.mp4"
```

---

### Extraction Pipeline

#### POST /api/extraction/start
Start an extraction job.

**Request:**
```json
{
  "input_path": "/path/to/videos",
  "output_root": "/path/to/output",
  "recursive": true,
  "config": {
    "enable_mediapipe": true,
    "enable_wilor": true,
    "enable_nlf": false,
    "enable_segmentation": true,
    "device": "cuda:0",
    "batch_size": 32,
    "skip_existing": true,
    "compress": true
  }
}
```

**Response:**
```json
{
  "job_id": "abc12345",
  "status": "pending",
  "created_at": "2025-01-27T10:30:00",
  "total_videos": 0
}
```

#### GET /api/extraction/status/{job_id}
Get job status.

```bash
curl http://localhost:8000/api/extraction/status/abc12345
```

#### GET /api/extraction/logs/{job_id}
Get job logs.

```bash
curl "http://localhost:8000/api/extraction/logs/abc12345?offset=0&limit=100"
```

#### POST /api/extraction/cancel/{job_id}
Cancel a running job.

#### GET /api/extraction/jobs
List all jobs.

---

### Pose Data

#### GET /api/poses/load
Load pose data from H5 file.

```bash
curl "http://localhost:8000/api/poses/load?path=/path/to/poses.h5&start_frame=0&end_frame=100"
```

#### GET /api/poses/metadata
Get pose file metadata.

```bash
curl "http://localhost:8000/api/poses/metadata?path=/path/to/poses.h5"
```

#### GET /api/poses/frame
Get single frame.

```bash
curl "http://localhost:8000/api/poses/frame?path=/path/to/poses.h5&frame=50"
```

#### GET /api/poses/statistics
Get pose statistics.

```bash
curl "http://localhost:8000/api/poses/statistics?path=/path/to/poses.h5"
```

---

### Segmentation

#### POST /api/segments/detect
Run automatic segmentation.

**Request:**
```json
{
  "angle_features_path": "/path/to/angles.pt",
  "hamer_features_path": "/path/to/hamer.lzma",
  "fps": 25.0,
  "min_segment_duration": 0.1
}
```

#### GET /api/segments/load
Load segments from ELAN file.

```bash
curl "http://localhost:8000/api/segments/load?path=/path/to/annotations.eaf"
```

#### POST /api/segments/export
Export segments to ELAN format.

#### POST /api/segments/evaluate
Evaluate segmentation predictions.

---

### Datasets

#### GET /api/datasets/list
List available datasets.

```bash
curl http://localhost:8000/api/datasets/list
```

#### GET /api/datasets/{name}/samples
Get samples from a dataset.

```bash
curl "http://localhost:8000/api/datasets/wlasl/samples?split=train&limit=50"
```

#### GET /api/datasets/{name}/sample/{sample_id}
Get single sample details.

#### GET /api/datasets/{name}/vocabulary
Get dataset vocabulary statistics.

#### GET /api/datasets/{name}/gloss/{gloss}/examples
Find examples of a gloss.

---

### Linguistic Analysis

#### POST /api/linguistic/concordance
Build concordance (KWIC) view.

**Request:**
```json
{
  "elan_paths": ["/path/to/file1.eaf", "/path/to/file2.eaf"],
  "target_gloss": "HELLO",
  "context_window": 5,
  "case_sensitive": false
}
```

#### POST /api/linguistic/cooccurrence
Analyze co-occurrence patterns.

#### POST /api/linguistic/ngrams
Extract n-grams.

#### POST /api/linguistic/duration-analysis
Analyze sign durations.

---

### Similarity Search

#### POST /api/similarity/search
Find similar videos.

**Request:**
```json
{
  "video_path": "/path/to/query.mp4",
  "top_k": 10,
  "target_datasets": ["wlasl", "asl_citizen"]
}
```

#### POST /api/similarity/index-video
Index a video for search.

#### POST /api/similarity/index-dataset
Index entire dataset (background).

#### GET /api/similarity/stats
Get index statistics.

---

### Batch Operations

#### POST /api/batch/export
Export multiple ELAN files.

**Request:**
```json
{
  "elan_paths": ["/path/to/file1.eaf", "/path/to/file2.eaf"],
  "output_format": "csv",
  "output_path": "/path/to/output.csv",
  "include_metadata": true
}
```

#### POST /api/batch/statistics
Compute statistics across files.

---

### Utility Endpoints

#### GET /api/health
Health check.

```bash
curl http://localhost:8000/api/health
```

#### GET /api/video/stream
Stream video file.

```bash
curl "http://localhost:8000/api/video/stream?path=/path/to/video.mp4"
```

---

## Python Client Example

```python
import requests

BASE_URL = "http://localhost:8000"

# Discover videos
response = requests.post(f"{BASE_URL}/api/videos/discover", json={
    "root_path": "/path/to/videos",
    "recursive": True,
})
videos = response.json()["videos"]

# Start extraction
response = requests.post(f"{BASE_URL}/api/extraction/start", json={
    "input_path": "/path/to/videos",
    "output_root": "/path/to/output",
    "config": {
        "enable_mediapipe": True,
        "enable_wilor": True,
    }
})
job_id = response.json()["job_id"]

# Check status
response = requests.get(f"{BASE_URL}/api/extraction/status/{job_id}")
status = response.json()["status"]
print(f"Job status: {status}")
```

---

## Error Handling

All endpoints return standard HTTP status codes:

| Code | Description |
|------|-------------|
| 200 | Success |
| 400 | Bad request (invalid parameters) |
| 403 | Forbidden (path outside allowed directories) |
| 404 | Not found |
| 500 | Internal server error |

Error response format:
```json
{
  "detail": "Error message describing what went wrong"
}
```
