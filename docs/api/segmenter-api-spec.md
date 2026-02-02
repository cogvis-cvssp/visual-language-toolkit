# Segmentation Tool API Specification

**Version:** 2.0
**Author:** BE-1 (API Architect)
**Last Updated:** 2026-02-02

This document defines the REST API contract for the enhanced Segmentation Tool, providing endpoints for segment detection, editing, ELAN integration, and evaluation.

---

## Table of Contents

1. [Overview](#overview)
2. [Base URL and Authentication](#base-url-and-authentication)
3. [Data Models](#data-models)
4. [Endpoints](#endpoints)
   - [Segment Loading](#segment-loading)
   - [Segment Detection](#segment-detection)
   - [Segment Editing](#segment-editing)
   - [ELAN Integration](#elan-integration)
   - [Evaluation](#evaluation)
5. [Error Handling](#error-handling)
6. [Versioning](#versioning)

---

## Overview

The Segmentation API provides comprehensive functionality for:

- **Loading** segments from ELAN (.eaf) files
- **Detecting** sign boundaries using AI models
- **Editing** segments (batch update, merge, split)
- **Managing ELAN tiers** (list, add, export with tier selection)
- **Evaluating** segmentation quality against ground truth

All endpoints follow REST conventions and return JSON responses.

---

## Base URL and Authentication

```
Base URL: http://localhost:8000/api/segments
```

Currently no authentication is required. Path validation ensures only allowed directories can be accessed (configured via `VLTK_ALLOWED_PATHS` environment variable).

---

## Data Models

### SegmentData

Core segment representation used in requests and responses.

```typescript
interface SegmentData {
  id?: string;              // Unique identifier (server-generated if not provided)
  start: number;            // Start time in seconds (required, >= 0)
  end: number;              // End time in seconds (required, > start)
  label?: string | null;    // Segment label (e.g., gloss)
  confidence?: number | null; // Confidence score [0.0, 1.0]
  tier: string;             // ELAN tier name (default: "default")
}
```

### TierInfo

Information about an ELAN tier.

```typescript
interface TierInfo {
  tier_id: string;          // Tier identifier
  linguistic_type: string;  // Linguistic type reference
  parent_tier?: string | null; // Parent tier (for dependent tiers)
  participant?: string | null; // Associated participant
  annotator?: string | null; // Annotator name
  segment_count: int;       // Number of segments in tier
}
```

### ElanMetadata

Metadata from an ELAN file.

```typescript
interface ElanMetadata {
  author?: string | null;
  date?: string | null;
  format?: string | null;
  version?: string | null;
  media_files: MediaFile[];
  tiers: string[];
}

interface MediaFile {
  url?: string | null;
  mime_type?: string | null;
  relative_url?: string | null;
}
```

### SegmentationMetrics

Evaluation metrics for segmentation quality.

```typescript
interface SegmentationMetrics {
  precision: number;        // Boundary precision
  recall: number;           // Boundary recall
  f1_score: number;         // F1 score
  boundary_tolerance_sec: number; // Tolerance used for matching
  total_predictions: number;
  total_references: number;
  matched_boundaries: number;
  false_positives: number;
  false_negatives: number;
  mean_iou?: number | null; // Mean IoU for matched segments
}
```

---

## Endpoints

### Segment Loading

#### GET /api/segments/load

Load segments from an ELAN file.

**Query Parameters:**

| Parameter | Type | Required | Description |
|-----------|------|----------|-------------|
| `path` | string | Yes | Absolute path to .eaf file |
| `tiers` | string | No | Comma-separated tier names to load (default: all) |
| `include_empty` | boolean | No | Include empty annotations (default: false) |

**Response:** `200 OK`

```json
{
  "metadata": {
    "author": "VLTK",
    "date": "2025-01-27T10:30:00+00:00",
    "format": "3.0",
    "version": "3.0",
    "media_files": [
      {
        "url": "file:///path/to/video.mp4",
        "mime_type": "video/mp4",
        "relative_url": "./video.mp4"
      }
    ],
    "tiers": ["Gloss", "Translation", "Comments"]
  },
  "tiers": ["Gloss", "Translation", "Comments"],
  "segments": [
    {
      "id": "a1",
      "start": 0.0,
      "end": 1.5,
      "label": "HELLO",
      "confidence": null,
      "tier": "Gloss"
    },
    {
      "id": "a2",
      "start": 1.5,
      "end": 3.0,
      "label": "WORLD",
      "confidence": null,
      "tier": "Gloss"
    }
  ],
  "count": 2
}
```

**Errors:**

| Code | Description |
|------|-------------|
| 400 | Invalid path or parameters |
| 403 | Path outside allowed directories |
| 404 | File not found |
| 500 | Failed to parse ELAN file |

---

### Segment Detection

#### POST /api/segments/detect

Run automatic AI-based segmentation on pre-extracted features.

**Request Body:**

```json
{
  "angle_features_path": "/path/to/features/angles.pt",
  "hamer_features_path": "/path/to/features/hamer.lzma",
  "fps": 25.0,
  "min_segment_duration": 0.1,
  "model_path": "/path/to/model.ckpt"
}
```

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `angle_features_path` | string | Yes | Path to angle features file (.pt) |
| `hamer_features_path` | string | Yes | Path to HaMeR features file (.lzma) |
| `fps` | number | No | Video frame rate (default: 25.0) |
| `min_segment_duration` | number | No | Minimum segment length in seconds (default: 0.1) |
| `model_path` | string | No | Path to segmentation model checkpoint |

**Response:** `200 OK`

```json
{
  "segments": [
    {
      "start": 0.04,
      "end": 1.52,
      "label": null,
      "confidence": 0.92,
      "tier": "predictions"
    },
    {
      "start": 1.68,
      "end": 3.24,
      "label": null,
      "confidence": 0.87,
      "tier": "predictions"
    }
  ],
  "count": 2
}
```

---

### Segment Editing

#### POST /api/segments/batch-update

Update multiple segments in a single operation. Supports modifying timing, labels, tiers, and confidence scores.

**Request Body:**

```json
{
  "segments": [
    {
      "id": "seg_001",
      "start": 0.0,
      "end": 1.6,
      "label": "HELLO",
      "confidence": 0.95,
      "tier": "Gloss"
    },
    {
      "id": "seg_002",
      "start": 1.6,
      "end": 3.2,
      "label": "WORLD",
      "confidence": 0.88,
      "tier": "Gloss"
    }
  ],
  "output_path": "/path/to/output.eaf",
  "video_path": "/path/to/video.mp4",
  "preserve_unmodified": true
}
```

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `segments` | SegmentData[] | Yes | List of segments to update |
| `output_path` | string | No | If provided, save to ELAN file |
| `video_path` | string | No | Video path for ELAN file link |
| `preserve_unmodified` | boolean | No | Keep segments not in update list (default: true) |

**Response:** `200 OK`

```json
{
  "status": "success",
  "segments": [...],
  "count": 2,
  "saved_to": "/path/to/output.eaf"
}
```

---

#### POST /api/segments/merge

Merge multiple selected segments into a single segment.

**Request Body:**

```json
{
  "segment_ids": ["seg_001", "seg_002", "seg_003"],
  "segments": [
    {"id": "seg_001", "start": 0.0, "end": 1.0, "label": "HELLO", "tier": "Gloss"},
    {"id": "seg_002", "start": 1.0, "end": 1.5, "label": null, "tier": "Gloss"},
    {"id": "seg_003", "start": 1.5, "end": 2.5, "label": "WORLD", "tier": "Gloss"}
  ],
  "merge_label_strategy": "first",
  "new_tier": null
}
```

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `segment_ids` | string[] | Yes | IDs of segments to merge (min 2) |
| `segments` | SegmentData[] | Yes | Current segment data |
| `merge_label_strategy` | string | No | How to combine labels: "first", "last", "concatenate", "longest" (default: "first") |
| `new_tier` | string | No | Tier for merged segment (default: tier of first segment) |

**Response:** `200 OK`

```json
{
  "status": "success",
  "merged_segment": {
    "id": "seg_merged_001",
    "start": 0.0,
    "end": 2.5,
    "label": "HELLO",
    "confidence": null,
    "tier": "Gloss"
  },
  "removed_segment_ids": ["seg_001", "seg_002", "seg_003"],
  "segments": [...]
}
```

**Errors:**

| Code | Description |
|------|-------------|
| 400 | Fewer than 2 segments selected, or segments not contiguous |
| 404 | Segment ID not found |

---

#### POST /api/segments/split

Split a segment at a specified timestamp.

**Request Body:**

```json
{
  "segment_id": "seg_001",
  "segments": [
    {"id": "seg_001", "start": 0.0, "end": 3.0, "label": "HELLO-WORLD", "tier": "Gloss"}
  ],
  "split_time": 1.5,
  "left_label": "HELLO",
  "right_label": "WORLD"
}
```

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `segment_id` | string | Yes | ID of segment to split |
| `segments` | SegmentData[] | Yes | Current segment data |
| `split_time` | number | Yes | Time in seconds where to split |
| `left_label` | string | No | Label for left segment (default: original label) |
| `right_label` | string | No | Label for right segment (default: original label) |

**Response:** `200 OK`

```json
{
  "status": "success",
  "left_segment": {
    "id": "seg_001_left",
    "start": 0.0,
    "end": 1.5,
    "label": "HELLO",
    "confidence": null,
    "tier": "Gloss"
  },
  "right_segment": {
    "id": "seg_001_right",
    "start": 1.5,
    "end": 3.0,
    "label": "WORLD",
    "confidence": null,
    "tier": "Gloss"
  },
  "removed_segment_id": "seg_001",
  "segments": [...]
}
```

**Errors:**

| Code | Description |
|------|-------------|
| 400 | Split time outside segment bounds |
| 404 | Segment ID not found |

---

### ELAN Integration

#### GET /api/segments/elan/tiers

List all tiers in an existing ELAN file without loading full annotations.

**Query Parameters:**

| Parameter | Type | Required | Description |
|-----------|------|----------|-------------|
| `path` | string | Yes | Absolute path to .eaf file |

**Response:** `200 OK`

```json
{
  "path": "/path/to/annotations.eaf",
  "tiers": [
    {
      "tier_id": "Gloss",
      "linguistic_type": "default-lt",
      "parent_tier": null,
      "participant": null,
      "annotator": "researcher1",
      "segment_count": 156
    },
    {
      "tier_id": "Translation",
      "linguistic_type": "translation-lt",
      "parent_tier": null,
      "participant": null,
      "annotator": "researcher1",
      "segment_count": 42
    },
    {
      "tier_id": "Comments",
      "linguistic_type": "default-lt",
      "parent_tier": null,
      "participant": null,
      "annotator": null,
      "segment_count": 12
    }
  ],
  "tier_count": 3
}
```

---

#### POST /api/segments/elan/export

Export segments to ELAN format with enhanced tier control.

**Request Body:**

```json
{
  "segments": [
    {"start": 0.0, "end": 1.5, "label": "HELLO", "tier": "Gloss"},
    {"start": 1.5, "end": 3.0, "label": "WORLD", "tier": "Gloss"},
    {"start": 0.0, "end": 3.0, "label": "Hello world", "tier": "Translation"}
  ],
  "output_path": "/path/to/output.eaf",
  "video_path": "/path/to/video.mp4",
  "author": "VLTK",
  "tier_config": {
    "Gloss": {
      "linguistic_type": "gloss-lt",
      "participant": "Signer1"
    },
    "Translation": {
      "linguistic_type": "translation-lt"
    }
  },
  "include_empty_tiers": false
}
```

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `segments` | SegmentData[] | Yes | Segments to export |
| `output_path` | string | Yes | Output .eaf file path |
| `video_path` | string | No | Video file to link |
| `author` | string | No | Author metadata (default: "VLTK") |
| `tier_config` | object | No | Per-tier configuration |
| `include_empty_tiers` | boolean | No | Create tiers even if no segments (default: false) |

**Response:** `200 OK`

```json
{
  "status": "success",
  "path": "/path/to/output.eaf",
  "tiers_created": ["Gloss", "Translation"],
  "segment_count": 3
}
```

---

#### POST /api/segments/elan/add-tier

Add a new tier with segments to an existing ELAN file.

**Request Body:**

```json
{
  "elan_path": "/path/to/existing.eaf",
  "tier_id": "AI_Predictions",
  "segments": [
    {"start": 0.0, "end": 1.52, "label": null, "confidence": 0.92},
    {"start": 1.68, "end": 3.24, "label": null, "confidence": 0.87}
  ],
  "linguistic_type": "default-lt",
  "parent_tier": null,
  "output_path": "/path/to/output.eaf",
  "overwrite_tier": false
}
```

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `elan_path` | string | Yes | Path to existing .eaf file |
| `tier_id` | string | Yes | Name for the new tier |
| `segments` | SegmentData[] | Yes | Segments to add to the tier |
| `linguistic_type` | string | No | Linguistic type reference (default: "default-lt") |
| `parent_tier` | string | No | Parent tier for dependent annotations |
| `output_path` | string | No | Output path (default: overwrite input) |
| `overwrite_tier` | boolean | No | Replace tier if exists (default: false) |

**Response:** `200 OK`

```json
{
  "status": "success",
  "path": "/path/to/output.eaf",
  "tier_id": "AI_Predictions",
  "segment_count": 2,
  "total_tiers": 4
}
```

**Errors:**

| Code | Description |
|------|-------------|
| 400 | Tier already exists and overwrite_tier is false |
| 404 | ELAN file not found |
| 500 | Failed to modify ELAN file |

---

### Evaluation

#### POST /api/segments/evaluate

Evaluate segmentation predictions against ground truth references.

**Request Body:**

```json
{
  "predictions_path": "/path/to/predictions.eaf",
  "references_path": "/path/to/ground_truth.eaf",
  "tolerance_sec": 0.1,
  "prediction_tier": "predictions",
  "reference_tier": "Gloss"
}
```

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `predictions_path` | string | Yes | Path to prediction ELAN file |
| `references_path` | string | Yes | Path to ground truth ELAN file |
| `tolerance_sec` | number | No | Boundary matching tolerance (default: 0.1) |
| `prediction_tier` | string | No | Tier containing predictions (default: all tiers) |
| `reference_tier` | string | No | Tier containing ground truth (default: all tiers) |

**Response:** `200 OK`

```json
{
  "precision": 0.85,
  "recall": 0.82,
  "f1_score": 0.835,
  "boundary_tolerance_sec": 0.1,
  "total_predictions": 47,
  "total_references": 45,
  "matched_boundaries": 40,
  "false_positives": 7,
  "false_negatives": 5,
  "mean_iou": 0.78
}
```

---

#### GET /api/segments/metrics

Get a quick metrics summary for segments (without ground truth comparison).

**Query Parameters:**

| Parameter | Type | Required | Description |
|-----------|------|----------|-------------|
| `path` | string | Yes | Path to ELAN file |
| `tier` | string | No | Specific tier to analyze (default: all) |

**Response:** `200 OK`

```json
{
  "path": "/path/to/annotations.eaf",
  "tier": "Gloss",
  "segment_count": 156,
  "total_duration_sec": 245.6,
  "mean_segment_duration_sec": 1.57,
  "min_segment_duration_sec": 0.12,
  "max_segment_duration_sec": 4.89,
  "std_segment_duration_sec": 0.82,
  "unique_labels": 89,
  "label_frequencies": {
    "HELLO": 5,
    "THANK-YOU": 4,
    "PLEASE": 3
  },
  "gaps": {
    "count": 23,
    "mean_duration_sec": 0.34,
    "max_duration_sec": 2.1
  }
}
```

---

## Error Handling

All endpoints follow a consistent error response format:

```json
{
  "detail": "Human-readable error message",
  "error_code": "SEGMENT_NOT_FOUND",
  "context": {
    "segment_id": "seg_001",
    "available_ids": ["seg_002", "seg_003"]
  }
}
```

### Standard Error Codes

| HTTP Code | Error Code | Description |
|-----------|------------|-------------|
| 400 | `INVALID_REQUEST` | Malformed request body or parameters |
| 400 | `INVALID_PATH` | Path format invalid |
| 400 | `INVALID_SEGMENT` | Segment data validation failed |
| 400 | `SPLIT_TIME_OUT_OF_BOUNDS` | Split time not within segment |
| 400 | `INSUFFICIENT_SEGMENTS` | Merge requires at least 2 segments |
| 400 | `TIER_EXISTS` | Tier already exists (add-tier) |
| 403 | `PATH_FORBIDDEN` | Path outside allowed directories |
| 404 | `FILE_NOT_FOUND` | File does not exist |
| 404 | `SEGMENT_NOT_FOUND` | Referenced segment ID not found |
| 404 | `TIER_NOT_FOUND` | Referenced tier not found |
| 500 | `SEGMENTATION_FAILED` | AI model inference error |
| 500 | `ELAN_PARSE_ERROR` | Failed to parse ELAN XML |
| 500 | `ELAN_WRITE_ERROR` | Failed to write ELAN file |

---

## Versioning

This API follows semantic versioning. The current version is **2.0**.

Breaking changes will increment the major version. New endpoints or optional parameters increment the minor version.

API version can be specified via header (future):
```
Accept: application/vnd.vltk.v2+json
```

---

## Appendix: Request/Response Model Definitions

### Python Pydantic Models

These models should be added to `/home/ef0036/Projects/VLT/vltk/api/models.py`:

```python
from pydantic import BaseModel, Field
from typing import Literal

# ============================================================================
# Enhanced Segmentation Models
# ============================================================================

class SegmentDataWithId(BaseModel):
    """Segment with optional ID for editing operations."""
    id: str | None = None
    start: float = Field(..., ge=0, description="Start time in seconds")
    end: float = Field(..., gt=0, description="End time in seconds")
    label: str | None = None
    confidence: float | None = Field(None, ge=0, le=1)
    tier: str = "default"


class BatchUpdateRequest(BaseModel):
    """Request for batch segment update."""
    segments: list[SegmentDataWithId]
    output_path: str | None = None
    video_path: str | None = None
    preserve_unmodified: bool = True


class BatchUpdateResponse(BaseModel):
    """Response from batch update."""
    status: str
    segments: list[SegmentDataWithId]
    count: int
    saved_to: str | None = None


class MergeSegmentsRequest(BaseModel):
    """Request to merge segments."""
    segment_ids: list[str] = Field(..., min_length=2)
    segments: list[SegmentDataWithId]
    merge_label_strategy: Literal["first", "last", "concatenate", "longest"] = "first"
    new_tier: str | None = None


class MergeSegmentsResponse(BaseModel):
    """Response from merge operation."""
    status: str
    merged_segment: SegmentDataWithId
    removed_segment_ids: list[str]
    segments: list[SegmentDataWithId]


class SplitSegmentRequest(BaseModel):
    """Request to split a segment."""
    segment_id: str
    segments: list[SegmentDataWithId]
    split_time: float = Field(..., gt=0)
    left_label: str | None = None
    right_label: str | None = None


class SplitSegmentResponse(BaseModel):
    """Response from split operation."""
    status: str
    left_segment: SegmentDataWithId
    right_segment: SegmentDataWithId
    removed_segment_id: str
    segments: list[SegmentDataWithId]


class TierInfo(BaseModel):
    """Information about an ELAN tier."""
    tier_id: str
    linguistic_type: str = "default-lt"
    parent_tier: str | None = None
    participant: str | None = None
    annotator: str | None = None
    segment_count: int = 0


class ListTiersResponse(BaseModel):
    """Response from listing tiers."""
    path: str
    tiers: list[TierInfo]
    tier_count: int


class TierConfig(BaseModel):
    """Configuration for a single tier."""
    linguistic_type: str = "default-lt"
    participant: str | None = None
    annotator: str | None = None


class ExportElanRequest(BaseModel):
    """Enhanced ELAN export request."""
    segments: list[SegmentDataWithId]
    output_path: str
    video_path: str | None = None
    author: str = "VLTK"
    tier_config: dict[str, TierConfig] | None = None
    include_empty_tiers: bool = False


class ExportElanResponse(BaseModel):
    """Response from ELAN export."""
    status: str
    path: str
    tiers_created: list[str]
    segment_count: int


class AddTierRequest(BaseModel):
    """Request to add tier to existing ELAN file."""
    elan_path: str
    tier_id: str
    segments: list[SegmentDataWithId]
    linguistic_type: str = "default-lt"
    parent_tier: str | None = None
    output_path: str | None = None
    overwrite_tier: bool = False


class AddTierResponse(BaseModel):
    """Response from add tier operation."""
    status: str
    path: str
    tier_id: str
    segment_count: int
    total_tiers: int


class SegmentMetricsRequest(BaseModel):
    """Request for segment metrics."""
    path: str
    tier: str | None = None


class GapStatistics(BaseModel):
    """Statistics about gaps between segments."""
    count: int
    mean_duration_sec: float
    max_duration_sec: float


class SegmentMetricsResponse(BaseModel):
    """Quick metrics summary response."""
    path: str
    tier: str | None = None
    segment_count: int
    total_duration_sec: float
    mean_segment_duration_sec: float
    min_segment_duration_sec: float
    max_segment_duration_sec: float
    std_segment_duration_sec: float
    unique_labels: int
    label_frequencies: dict[str, int]
    gaps: GapStatistics


class EvaluationRequest(BaseModel):
    """Enhanced evaluation request."""
    predictions_path: str
    references_path: str
    tolerance_sec: float = 0.1
    prediction_tier: str | None = None
    reference_tier: str | None = None
```

---

## Changelog

### Version 2.0 (2026-02-02)

**New Endpoints:**
- `POST /api/segments/batch-update` - Batch segment editing
- `POST /api/segments/merge` - Merge selected segments
- `POST /api/segments/split` - Split segment at timestamp
- `GET /api/segments/elan/tiers` - List tiers in ELAN file
- `POST /api/segments/elan/add-tier` - Add tier to existing file
- `GET /api/segments/metrics` - Quick segment statistics

**Enhanced Endpoints:**
- `POST /api/segments/elan/export` - Now supports tier configuration and metadata
- `POST /api/segments/evaluate` - Now supports tier filtering
- `GET /api/segments/load` - Now supports tier filtering and include_empty option

**Breaking Changes:**
- None (all changes are additive)
