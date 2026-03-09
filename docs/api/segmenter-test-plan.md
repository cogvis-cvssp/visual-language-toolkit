# Segmentation Tool API Test Plan

This document outlines the comprehensive test plan for the SLTK Segmentation Tool API endpoints.

## Overview

The Segmentation Tool API provides endpoints for:
- Loading segments from ELAN annotation files
- Running automatic segmentation detection
- Managing segment data (batch updates, merge, split)
- Exporting segments to ELAN format
- Evaluating segmentation predictions against ground truth

## Test Environment

### Dependencies
- pytest
- pytest-asyncio (for async endpoint testing)
- FastAPI TestClient
- numpy
- torch (for feature file mocking)

### Test Data
- Sample ELAN files with single and multiple tiers
- Mock feature files (angle features, HaMeR features)
- Reference and prediction files for evaluation testing

## Test Categories

### 1. Load Segments from ELAN File

**Endpoint:** `GET /api/segments/load`

| Test Case | Description | Expected Result |
|-----------|-------------|-----------------|
| TC-LS-001 | Load segments from valid ELAN file | 200 OK, returns segments with metadata |
| TC-LS-002 | Load segments from multi-tier file | 200 OK, returns all tiers |
| TC-LS-003 | Load from non-existent file | 404 Not Found |
| TC-LS-004 | Load with path outside allowed roots | 403 Forbidden |
| TC-LS-005 | Path traversal attack attempt | 403 Forbidden |
| TC-LS-006 | Verify metadata extraction | 200 OK, author and date present |

**Response Schema Validation:**
```json
{
  "segments": [{"start": float, "end": float, "label": str, "tier": str, "confidence": float}],
  "count": int,
  "tiers": [str],
  "metadata": {"author": str, "date": str, "media_files": [...]}
}
```

### 2. Run Segmentation Detection

**Endpoint:** `POST /api/segments/detect`

| Test Case | Description | Expected Result |
|-----------|-------------|-----------------|
| TC-SD-001 | Detect with valid feature files | 200 OK, returns detected segments |
| TC-SD-002 | Detect with invalid feature paths | 500 Internal Server Error |
| TC-SD-003 | Detect with custom FPS | 200 OK, segments aligned to FPS |
| TC-SD-004 | Detect with custom min_segment_duration | 200 OK, short segments filtered |
| TC-SD-005 | Detect with custom model path | Uses specified model |

**Request Schema:**
```json
{
  "angle_features_path": str,
  "hamer_features_path": str,
  "fps": float (default: 25.0),
  "min_segment_duration": float (default: 0.1),
  "model_path": str | null
}
```

### 3. Batch Update Segments

| Test Case | Description | Expected Result |
|-----------|-------------|-----------------|
| TC-BU-001 | Update multiple segment labels | All labels updated |
| TC-BU-002 | Update segment times | Times updated correctly |
| TC-BU-003 | Update with invalid segment IDs | Error returned for invalid IDs |
| TC-BU-004 | Update with overlapping segments | Handled according to rules |

### 4. Merge Segments

| Test Case | Description | Expected Result |
|-----------|-------------|-----------------|
| TC-MS-001 | Merge adjacent segments within threshold | Segments merged |
| TC-MS-002 | Don't merge segments with large gap | Segments kept separate |
| TC-MS-003 | Merge preserves max confidence | Highest confidence kept |
| TC-MS-004 | Merge preserves tier | Original tier maintained |
| TC-MS-005 | Merge multiple segments in chain | All adjacent merged |

**Merge Logic:**
- Two segments are mergeable if `gap <= merge_threshold`
- Merged segment inherits:
  - Start: earliest start time
  - End: latest end time
  - Confidence: maximum confidence
  - Tier: original tier name

### 5. Split Segment

| Test Case | Description | Expected Result |
|-----------|-------------|-----------------|
| TC-SS-001 | Split segment at midpoint | Two equal segments |
| TC-SS-002 | Split preserves label | Both halves have original label |
| TC-SS-003 | Split preserves confidence | Both halves have original confidence |
| TC-SS-004 | Split at boundary time | Valid split |
| TC-SS-005 | Split with invalid time | Error returned |

### 6. Export to ELAN (New File)

**Endpoint:** `POST /api/segments/export`

| Test Case | Description | Expected Result |
|-----------|-------------|-----------------|
| TC-EN-001 | Export segments to new file | File created successfully |
| TC-EN-002 | Export with video link | Video link in output file |
| TC-EN-003 | Export to invalid path | 400/403/500 Error |
| TC-EN-004 | Export empty segment list | Empty valid ELAN file created |
| TC-EN-005 | Export roundtrip preserves data | Reload returns same data |

**Request Schema:**
```json
{
  "segments": [SegmentData],
  "output_path": str,
  "video_path": str | null
}
```

### 7. Export to ELAN (Add Tier)

| Test Case | Description | Expected Result |
|-----------|-------------|-----------------|
| TC-AT-001 | Add tier to existing file | New tier added |
| TC-AT-002 | Preserve original content | All original tiers intact |
| TC-AT-003 | Block overwriting source | ValueError raised |
| TC-AT-004 | Handle duplicate tier names | Unique name generated |
| TC-AT-005 | Add tier with custom name | Uses specified name |

### 8. Evaluate Predictions

**Endpoint:** `POST /api/segments/evaluate`

| Test Case | Description | Expected Result |
|-----------|-------------|-----------------|
| TC-EP-001 | Evaluate with valid files | Metrics returned |
| TC-EP-002 | Evaluate with strict tolerance | Lower metrics |
| TC-EP-003 | Evaluate with lenient tolerance | Higher metrics |
| TC-EP-004 | Evaluate with missing file | 500 Error |
| TC-EP-005 | Evaluate with invalid path | 403/500 Error |

**Response Schema:**
```json
{
  "boundary_precision": float (0-1),
  "boundary_recall": float (0-1),
  "boundary_f1": float (0-1),
  "mean_iou": float (0-1)
}
```

**Metrics Definitions:**
- **Boundary Precision:** Fraction of predicted boundaries within tolerance of a reference
- **Boundary Recall:** Fraction of reference boundaries within tolerance of a prediction
- **Boundary F1:** Harmonic mean of precision and recall
- **Mean IoU:** Mean intersection-over-union of matched segments

## Edge Cases

### Segment Validation
| Test Case | Description | Expected Result |
|-----------|-------------|-----------------|
| TC-EC-001 | Zero duration segment | Allowed (start == end) |
| TC-EC-002 | Very long segment (1+ hour) | Handled correctly |
| TC-EC-003 | Unicode labels | Preserved correctly |
| TC-EC-004 | Special characters in labels | Handled/escaped |
| TC-EC-005 | Overlapping segments | IoU calculated correctly |
| TC-EC-006 | Negative start time | Validation error |
| TC-EC-007 | End before start | Validation error |

### API Model Validation
| Test Case | Description | Expected Result |
|-----------|-------------|-----------------|
| TC-MV-001 | SegmentData with defaults | Uses default values |
| TC-MV-002 | SegmentData with all fields | All fields preserved |
| TC-MV-003 | SegmentationRequest defaults | fps=25, min_duration=0.1 |
| TC-MV-004 | SegmentationEvalRequest defaults | tolerance_sec=0.1 |

### Concurrency
| Test Case | Description | Expected Result |
|-----------|-------------|-----------------|
| TC-CC-001 | Concurrent segment loads | All requests succeed |
| TC-CC-002 | Concurrent exports | No file conflicts |
| TC-CC-003 | Concurrent evaluations | Independent results |

## Security Tests

| Test Case | Description | Expected Result |
|-----------|-------------|-----------------|
| TC-SEC-001 | Path traversal (../) | 403 Forbidden |
| TC-SEC-002 | Null byte injection | 403 Forbidden |
| TC-SEC-003 | URL-encoded traversal | 403 Forbidden |
| TC-SEC-004 | Access outside allowed roots | 403 Forbidden |
| TC-SEC-005 | Symlink attack | Path resolved, access denied |

## Performance Tests

| Test Case | Description | Expected Result |
|-----------|-------------|-----------------|
| TC-PF-001 | Load large ELAN file (1000+ segments) | < 2 seconds |
| TC-PF-002 | Export large segment list | < 2 seconds |
| TC-PF-003 | Evaluate with many segments | < 5 seconds |
| TC-PF-004 | Concurrent load requests (10x) | All succeed |

## Test Fixtures

### Sample ELAN File
```python
@pytest.fixture
def sample_elan_file(temp_dir):
    segments = SegmentList([
        Segment(start=0.0, end=1.0, label="HELLO", tier="Gloss"),
        Segment(start=1.5, end=2.5, label="WORLD", tier="Gloss"),
        Segment(start=0.0, end=3.0, label="Hello world", tier="Translation"),
    ])
    path = temp_dir / "test.eaf"
    write_eaf(segments, path)
    return path
```

### Mock Feature Files
```python
@pytest.fixture
def mock_angle_features(temp_dir):
    features = torch.randn(100, 104)  # 100 frames, 104 features
    path = temp_dir / "angles.pt"
    torch.save(features, path)
    return path
```

### Temporary Directory with Path Validation
```python
@pytest.fixture
def temp_dir():
    with tempfile.TemporaryDirectory() as tmpdir:
        tmpdir_path = Path(tmpdir)
        # Add to allowed roots for testing
        api_deps.ALLOWED_ROOTS.append(tmpdir_path.resolve())
        yield tmpdir_path
        # Cleanup allowed roots
```

## Running Tests

### All Segmentation Tests
```bash
pytest tests/api/test_segments.py -v
```

### Specific Test Class
```bash
pytest tests/api/test_segments.py::TestLoadSegments -v
```

### Specific Test Case
```bash
pytest tests/api/test_segments.py::TestLoadSegments::test_load_segments_success -v
```

### With Coverage
```bash
pytest tests/api/test_segments.py --cov=sltk/api/routers/segments --cov-report=html
```

### Run Only Security Tests
```bash
pytest tests/api/test_segments.py -k "traversal or injection or forbidden" -v
```

## Test Coverage Goals

| Component | Target Coverage |
|-----------|-----------------|
| `/api/segments/load` | 100% |
| `/api/segments/detect` | 90% (mocked) |
| `/api/segments/export` | 100% |
| `/api/segments/evaluate` | 100% |
| Model validation | 100% |
| Error handling | 100% |

## Integration with CI/CD

Tests are automatically run on:
- Pull requests to main branch
- Push to main branch
- Nightly builds

Test matrix:
- Python 3.9, 3.10, 3.11
- Ubuntu latest
- With and without GPU dependencies

## Known Limitations

1. **Model-dependent tests:** Full segmentation detection tests require model weights
2. **Feature file format:** Tests assume PyTorch (.pt) and LZMA (.lzma) formats
3. **Path validation:** Tests must add temp directories to ALLOWED_ROOTS

## Changelog

| Version | Date | Changes |
|---------|------|---------|
| 1.0.0 | 2026-02-02 | Initial test plan |

## Author

BE-9 (QA Engineer) - API Testing Specialist
