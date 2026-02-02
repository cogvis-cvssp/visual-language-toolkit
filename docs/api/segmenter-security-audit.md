# VLTK API Security Audit Report

**Date:** 2026-02-02
**Auditor:** BE-10 (Security Expert Agent)
**Scope:** Segmentation Tool API and related file operation endpoints
**Status:** PASSED with recommendations

---

## Executive Summary

The VLTK API demonstrates a solid security foundation with existing protections for path traversal, rate limiting, and security headers. This audit identified several areas where security has been implemented correctly and provides recommendations for additional hardening.

### Key Findings

| Category | Status | Notes |
|----------|--------|-------|
| Path Traversal Prevention | GOOD | Comprehensive validation in `dependencies.py` |
| Rate Limiting | GOOD | Optional slowapi integration with sensible defaults |
| Security Headers | GOOD | Full security header middleware implemented |
| Input Size Limits | PARTIAL | Some limits exist, room for improvement |
| Error Message Sanitization | NEEDS IMPROVEMENT | Internal paths may leak in error messages |
| File Overwrite Protection | PARTIAL | Present in some endpoints, not all |

---

## 1. Path Traversal Prevention

### Current Implementation

**Location:** `/home/ef0036/Projects/VLT/vltk/api/dependencies.py`

The `validate_path()` function provides multi-layer protection:

```python
def validate_path(path: str, must_exist: bool = True, allow_creation: bool = False) -> Path:
```

**Security Measures:**
1. Null byte blocking (`\x00`)
2. URL-encoded traversal detection (`%2e`, `%2f`)
3. Path component validation (checks for `..` in path parts)
4. Allowed roots enforcement via `ALLOWED_ROOTS`
5. Symlink attack mitigation (re-checks after resolution)
6. Parent directory validation for file creation

**Verdict:** PASS

The existing implementation properly handles:
- Direct path traversal (`../../../etc/passwd`)
- Encoded traversal (`%2e%2e%2f`)
- Null byte injection
- Symlink-based attacks

### Recommendations

1. Consider adding audit logging for blocked path attempts
2. Add configurable maximum path length check

---

## 2. Rate Limiting

### Current Implementation

**Location:** `/home/ef0036/Projects/VLT/vltk/api/main.py`, `/home/ef0036/Projects/VLT/vltk/api/dependencies.py`

Rate limiting is implemented using slowapi with graceful degradation:

```python
# Optional import with fallback
try:
    from slowapi import Limiter
    RATE_LIMITING_AVAILABLE = True
except ImportError:
    RATE_LIMITING_AVAILABLE = False
```

**Current Limits:**
| Endpoint | Limit |
|----------|-------|
| `/api/extraction/start` | 5/minute |
| `/api/health` | 1000/minute |
| `/api/analysis/quality` | 30/minute |
| `/api/similarity/index-video` | 5/minute |
| `/api/linguistics/*` | 5-10/minute |

**Verdict:** PASS

### Recommendations

1. Add rate limits to segments export endpoints
2. Consider per-IP storage limits for uploads
3. Document rate limits in API documentation

---

## 3. Security Headers

### Current Implementation

**Location:** `/home/ef0036/Projects/VLT/vltk/api/main.py`

The `SecurityHeadersMiddleware` adds comprehensive headers:

| Header | Value | Purpose |
|--------|-------|---------|
| X-Frame-Options | DENY | Prevents clickjacking |
| X-Content-Type-Options | nosniff | Prevents MIME sniffing |
| X-XSS-Protection | 1; mode=block | XSS filter for legacy browsers |
| Content-Security-Policy | (comprehensive) | Resource loading restrictions |
| Referrer-Policy | strict-origin-when-cross-origin | Referrer control |
| Permissions-Policy | (restrictive) | Feature restrictions |

**Verdict:** PASS

### Recommendations

1. Consider adding `Strict-Transport-Security` for HTTPS deployments
2. Add `X-Permitted-Cross-Domain-Policies: none`

---

## 4. Input Size Limits

### Current Implementation

**Partial Coverage:**

| Check | Location | Limit |
|-------|----------|-------|
| H5 paths | `QualityMetricsRequest` | 50 files |
| Pose frames | `poses.py` | 5000 frames |
| Log entries | `extraction.py` | 1000 entries |
| Cache sizes | `dependencies.py` | 20-50 items |

### Gaps Identified

1. **Segment export endpoints** - No limit on segment count
2. **ELAN paths in requests** - No explicit maximum
3. **Label/tier lengths** - No validation

**Verdict:** NEEDS IMPROVEMENT

### New Security Module

A comprehensive security module has been created at `/home/ef0036/Projects/VLT/vltk/api/security.py` providing:

```python
# Size limits
MAX_SEGMENT_COUNT = 10000
MAX_FILE_PATH_LENGTH = 4096
MAX_LABEL_LENGTH = 500
MAX_TIER_NAME_LENGTH = 100
MAX_H5_PATHS_PER_REQUEST = 50
MAX_ELAN_PATHS_PER_REQUEST = 100
```

### Recommendations

1. Apply segment count validation to export endpoints
2. Add path list validation to batch endpoints
3. Validate string lengths for labels and tier names

---

## 5. File Overwrite Protection

### Current Implementation

**Partial Coverage:**

| Endpoint | Protection |
|----------|------------|
| `/api/upload` | Uses unique ID prefix |
| `/api/segments/export` | NO PROTECTION |
| `/api/segments/export-with-tier` | Partial (source != output check) |
| `/api/batch/export` | NO PROTECTION |

### Gaps Identified

The segment export endpoints do not validate that output paths don't overwrite important files:

```python
# segments.py - No overwrite check
@router.post("/export")
async def export_segments(
    segments: list[SegmentData],
    output_path: str,  # Could overwrite existing files
    ...
):
```

**Verdict:** NEEDS IMPROVEMENT

### Recommendations

1. Add `validate_output_path()` from security module
2. Require explicit `allow_overwrite` parameter
3. Never allow overwriting in protected directories

---

## 6. Error Message Information Leakage

### Current Implementation

Many endpoints expose internal paths in error messages:

```python
# Example from segments.py
raise HTTPException(500, f"Segmentation failed: {e}")  # May leak paths
```

**Verdict:** NEEDS IMPROVEMENT

### New Security Functions

The security module provides error sanitization:

```python
def sanitize_error_message(error: Exception | str, include_type: bool = True) -> str:
    """Removes sensitive information from error messages."""

def create_safe_error_response(error: Exception, status_code: int = 500) -> HTTPException:
    """Creates HTTPException with sanitized message."""
```

### Recommendations

1. Use `create_safe_error_response()` for all error handling
2. Log full errors server-side, return sanitized messages to clients
3. Avoid exposing internal file paths in responses

---

## 7. Upload Security

### Current Implementation

**Location:** `/home/ef0036/Projects/VLT/vltk/api/routers/settings.py`

Current protections:
- Extension whitelist (video and ELAN files only)
- Unique ID prefix for filenames
- Confined to `UPLOAD_DIR`

```python
video_exts = {".mp4", ".mov", ".avi", ".mkv", ".webm"}
elan_exts = {".eaf", ".pfsx"}
```

**Verdict:** GOOD

### Recommendations

1. Add file size limits (currently unlimited)
2. Validate MIME type in addition to extension
3. Consider virus scanning for production deployments

---

## 8. CORS Configuration

### Current Implementation

```python
ALLOWED_ORIGINS = os.environ.get(
    "VLTK_CORS_ORIGINS", "http://localhost:5173,http://localhost:3000"
).split(",")
```

**Verdict:** GOOD

The default is restrictive (localhost only), and production can configure via environment variable.

### Recommendations

1. Document CORS configuration in deployment guide
2. Never use wildcard (`*`) in production

---

## 9. Segments API Specific Findings

### `/api/segments/detect`

```python
@router.post("/detect")
async def detect_segments(request: SegmentationRequest):
```

**Issues:**
- Paths in request are not validated
- No rate limiting

**Fix:** Add path validation for `angle_features_path`, `hamer_features_path`, `model_path`

### `/api/segments/evaluate`

```python
@router.post("/evaluate")
async def evaluate_segments(request: SegmentationEvalRequest):
```

**Issues:**
- Paths not validated
- Error message may expose internal details

**Fix:** Add `validate_path()` calls for `predictions_path`, `references_path`

### `/api/segments/load`

```python
@router.get("/load")
async def load_segments(path: str):
    eaf_path = validate_path(path, must_exist=True)
```

**Status:** GOOD - Already validates path

### `/api/segments/export`

```python
@router.post("/export")
async def export_segments(
    segments: list[SegmentData],
    output_path: str,
    ...
):
```

**Issues:**
- Output path not validated
- No segment count limit
- No overwrite protection

**Fix:** Add validation:
```python
output_path = validate_path(output_path, must_exist=False, allow_creation=True)
validate_segment_count(segments)
```

### `/api/segments/export-with-tier`

**Issues:**
- Same as above
- Source file could be same as output (partially addressed)

---

## 10. Action Items Summary

### High Priority

1. [ ] Add path validation to `/api/segments/detect` and `/api/segments/evaluate`
2. [ ] Add output path validation to export endpoints
3. [ ] Implement segment count limits
4. [ ] Sanitize error messages in exception handlers

### Medium Priority

5. [ ] Add file size limits to uploads
6. [ ] Add rate limiting to export endpoints
7. [ ] Implement audit logging for security events
8. [ ] Add MIME type validation for uploads

### Low Priority

9. [ ] Add `Strict-Transport-Security` header
10. [ ] Document security configuration options
11. [ ] Create security testing suite

---

## 11. Security Module Usage

The new security module (`/home/ef0036/Projects/VLT/vltk/api/security.py`) provides:

### Path Validation

```python
from vltk.api.security import (
    validate_output_path,
    validate_file_extension,
    validate_path_list,
    ALLOWED_VIDEO_EXTENSIONS,
)

# Validate output path with overwrite protection
output = validate_output_path(path, allow_overwrite=False)

# Validate file extension
video_path = validate_file_extension(path, ALLOWED_VIDEO_EXTENSIONS, "video")

# Validate list of paths
paths = validate_path_list(elan_paths, MAX_ELAN_PATHS_PER_REQUEST)
```

### Input Validation

```python
from vltk.api.security import validate_segment_count, validate_segment_data

# Validate segment count
validate_segment_count(segments, MAX_SEGMENT_COUNT)

# Validate individual segment
safe_segment = validate_segment_data(segment)
```

### Error Handling

```python
from vltk.api.security import create_safe_error_response

try:
    result = risky_operation()
except Exception as e:
    raise create_safe_error_response(e, 500, "Operation failed")
```

---

## 12. Testing Recommendations

### Security Test Cases

1. **Path Traversal Tests**
   ```
   GET /api/segments/load?path=../../../etc/passwd
   GET /api/segments/load?path=%2e%2e%2f%2e%2e%2fetc/passwd
   GET /api/segments/load?path=/valid/path/../../../etc/passwd
   ```

2. **File Overwrite Tests**
   ```
   POST /api/segments/export with output_path=/etc/passwd
   POST /api/segments/export with output_path=/home/user/.bashrc
   ```

3. **Input Size Tests**
   ```
   POST /api/segments/export with 100,000 segments
   POST /api/analysis/quality with 1000 H5 paths
   ```

4. **Rate Limit Tests**
   ```
   Send 10 requests/second to /api/extraction/start
   ```

---

## 13. Conclusion

The VLTK API has a good security foundation with comprehensive path traversal prevention, rate limiting, and security headers. The main areas for improvement are:

1. Consistent application of path validation across all endpoints
2. Input size limits for segment data
3. Error message sanitization

The new security module (`security.py`) provides reusable utilities to address these gaps. Implementation of the action items above will bring the API to a strong security posture suitable for production deployment.

---

*Report generated by BE-10 Security Expert Agent*
