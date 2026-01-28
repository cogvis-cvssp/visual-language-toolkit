# VLTK Critic Report

**Generated:** 2026-01-28
**Reviewer:** Critic Agent

This report identifies additional issues beyond the original 75 documented in CODEBASE_ISSUES.md, potential regression risks from fixes, and architectural concerns.

---

## New Issues Found

### Security Issues

#### SEC-01: Insufficient Input Validation on API Endpoints
**Severity:** High

Several endpoints accept user-provided file paths without calling `validate_path()`:

| Endpoint | File | Line |
|----------|------|------|
| `POST /api/videos/discover` | main.py | ~408 |
| `POST /api/extraction/start` | main.py | ~520 |
| `POST /api/features/detect` | main.py | ~2516 |
| `GET /api/features/scan` | main.py | ~2578 |
| `POST /api/batch/export` | main.py | ~2657 |
| `POST /api/segments/export` | main.py | ~1309 |

These endpoints allow users to specify arbitrary paths without checking against `ALLOWED_ROOTS`, potentially allowing read/write access to sensitive locations.

#### SEC-02: CORS Configuration Too Permissive
**Severity:** Medium
**File:** `vltk/api/main.py:35-41`

```python
app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
```

While origins are configurable, using `allow_credentials=True` with `allow_methods=["*"]` is overly permissive. If misconfigured (e.g., `VLTK_CORS_ORIGINS="*"`), this could enable CSRF attacks.

#### SEC-03: Job/Log Storage Unbounded Growth
**Severity:** Medium
**File:** `vltk/api/main.py:96-99`

```python
jobs: dict[str, ExtractionJob] = {}
job_logs: dict[str, list[str]] = {}
```

In-memory storage grows without bound. While logs are capped per-job (1000 entries), jobs themselves are never cleaned up. Long-running servers could exhaust memory. The comment acknowledges this: "use Redis/DB in production" but no cleanup mechanism exists.

#### SEC-04: Model Download Without Verification
**Severity:** Medium
**File:** `vltk/extraction/mediapipe.py:129-132`

```python
urllib.request.urlretrieve(
    "https://storage.googleapis.com/mediapipe-models/...",
    pose_model_path,
)
```

Model files are downloaded over HTTPS but without checksum verification. A MITM attack could serve malicious model files.

---

### Performance Issues

#### PERF-01: Blocking I/O in Async Endpoints
**Severity:** High
**File:** `vltk/api/main.py` (multiple endpoints)

Many async endpoint handlers perform blocking operations:

- File I/O: `open()`, `json.load()`, `Path.iterdir()`, `os.walk()`
- Heavy computation: `load_poses_h5()`, `read_eaf()`, loading datasets
- No use of `asyncio.to_thread()` or background workers

This blocks the event loop on a single-worker setup, causing request queuing. Example:

```python
@app.get("/api/poses/load")
async def load_poses(...):
    # These are blocking!
    poses = load_poses_h5(h5_path)  # reads file synchronously
    return {"data": poses.data.tolist()}  # CPU-intensive conversion
```

#### PERF-02: Large Data Serialization
**Severity:** High
**File:** `vltk/api/main.py:1168`

```python
"data": poses.data.tolist(),  # Converts entire numpy array to nested Python lists
```

For a 1000-frame video with 75 keypoints and 3 coordinates, this creates 225,000 Python float objects. The JSON serialization is extremely slow and memory-intensive.

#### PERF-03: No Connection Pooling for Database Operations
**Severity:** Medium

The manifest cache and settings file I/O are performed without connection pooling. Each request opens and closes files independently, creating unnecessary overhead.

#### PERF-04: Redundant Dataset Loading
**Severity:** Medium
**File:** `vltk/api/main.py:1679-1683`

```python
dataset_cls = DATASETS[name]
dataset = dataset_cls(split=split)  # Loads full index
```

Dataset initialization loads the full index on every request. For large datasets, this causes significant latency. No caching of initialized datasets.

#### PERF-05: Video Streaming Reads Entire Chunks
**Severity:** Low
**File:** `vltk/api/main.py:2458-2468`

The streaming implementation reads 1MB chunks which is reasonable, but doesn't use `sendfile()` system call or async file reads, limiting throughput.

---

### Thread Safety & Race Conditions

#### RACE-01: Global Mutable State Without Locks
**Severity:** High
**File:** `vltk/api/main.py`

Multiple global mutable structures without thread safety:

```python
jobs: dict[str, ExtractionJob] = {}          # Line 96
job_logs: dict[str, list[str]] = {}           # Line 99
_manifest_cache: dict[str, tuple[...]] = {}   # Line 2873
_server_logs = []                              # Line ~3838
```

With multiple workers (uvicorn workers > 1), these will be duplicated per-process and won't synchronize. Within a single process with multiple threads (backgroundtasks), concurrent modifications could corrupt data.

#### RACE-02: Extraction Job State Updates
**Severity:** High
**File:** `vltk/api/main.py:640-759`

The `run_extraction_pipeline` background task modifies job state while other coroutines/threads may read it:

```python
job.status = "running"  # Modified in background task
job.processed_videos = i  # No synchronization
```

If FastAPI handles concurrent requests checking `job.status`, they could see inconsistent state (e.g., partial updates to `stage_statuses` dict).

#### RACE-03: Config Singleton Race Condition
**Severity:** Low
**File:** `vltk/config.py:308-311`

```python
def get_config() -> VLTKConfig:
    global _config
    if _config is None:
        _config = VLTKConfig()  # Race window: two threads could create two instances
    return _config
```

Minor race condition in singleton initialization. Could result in duplicate config instances briefly.

---

### Resource Management Issues

#### RES-01: WiLoR Extractor Missing close() Method
**Severity:** Medium
**File:** `vltk/extraction/wilor.py`

Unlike `MediaPipeExtractor` which has a `close()` method (line 372-385), `WiLoRExtractor` has no cleanup method. GPU resources and model memory may not be properly released.

#### RES-02: NLF Extractor Missing close() Method
**Severity:** Medium
**File:** `vltk/extraction/nlf.py`

Same issue as above. No explicit resource cleanup.

#### RES-03: OpenCV VideoCapture Not Guaranteed Released
**Severity:** Low
**File:** `vltk/extraction/base.py:209-217`

```python
cap = cv2.VideoCapture(str(video_path))
info = {...}
cap.release()  # If an exception occurs above, release is never called
```

Should use try/finally or context manager pattern.

#### RES-04: H5 File Handle Leaks on Error
**Severity:** Low
**File:** `vltk/io/h5.py`

If an exception occurs while processing H5 file data (after opening), the file handle may not be properly closed. Uses `with` statement correctly but nested operations could still leak.

---

### Architecture Concerns

#### ARCH-01: Monolithic API File
**Severity:** Medium
**File:** `vltk/api/main.py` (~4000+ lines)

The API file is extremely large and handles:
- Video discovery
- Extraction pipelines
- Pose data access
- Segmentation
- Dataset management
- Linguistic analysis
- Research utilities
- File uploads
- Settings management
- Server logging

**Recommendation:** Split into router modules:
- `routers/videos.py`
- `routers/extraction.py`
- `routers/poses.py`
- `routers/datasets.py`
- `routers/analysis.py`
- `routers/system.py`

#### ARCH-02: Missing Dependency Injection
**Severity:** Medium

Services are created inline in handlers:
```python
from vltk.extraction.mediapipe import MediaPipeExtractor
extractor = MediaPipeExtractor(mp_config)
```

No dependency injection pattern means:
- Difficult to mock for testing
- No lifecycle management
- Duplicate instantiation

#### ARCH-03: Inconsistent Error Handling Strategy
**Severity:** Medium

Three different error handling patterns used:
1. Raise HTTPException immediately
2. Catch and re-raise with HTTPException
3. Return error objects in response

Example of inconsistency:
```python
# Pattern 1: Direct raise
if not path.exists():
    raise HTTPException(404, "Not found")

# Pattern 2: Catch and wrap
except Exception as e:
    raise HTTPException(500, f"Failed: {e}")

# Pattern 3: Return error object
return VideoQualityMetrics(path=path, error=str(e))
```

#### ARCH-04: Circular Import Risks
**Severity:** Low

Heavy use of local imports to avoid circular imports:
```python
def validate_path(...):
    from vltk.config import get_config  # Why local?
```

This suggests circular import issues that should be resolved through proper architecture.

#### ARCH-05: No API Versioning
**Severity:** Medium

All endpoints are under `/api/` with no version prefix. Breaking changes have no migration path.

---

### Frontend State Management Issues

#### FE-01: Large Video Array Persisted Partially
**Severity:** Low
**File:** `frontend/src/stores/appStore.ts:509-516`

```typescript
partialize: (state) => ({
  dataSource: state.dataSource.type !== 'none' ? {
    ...
    videos: [],  // Intentionally empty, but context is lost
  } : state.dataSource,
})
```

The comment says "Don't persist videos array - too large" but this loses context when resuming. User returns to see "0 videos" until re-scanned.

#### FE-02: No Error State Reset
**Severity:** Low

When data source changes, error states from previous operations aren't cleared. Users may see stale error messages.

#### FE-03: React Query Cache Not Invalidated on Source Change
**Severity:** Low

When switching datasets, cached query results for endpoints like `/datasets/{name}/vocabulary` aren't invalidated. Users may see stale data from previous dataset.

---

### Missing Features & Inconsistencies

#### MISS-01: No Request Rate Limiting
**Severity:** Medium

No rate limiting on any endpoints. Heavy users could DOS the server with rapid requests, especially to expensive endpoints like extraction.

#### MISS-02: No Request Logging/Audit Trail
**Severity:** Low

No structured logging of API requests for debugging or audit purposes. Only extraction jobs have logging.

#### MISS-03: Inconsistent Response Format
**Severity:** Low

Some endpoints return wrapped responses, others return raw data:
```python
# Wrapped
return {"dataset": name, "videos": videos, "total": len(videos)}

# Raw
return stats.to_dict()
```

---

## Potential Regression Risks

### If Path Validation is Added to All Endpoints

**Risk:** Breaking legitimate use cases
- Users with datasets outside `/vol/research` and `/home` will be blocked
- Need migration path and documentation update
- Consider environment variable for adding allowed paths

### If Async Operations are Properly Awaited

**Risk:** Performance regression under low load
- `asyncio.to_thread()` has overhead for small operations
- Need benchmarking to determine threshold for async vs sync

### If Global State is Replaced with Proper Storage

**Risk:** State loss during deployment
- In-memory jobs won't persist across restarts
- Need Redis/database migration strategy
- Consider serialization format compatibility

### If API File is Split into Routers

**Risk:** Import path changes
- Frontend may have hardcoded assumptions about import structure
- Internal cross-module dependencies need careful handling

### If Extractors Get close() Methods

**Risk:** Existing code may not call cleanup
- `extract_wilor()` convenience function doesn't call close
- Need to ensure all call sites handle cleanup

---

## Recommendations

### Immediate Actions (Critical)

1. **Add path validation to all file-access endpoints** (SEC-01)
   - Create a decorator `@validate_file_path` for consistency
   - Update allowed roots via environment variable

2. **Add thread locks to global mutable state** (RACE-01, RACE-02)
   - Use `threading.Lock()` for job updates
   - Consider using `asyncio.Lock()` for async-safe operations

3. **Move blocking I/O to thread pool** (PERF-01)
   ```python
   import asyncio
   data = await asyncio.to_thread(load_poses_h5, path)
   ```

### Short-term Actions (High Priority)

4. **Implement job cleanup mechanism**
   - Add TTL for completed jobs (24 hours)
   - Background task to prune old jobs

5. **Add checksum verification for model downloads** (SEC-04)
   - Maintain checksums in code or config
   - Verify after download

6. **Add close() to WiLoR and NLF extractors** (RES-01, RES-02)
   - Follow MediaPipeExtractor pattern
   - Update convenience functions to ensure cleanup

### Medium-term Actions

7. **Split API into router modules** (ARCH-01)
   - One module per domain area
   - Shared dependencies in separate module

8. **Implement proper streaming for pose data** (PERF-02)
   - Use chunked responses
   - Consider binary format (msgpack, protobuf)

9. **Add API versioning** (ARCH-05)
   - Move to `/api/v1/` prefix
   - Document deprecation policy

10. **Add rate limiting** (MISS-01)
    - Use `slowapi` or similar
    - Per-endpoint limits based on cost

---

## Summary Statistics

| Category | Original Issues | New Issues | Total |
|----------|-----------------|------------|-------|
| Security | 3 | 4 | 7 |
| Performance | 4 | 5 | 9 |
| Thread Safety | 0 | 3 | 3 |
| Resource Management | 0 | 4 | 4 |
| Architecture | 0 | 5 | 5 |
| Frontend | 0 | 3 | 3 |
| Missing Features | 0 | 3 | 3 |
| **Total New** | - | **27** | - |

Combined with original 75+ issues, total known issues: **~102+**

---

## Appendix: Files Most in Need of Refactoring

1. **`vltk/api/main.py`** - 4000+ lines, multiple concerns, security issues
2. **`vltk/extraction/wilor.py`** - Missing resource cleanup
3. **`vltk/extraction/nlf.py`** - Missing resource cleanup
4. **`vltk/data/datasets/base.py`** - O(n) lookups
5. **`vltk/config.py`** - Race condition in singleton

---

*End of Critic Report*
