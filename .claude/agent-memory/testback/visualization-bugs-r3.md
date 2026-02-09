# Visualization Pipeline Bug Analysis (Round 3)

Date: 2026-02-07
Test file: `tests/test_visualization.py`
New test class: `TestRound3EdgeCases`

## Summary: 8 FAIL, 3 PASS out of 11 new edge-case tests

---

## FAILING TESTS (7 bugs exposed)

### BUG R3-1: Large pixel coordinates crash cv2 (INT32 overflow) [CRITICAL]
**Tests**: `test_draw_mediapipe_huge_pixel_coords_does_not_crash`, `test_draw_wilor_huge_pixel_coords_does_not_crash`, `test_draw_nlf_huge_pixel_coords_does_not_crash`
**File**: `vltk/visualization/skeleton.py:109-110, 123, 140, 145`
**Error**: `cv2.error: (-5:Bad argument) in function 'line' - Can't parse 'pt1'`
**Root cause**: `_draw_connections` and `_draw_joints` call `int(keypoints[i][0])` which produces a Python int. If the value is >= 2^31 (INT32_MAX + 1), cv2.line and cv2.circle cannot parse it as a C int32 and raise an error. The `np.isfinite()` guard added in Round 2 only catches NaN/Inf, NOT huge finite values. Corrupted H5 data or bad extractors can produce coords like 1e10 or 1e15.
**Fix**: Add range clipping before `int()` conversion: `x = max(-2**31, min(2**31-1, int(kpt[0])))`, or add an `INT32_MIN <= val <= INT32_MAX` check and skip out-of-range values.

### BUG R3-2: MediaPipe renderer ignores frame_idx [HIGH]
**Test**: `test_mediapipe_renderer_uses_frame_idx_for_sparse_data`
**File**: `vltk/visualization/pipeline.py:119` (`_render_mediapipe`)
**Error**: Frame 3 should have overlay (per frame_idx) but frames 0-1 get it instead
**Root cause**: `_render_mediapipe` accesses `poses[frame_num]` directly (dense indexing) and never uses the `frame_idx` parameter. WiLoR and NLF renderers correctly use `get_frame_detections(f, frame_num, frame_idx)` for sparse indexing, but MediaPipe does not. If a MediaPipe H5 file has sparse data (e.g., 3 poses for a 10-frame video), the poses are drawn on the wrong frames.
**Note**: Initial test passed due to mp4v codec compression artifacts causing non-zero pixel sums on empty frames. Fixed by using a pixel-sum threshold to distinguish real overlay from codec noise. Now correctly FAILS: frames_with_overlay=[0, 1] instead of expected [3, 7].
**Fix**: Refactor `_render_mediapipe` to use `get_frame_detections` like the other renderers, or add explicit dense/sparse detection.

### BUG R3-3: Cached VizJob hardcodes total_frames=0 [MEDIUM]
**Test**: `test_cached_vizjob_has_nonzero_total_frames`
**File**: `vltk/api/routers/visualization.py:109-115`
**Error**: `assert 0 > 0` -- data["total_frames"] is 0
**Root cause**: When returning a cached result, the code constructs `VizJob(total_frames=0, current_frame=0)`. The actual frame count is not stored anywhere accessible when serving cached results. The frontend may rely on total_frames for progress display.
**Fix**: Either store total_frames in the cached overlay metadata (e.g., sidecar JSON), or read it from the overlay video using cv2 when serving cached results.

### BUG R3-4: SMPLX joints 52-54 (jaw/eyes) silently dropped [MEDIUM]
**Test**: `test_nlf_draws_all_55_joints`
**File**: `vltk/visualization/skeleton.py:248-267`
**Error**: Joints 52-54 not drawn, region sum is 0
**Root cause**: `draw_nlf_body` processes `joints[:22]` (body), `joints[22:37]` (left hand), `joints[37:52]` (right hand) = 52 joints. Indices 52, 53, 54 (the SMPL-X jaw and eye joints) are never drawn. The function documents "22 body + 15 left hand + 15 right hand + 3 extra" but only draws 52/55.
**Fix**: Add a section to draw joints 52-54 as dots (body color, no connections needed), or document that they're intentionally excluded.

### BUG R3-5: TOCTOU race in job dedup [HIGH]
**Test**: `test_concurrent_generate_requests_produce_single_job`
**File**: `vltk/api/routers/visualization.py:117-126`
**Error**: Two different job_ids created for the same output
**Root cause**: The dedup check (scanning `_jobs` under lock at line 118-121) and the job creation (`_set_job` at line 126) are in separate lock acquisitions. Between unlocking after the dedup scan and re-locking for `_set_job`, another concurrent request passes the same dedup check and creates a duplicate job. This is a classic Time-Of-Check-Time-Of-Use (TOCTOU) vulnerability.
**Fix**: Make the dedup check and job creation atomic -- perform both under a single lock acquisition. E.g.:
```python
with _jobs_lock:
    for jid, job in _jobs.items():
        if job.output_path == str(output_path) and job.status in ("pending", "running"):
            return job
    job_id = str(uuid.uuid4())[:8]
    job = VizJob(job_id=job_id, status="pending", output_path=str(output_path))
    _jobs[job_id] = job
```

### BUG R3-6: _reencode_h264 leaks temp file on unexpected exceptions [LOW]
**Test**: `test_reencode_h264_leaks_temp_on_unexpected_exception`
**File**: `vltk/visualization/pipeline.py:261`
**Error**: Temp file exists after RuntimeError
**Root cause**: The except clause only catches `(CalledProcessError, TimeoutExpired, OSError)`. Any other exception type (e.g., RuntimeError) propagates without cleaning up the `.tmp.mp4` file. If ffmpeg is called through a wrapper that raises RuntimeError, the temp file leaks.
**Fix**: Use `try/finally` instead of `try/except` for cleanup, or broaden the except to `except Exception`.

---

## PASSING TESTS (3 edge cases that ARE handled)

1. `test_to_pixels_all_zero_coords_not_double_scaled` -- PASS: zeros scale to zeros, then zero-check skips them
2. `test_to_pixels_negative_normalized_coords_partially_visible` -- PASS: positive-half coords are drawn correctly
3. `test_pipeline_zero_frame_video` -- PASS: zero-frame video is handled gracefully (RuntimeError for empty file or empty output)
