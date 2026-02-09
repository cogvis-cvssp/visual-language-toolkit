# Visualization Pipeline Bug Analysis (Round 1)

Date: 2026-02-07
Test file: `tests/test_visualization.py`
New test classes: `TestSkeletonEdgeCases`, `TestPipelineEdgeCases`, `TestVisualizationAPIEdgeCases`

## Summary: 7 FAIL, 8 PASS out of 15 new edge-case tests

---

## FAILING TESTS (7 bugs exposed)

### BUG 1: NaN keypoints crash `int()` [CRITICAL]
**Test**: `test_draw_mediapipe_nan_keypoints_does_not_crash`
**File**: `vltk/visualization/skeleton.py:102`
**Error**: `ValueError: cannot convert float NaN to integer`
**Root cause**: `_draw_connections` calls `int(keypoints[i][0])` without checking for NaN first. The `(x1 == 0 and y1 == 0)` skip only catches zeros, not NaN.
**Fix**: Add `np.isfinite()` check before `int()` conversion, or use `np.nan_to_num()` on the array.

### BUG 2: Inf keypoints crash `int()` [CRITICAL]
**Test**: `test_draw_mediapipe_inf_keypoints_does_not_crash`
**File**: `vltk/visualization/skeleton.py:102`
**Error**: `OverflowError: cannot convert float infinity to integer`
**Root cause**: Same location as BUG 1. `int(np.inf)` overflows.
**Fix**: Same fix as BUG 1.

### BUG 3: Partial NaN poisons `to_pixels` heuristic [HIGH]
**Test**: `test_draw_mediapipe_partial_nan_skips_bad_joints`
**File**: `vltk/visualization/skeleton.py:170`
**Error**: `ValueError: cannot convert float NaN to integer` (crashes before assertion)
**Root cause**: `result.max()` returns NaN if ANY value is NaN. `NaN < 2.0` is `False`, so normalization is skipped for ALL keypoints (even valid ones). Then `int(NaN)` crashes at line 102.
**Fix**: Use `np.nanmax()` instead of `result.max()`, and guard `int()` with `np.isfinite()`.

### BUG 4: `to_pixels` heuristic misclassifies small pixel coords [MEDIUM]
**Test**: `test_draw_mediapipe_small_pixel_coords_treated_as_normalized`
**File**: `vltk/visualization/skeleton.py:170`
**Error**: Assertion fails -- no pixels drawn where expected
**Root cause**: Keypoints at pixel (1.5, 1.5) have `max() < 2.0`, so they're wrongly treated as normalized 0-1 coords and scaled to (1.5*1920, 1.5*1080) = (2880, 1620) which is off-screen.
**Fix**: Replace the heuristic with explicit metadata (e.g., "normalized" flag), or check if coords are within frame bounds after scaling.

### BUG 5: NLF joints 22-24 are silently dropped [MEDIUM]
**Test**: `test_nlf_body_joint_index_mapping`
**File**: `vltk/visualization/skeleton.py:239-244`
**Error**: Assertion fails -- joints 22-24 not drawn
**Root cause**: `draw_nlf_body` slices `body_joints = joints[:22]` and `left_hand = joints[25:40]`. Joints 22, 23, 24 (indices 22-24) fall in the gap and are never drawn.
**Note**: This may be intentional for SMPL-X topology (22=jaw, 23=left_eye, 24=right_eye), but the docstring says "22 body + 15 left hand + ..." which implies contiguous indexing. The gap is undocumented.

### BUG 6: Duplicate job detection fails for pending jobs [HIGH]
**Test**: `test_duplicate_job_detection_for_pending_jobs`
**File**: `vltk/api/routers/visualization.py:119-121`
**Error**: Two requests create two different job_ids
**Root cause**: The dedup loop checks `job.output_path == str(output_path)`, but `VizJob` is created with `output_path=None` (default). So `None == "/path/to/overlay.mp4"` is always `False`. A pending job is NEVER detected as duplicate.
**Fix**: Set `output_path` on the VizJob at creation time (before adding to background tasks), or compare against a computed expected output path.

### BUG 7: `_output_path_for` escapes workspace directory [HIGH]
**Test**: `test_output_path_convention_with_flat_h5`
**File**: `vltk/api/routers/visualization.py:41-43`
**Error**: Output path `/tmp/overlays/test_mediapipe_skeleton.mp4` is outside workspace dir
**Root cause**: `_output_path_for` computes `h5_path.parent.parent / "overlays"`. If the H5 file is not nested in a `features/` subdirectory, `parent.parent` goes above the workspace root. For example, H5 at `/workspace/video.h5` produces overlays at `/overlays/`.
**Fix**: Use `h5_path.parent / "overlays"` or validate the output is within allowed roots.

---

## PASSING TESTS (8 edge cases that ARE handled)

1. `test_draw_wilor_hands_3d_keypoints` -- PASS: 3-column kpts work because `_draw_connections` only reads `[0]` and `[1]`
2. `test_wilor_video_longer_than_h5_data` -- PASS: `get_frame_detections` returns (-1,-1) for out-of-range frames
3. `test_mediapipe_sparse_h5_misses_frames` -- PASS: doesn't crash (but silently misaligns frames)
4. `test_negative_frame_idx_values` -- PASS: `get_frame_detections` checks `start_idx < 0`
5. `test_reencode_h264_failure_cleans_temp_file` -- PASS: CalledProcessError is caught, temp file cleaned
6. `test_reencode_h264_uncaught_exception_type` -- PASS: RuntimeError propagates as expected (documented behavior)
7. `test_progress_callback_total_matches_actual_frames` -- PASS: total is consistent from CAP_PROP_FRAME_COUNT
8. `test_check_overlay_ignores_video_path_validation` -- PASS: design issue but not a crash (video_path unused in /check)
