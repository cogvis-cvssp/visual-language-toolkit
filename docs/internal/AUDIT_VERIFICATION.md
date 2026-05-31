# Audit Verification Status (audit-fixes branch working tree)

Generated from the audit-verify workflow over AUDIT_FINDINGS.md.

**Total findings checked:** 141  
**By status (at verification time):** FIXED=124, PARTIAL=9, NOT_FIXED=8  
**By severity:** CRITICAL=1, HIGH=23, MEDIUM=65, LOW=52  

## Resolution after verification (this pass)

The 17 partial/not-fixed gaps were then actioned:

**Completed:**
- `nms-2` (HIGH) — threaded the true fps through every NMS detector (`blinks/eyes/mouth/head` + `runner`), so CSV/JSON `duration_ms`/`width_ms` are correct for non-25fps video (regression test added).
- `test-quality-5` (MEDIUM) — added `tests/test_config.py` (26 tests) covering env-var overrides + default-path resolution.
- `config-packaging-3` (LOW) — removed the non-existent `data` extra from CI `test.yml`.
- `config-packaging-9` (LOW) — added `validation = [jsonschema]` and `tables = [pandas]` extras (both are real runtime-optional imports).
- `io-elan-8` (LOW) — fixed naive-local-time/`+00:00` mislabel in `elan_roundtrip.py` (UTC-aware, mirroring `elan.py`).
- `error-handling-8` (LOW) — converted diagnostic `print()` → logging in `nms/processing/adaptive.py` and `segmenter_v2.py` (the cited `nms/processing/pipeline.py` does not exist; `validity.py` was already converted).
- `test-quality-6` (LOW) — moved the 5 non-test `run_*.py`/`extract_missing_glosses.py` scripts out of `tests/` to `scripts/experiments/`.
- `deadcode-1` + `visualization-5` (LOW) — deleted the orphaned `nms/overlay/` package (renderer/drawing, zero callers).
- `deadcode-2` (LOW) — deleted orphaned `SignSegmenterV2` + `_signsegmentor_v2/` subtree (this also removed the dead code that hosted the original CRITICAL `segmentation-2`).
- `deadcode-10` (LOW) — deleted unreferenced `find_video_path`, `merge_mouth_events`, `filter_by_side` (re-verified: `detect_mouth_open` is **live**, audit was wrong — left in place).
- `nms-5` (LOW) — promoted `as_valid_mask` to a shared helper and applied the `valid` frame-mask consistently across mouth/eyes/blink detectors.
- Stale test: updated `test_signrep_integration::test_embed_video_all_aggregations` to match the intended `mean`/`max`-only behavior (`first`/`last` were deliberately removed by the audit fix); added an unsupported-aggregation-raises test.

**Deliberately deferred (judgment calls, documented):**
- `segmentation-6` / `error-handling-3` (MEDIUM/LOW) — `torch.load(weights_only=False)` left documented as a trust boundary; checkpoints resolve from operator-controlled local paths, so this is not a remote-RCE vector. Hardening to `weights_only=True` risks breaking legitimate checkpoint loads.
- `io-elan-4` (MEDIUM) — the audit itself filed this as *Uncertain*; only triggers on schema-invalid EAF (TIER_ID is `#REQUIRED` and unique), so it is a marginal robustness gap, not a real triggerable bug.
- `security-4` (LOW) — real MediaPipe model checksums are unknown without trusting a first download; left as a follow-up rather than baking in placeholder hashes.
- `processing-2` (LOW) — the audit filed this as *Uncertain*; the affected angle functions are documented legacy with no live consumer.

## Findings NOT fully actioned (snapshot at verification time)

### [io-elan-4] — MEDIUM — **NOT_FIXED**
- file: `/home/ef0036/Projects/VLT/sltk/io/elan_roundtrip.py`
- The defective dict-comprehension/remove-all/re-insert logic is still present verbatim; however the audit itself filed this under 'Uncertain' as only triggerable on schema-invalid input (TIER_ID is #REQUIRED & unique) that the rest of the class already mishandles, so it is a marginal/non-spec robustness gap rather than a real triggerable bug.

### [test-quality-5] — MEDIUM — **NOT_FIXED**
- file: `/home/ef0036/Projects/VLT/tests/test_config.py`
- Still missing entirely: no tests/test_config.py and zero test coverage of sltk/config.py's env-var override and default-path branches.

### [processing-2] — LOW — **NOT_FIXED**
- file: `sltk/processing/features.py`
- Still missing: a NaN/sentinel for all-zero (missing) joints; an empty frame is encoded as a plausible 90-degree angle indistinguishable from real data (low severity, legacy/dead code path).

### [config-packaging-9] — LOW — **NOT_FIXED**
- file: `/home/ef0036/Projects/VLT/pyproject.toml`
- Neither the prescribed `validation` (jsonschema) extra nor any pandas declaration/documentation was added; both deps remain undiscoverable through the package metadata.

### [deadcode-1] — LOW — **NOT_FIXED**
- file: `sltk/nms/overlay/renderer.py`
- The orphaned overlay subsystem (renderer.py, drawing.py, create_annotated_video) was neither deleted nor wired into the CLI; it remains dead with only a self re-export.

### [deadcode-2] — LOW — **NOT_FIXED**
- file: `sltk/segmentation/segmenter_v2.py`
- The orphaned parallel implementation was not removed nor wired into get_runner/CLI; it is still never instantiated (files were only edited for the BEGIN/stitching correctness fixes).

### [security-4] — LOW — **NOT_FIXED**
- file: `sltk/extraction/mediapipe.py`
- Core defect (all MODEL_CHECKSUMS are None -> no verification) is unchanged; lips.py only gained atomic-download/size-check (a different finding, misc-core-4), so no checksum/tamper verification exists at either download site.

### [test-quality-6] — LOW — **NOT_FIXED**
- file: `/home/ef0036/Projects/VLT/tests/run_sr000_merged.py`
- Still missing: the five non-test run_*.py / extract_missing_glosses.py scripts have not been moved out of tests/ into scripts/.

### [nms-2] — HIGH — **PARTIAL**
- file: `/home/ef0036/Projects/VLT/sltk/nms/io/exporters.py`
- ELAN timestamps are now correct, but CSV/JSON duration_ms and blink width_ms are still hardcoded to 25fps and corrupt for non-25fps video, so the 'all duration_ms computations' part of the fix is not done.

### [segmentation-6] — MEDIUM — **PARTIAL**
- file: `/home/ef0036/Projects/VLT/sltk/segmentation/runner.py`
- Only the 'at minimum: document the trust boundary' tier was applied; the actual unsafe deserialization (weights_only=False) remains, so the RCE vector for an attacker-supplied checkpoint is unchanged.

### [io-elan-8] — LOW — **PARTIAL**
- file: `/home/ef0036/Projects/VLT/sltk/io/elan_roundtrip.py`
- Fixed in elan.py but the same defect the audit explicitly flagged at elan_roundtrip.py:154-156 (naive local time + literal +00:00) remains unfixed.

### [nms-5] — LOW — **PARTIAL**
- file: `/home/ef0036/Projects/VLT/sltk/nms/detectors/mouth.py`
- Still missing: valid is neither removed from nor applied in the mouth (2), eyes (3) and blinks (1) detector signatures listed in the finding; only the 3 head detectors were addressed.

### [config-packaging-3] — LOW — **PARTIAL**
- file: `/home/ef0036/Projects/VLT/pyproject.toml`
- Core dead-dependency defect fixed (extra + all entry removed), but the prescribed removal of `data` from the CI install commands in test.yml (lines 33,48) was not done, so CI now requests a non-existent extra.

### [deadcode-10] — LOW — **PARTIAL**
- file: `sltk/nms/io/video.py`
- Only 1 of the 4 helpers (detect_mouth_open) was addressed (wired in); find_video_path, merge_mouth_events, and filter_by_side remain dead/unremoved with zero call sites, and the dead nms/io/video.py module still exists.

### [error-handling-3] — LOW — **PARTIAL**
- file: `sltk/embedding/pipeline.py`
- Logging and an opt-out flag were added, but the recommended fix asked for the unsafe path to be opt-IN (default safe) and a narrowed except; the default still falls back to weights_only=False and the except remains broad.

### [error-handling-8] — LOW — **PARTIAL**
- file: `sltk/nms/processing/validity.py`
- validity.py (the primary file) is fully converted to logging, but the sibling modules pipeline.py, adaptive.py and the explicitly-named segmenter_v2.py:164-168 still emit print() to stdout (still gated by verbose bool rather than log level), so the finding's full scope is not addressed.

### [visualization-5] — LOW — **PARTIAL**
- file: `sltk/nms/overlay/renderer.py`
- Missing: neither deletion of renderer.py/drawing.py + re-export, nor a wiring caller/test was added, so the code is still unreferenced dead code (only the bounds-check half of the alt fix was applied).

## Fully fixed (verified)

cli-1, cli-2, cli-3, cli-4, cli-5, cli-6, concurrency-state-2, concurrency-state-3, config-packaging-1, config-packaging-10, config-packaging-2, config-packaging-4, config-packaging-5, config-packaging-6, config-packaging-8, data-core-1, data-core-2, data-core-3, data-core-4, data-core-5, data-core-6, data-datasets-1, data-datasets-10, data-datasets-2, data-datasets-3, data-datasets-5, data-datasets-6, data-datasets-7, data-datasets-8, data-datasets-9, data-formats-1, deadcode-3, deadcode-4, deadcode-5, deadcode-7, deadcode-8, deadcode-9, embedding-1, embedding-2, embedding-3, embedding-4, embedding-5, embedding-6, error-handling-4, error-handling-6, error-handling-7, ext-rtmpose-1, extraction-3d-1, extraction-3d-2, extraction-3d-3, extraction-3d-4, extraction-wrappers-1, extraction-wrappers-2, extraction-wrappers-4, extraction-wrappers-5, extraction-wrappers-7, io-conv-1, io-convert-h5-2, io-convert-h5-3, io-convert-h5-5, io-convert-h5-6, io-elan-1, io-elan-10, io-elan-2, io-elan-3, io-elan-5, io-elan-6, io-safewrite-1, io-safewrite-2, io-safewrite-3, io-safewrite-4, io-safewrite-5, io-safewrite-6, io-safewrite-7, metrics-1, metrics-2, metrics-3, metrics-4, metrics-5, metrics-6, misc-core-1, misc-core-2, misc-core-3, misc-core-4, mutable-defaults-typing-1, nms-1, nms-4, nms-6, numerical-correctness-1, numerical-correctness-2, numerical-correctness-3, numerical-correctness-4, numerical-correctness-5, processing-1, processing-3, processing-4, processing-5, processing-6, resource-1, resource-2, resource-3, resource-4, resource-5, security-1, security-2, security-3, seg-layers-1, segmentation-1, segmentation-2, segmentation-3, segmentation-4, segmentation-5, segmentation-7, segmentation-9, test-quality-1, test-quality-2, test-quality-3, test-quality-4, test-quality-7, visualization-1, visualization-2, visualization-3, visualization-4, visualization-6
