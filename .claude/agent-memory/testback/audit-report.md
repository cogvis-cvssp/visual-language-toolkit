# VLTK Comprehensive Test Audit Report

Generated: 2026-02-06

---

## 1. Executive Summary

| Metric | Value |
|--------|-------|
| Total tests | 1106 |
| Passing | 1105 |
| Failing | 1 |
| Warnings | 17 |
| Overall coverage | 51% |
| Test files | 36 |
| Test classes | ~120 |
| Runtime | ~3.5 minutes |

**Verdict**: The test suite is substantial and well-structured for a research toolkit. The 1106 tests demonstrate serious commitment to quality. However, API router coverage is critically low (9-30% for most routers), and there are no integration tests for the full pipeline. The single failing test indicates a code/test mismatch that needs resolution.

---

## 2. Test Inventory

### 2.1 Test Files by Category

**Core Data Model** (well tested):
- `test_core.py` - PoseSequence, Segment, SegmentList, Sample (191 lines)

**I/O Layer** (well tested):
- `test_elan.py` - ELAN read/write roundtrip, tier management, add_tier (588 lines)
- `test_h5_io.py` - H5 save/load/metadata (172 lines)
- `test_annotation_io.py` - Unified annotation format (469 lines)
- `test_formats.py` - Generic format loading/saving, WiLoR H5 (194 lines)
- `test_converters.py` - 10+ annotation format converters (563 lines)
- `test_safe_write.py` - Atomic writes, versioning, backups, locks (518 lines)

**Processing** (well tested):
- `test_normalization.py` - Shoulder centering, scaling, velocity/acceleration (154 lines)
- `test_feature_processing.py` - Angle/HaMeR features, numerical edge cases (555 lines)
- `test_rotations.py` - Rotation matrix conversions

**Metrics** (thoroughly tested):
- `test_metrics.py` - Segmentation metrics, boundary F1, IoU, confusion matrix (723 lines)

**Segmentation** (well tested):
- `test_segmentation.py` - Postprocessing, SignSegmenter, confidence, multi-threshold (712 lines)

**API** (partially tested):
- `test_api.py` - Health, discovery, extraction, poses, segments, datasets, features (404 lines)
- `test_api_security.py` - Path safety, sanitization, validation (286 lines)
- `test_validators.py` - Segment/merge/split/export validation (545 lines)
- `tests/api/test_segments.py` - Segment API endpoints, sessions, jobs
- `test_embeddings_api.py` - SignRep, embedding cache, reduction, clustering
- `test_jobs_api.py` - Job lifecycle, GPU monitoring, cancellation
- `test_cache.py` - LRU cache implementation

**Analysis** (well tested):
- `test_analysis.py` - Lexical stats, dataset comparison, POS, vocabulary growth (234 lines)
- `test_cross_dataset.py` - Cross-dataset gloss comparison
- `test_linguistic_analysis.py` - Concordance, n-grams, co-occurrence

**Linguistics** (well tested):
- `test_phonology.py` - Phonological forms, distance, minimal pairs
- `test_nonmanual.py` - Non-manual signal analysis
- `test_reliability.py` - Inter-rater reliability (Cohen's kappa, Fleiss, Krippendorff)

**Datasets** (partially tested):
- `test_datasets.py` - Mock tests for WLASL, Phoenix, YTSL, YT-ASL + real data if available (554 lines)

**Other**:
- `test_extraction.py` - Extractor configs, initialization, lazy imports (338 lines)
- `test_glossing.py` - Vocabulary class, gloss utilities (223 lines)
- `test_similarity.py` - Cosine similarity, embedding store
- `test_feature_discovery.py` - Feature file discovery
- `test_feature_manager.py` - Feature connection management
- `test_research_utils.py` - Dataset stats, vocabulary mapping
- `test_visualisation.py` - Skeleton connections, color schemes
- `test_cli_integration.py` - All CLI commands (803 lines)

### 2.2 Shared Test Infrastructure

**conftest.py** provides 17 fixtures:
- `sample_poses`, `sample_poses_large`, `sample_poses_with_nan`, `sample_poses_with_zeros`
- `sample_segments`, `sample_segments_multi_tier`
- `temp_h5_file`, `temp_elan_file`, `temp_json_segments`
- `temp_predictions_file`, `temp_references_file`
- `sample_body_poses`, `sample_hand_poses`, `sample_mano_params`
- `sample_unified_annotation`, `temp_unified_annotation_file`
- `temp_wlasl_json`, `temp_how2sign_csv`, `temp_vtt_file`
- `sample_pose_sequence`, `sample_sample`

---

## 3. Coverage Analysis

### 3.1 Coverage by Module Group

| Module Group | Avg Coverage | Assessment |
|-------------|-------------|------------|
| `vltk/api/models.py` | 99% | Excellent |
| `vltk/glossing/` | 96% | Excellent |
| `vltk/analysis/` | 75% avg | Good |
| `vltk/io/` | 73% avg | Good |
| `vltk/linguistics/` | Covered | Good |
| `vltk/metrics/` | Covered | Good |
| `vltk/data/core.py` | 76% | Good |
| `vltk/processing/` | 68% avg | Adequate |
| `vltk/cli/` | 64% | Adequate |
| `vltk/data/formats.py` | 60% | Adequate |
| `vltk/api/routers/` | 35% avg | Poor |
| `vltk/extraction/` | 38% avg | Poor |
| `vltk/data/datasets/` | 48% avg | Poor |
| `vltk/embedding/` | 41% avg | Poor |
| `vltk/config.py` | 50% | Adequate |

### 3.2 Critical Coverage Gaps

**API Routers** - The 13 API routers average 35% coverage. Most endpoint logic is untested:
- `extraction.py` (9%) - No tests for starting extraction, progress tracking, result retrieval
- `analysis.py` (12%) - No tests for statistics endpoints, comparison, clustering
- `datasets.py` (20%) - No tests for dataset browsing, sample loading
- `search.py` (20%) - No tests for search functionality
- `poses.py` (27%) - Only tests for missing file errors
- `videos.py` (30%) - Only tests for invalid path and empty dir

**Extraction** - Config/init tested but actual extraction logic is untested (requires GPU/models):
- `wilor.py` (31%), `mediapipe.py` (45%), `nlf.py` (42%), `uplift.py` (25%)

**Dataset Loaders** - Loaders that need mock data:
- `asl_citizen.py` (22%), `csl_daily.py` (22%), `how2sign.py` (24%)
- `base.py` (44%) - The base class contract is undertested

---

## 4. Quality Assessment

### 4.1 Strengths

1. **Excellent AAA structure**: Every test follows Arrange-Act-Assert clearly
2. **Descriptive naming**: Test methods like `test_boundary_f1_partial_match`, `test_export_video_path_traversal_blocked`
3. **Edge case awareness**: NaN, Inf, empty inputs, unicode, very large/small values, zero-duration segments
4. **Security testing**: Comprehensive path traversal, null byte injection, credential redaction tests
5. **Roundtrip testing**: ELAN, H5, annotation JSON all have write->read roundtrip tests
6. **Thread safety tests**: `test_safe_write.py` has concurrent lock tests
7. **Metric precision**: IoU calculations verified to exact expected values with epsilon
8. **Mock-based dataset tests**: WLASL, Phoenix, YTSL, YT-ASL all have mock data tests

### 4.2 Issues Found

1. **Failing test**: `TestNLFExtractor::test_load_requires_model_path` expects `ConfigurationError` but the NLF extractor code apparently changed to handle the missing path differently. This is a code/test contract violation.

2. **Random seeds missing**: `conftest.py` uses `np.random.randn()` without seeding:
   ```python
   # BAD: Non-deterministic
   return np.random.randn(100, 21, 3).astype(np.float32)
   # BETTER:
   rng = np.random.default_rng(42)
   return rng.standard_normal((100, 21, 3)).astype(np.float32)
   ```

3. **Fixture shadowing**: `test_h5_io.py` defines its own `sample_poses` fixture that shadows the conftest one (different return type: PoseSequence vs ndarray).

4. **File cleanup inconsistency**: Some tests use `tmp_path` (pytest built-in), others use `tempfile.NamedTemporaryFile(delete=False)` with manual cleanup. The latter is error-prone if tests crash before cleanup.

5. **Missing assertion messages**: Many assertions lack context messages, making failures harder to debug:
   ```python
   # Current
   assert result.status_code == 200
   # Better
   assert result.status_code == 200, f"Expected 200, got {result.status_code}: {result.text}"
   ```

6. **Soft assertions in dataset tests**: `assert response.status_code in [403, 404]` -- tests that accept multiple status codes don't catch regressions when the wrong one is returned.

7. **No test markers**: No `@pytest.mark.slow`, `@pytest.mark.integration`, or `@pytest.mark.api` markers for selective test runs.

---

## 5. Missing Test Categories

### 5.1 No Integration Tests
There are zero end-to-end pipeline tests. Missing:
- Extract poses -> normalize -> compute features -> segment -> export to ELAN
- Load dataset -> compute statistics -> compare across datasets
- Upload video -> extract -> view in API

### 5.2 No Property-Based Tests
No Hypothesis tests. Good candidates:
- `Segment` invariants (end >= start, duration >= 0)
- `SegmentList` operations (filter preserves invariants)
- Rotation matrix conversions (roundtrip identity)
- Feature computation (output shape always matches expected)

### 5.3 No Async Tests
FastAPI is async-capable but all tests use synchronous TestClient. Missing:
- Concurrent API request handling
- Background job execution
- WebSocket endpoints (if any)

### 5.4 No Performance Tests
No benchmarks for:
- H5 load/save with large files
- Feature computation on long sequences
- API response times under load

---

## 6. Recommendations (Prioritized)

### P0 - Fix Immediately
1. **Fix the failing test** (`test_load_requires_model_path`) - either update the test expectation or fix the NLF extractor to raise `ConfigurationError`
2. **Add seeds to random fixtures** in conftest.py for determinism

### P1 - High Priority (Security & API)
3. **Add API router tests** for the 6 routers below 30% coverage:
   - `extraction.py` - Test job creation, status, cancellation, result retrieval
   - `analysis.py` - Test statistics, comparison, clustering endpoints
   - `datasets.py` - Test dataset listing, browsing, sample loading
   - `search.py` - Test search queries, filtering, pagination
   - `poses.py` - Test pose loading, slicing, metadata endpoints
   - `videos.py` - Test video discovery with actual files, filtering
4. **Add mock dataset tests** for `asl_citizen`, `csl_daily`, `how2sign` (follow WLASL mock pattern)
5. **Test `base.py` dataset contract** - `filter_by_split()`, `filter_by_gloss()`, `get_statistics()`, `__len__`, `__getitem__`

### P2 - Medium Priority (Robustness)
6. **Add test markers** - `@pytest.mark.slow`, `@pytest.mark.api`, `@pytest.mark.integration`
7. **Add integration tests** for at least one pipeline: load -> process -> export
8. **Resolve fixture shadowing** - rename `test_h5_io.py::sample_poses` or use conftest version
9. **Exclude `_signsegmentor/`** from coverage report (vendored code)
10. **Test `dependencies.py`** path resolution and allowed roots logic
11. **Test `config.py`** settings loading and environment variable handling

### P3 - Nice to Have
12. **Add property-based tests** for core data model invariants
13. **Add assertion messages** to all critical assertions
14. **Standardize temp file cleanup** - use `tmp_path` everywhere
15. **Add performance regression tests** for H5 I/O and feature computation
16. **Test error recovery paths** in extraction (partial failures, interrupted jobs)

---

## 7. Estimated Effort

| Priority | Items | Est. Tests | Est. Hours |
|----------|-------|-----------|------------|
| P0 | 2 | 2-5 | 1 |
| P1 | 5 | 100-150 | 16-24 |
| P2 | 6 | 50-80 | 8-12 |
| P3 | 5 | 30-50 | 6-10 |
| **Total** | **18** | **180-285** | **31-47** |
