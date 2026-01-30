# Codebase Review Issues

This document summarizes issues found during automated codebase review.

**Last Updated:** 2026-01-28

## Critical Issues (Must Fix)

### 1. ~~Security: Path Traversal Vulnerability~~ [FIXED]
**File:** `vltk/api/main.py`

~~The `validate_path()` function has logic errors~~
- **FIXED:** Path validation now properly checks for traversal attacks before and after resolution
- **FIXED:** All feature connection endpoints now use `validate_path()`

### 2. ~~Missing hdbscan Import~~ [FIXED]
**File:** `vltk/analysis/clustering.py`

~~`hdbscan` is imported inside `fit()` but not in `predict()`~~
- **FIXED:** hdbscan is now imported inside the `predict()` method when needed

### 3. ~~HDF5 Compression Bug~~ [FIXED]
**File:** `vltk/io/h5.py`

~~When `hdf5plugin.LZ4()` returns an object, using `**compression` will fail~~
- **FIXED:** Compression handling refactored with proper dict creation and error handling

## High Priority Issues

### ~~Hardcoded Paths~~ [FIXED]
- **FIXED:** All hardcoded paths now use environment variables with sensible fallbacks
- Uses `vltk.config` module for `get_nlf_root()`, `get_ik_solver_root()`, `get_signrep_root()`

### ~~Division by Zero Risks~~ [FIXED]
- **FIXED:** `vltk/analysis/linguistic.py` - `pmi()` now validates `total_tokens > 0`
- **FIXED:** `vltk/api/main.py` - FPS checks for `fps > 0` before division

### ~~Potential Runtime Errors~~ [MOSTLY FIXED]
- **FIXED:** `vltk/extraction/uplift.py` - Skeleton parents array now has correct 33 elements
- **FIXED:** `vltk/extraction/wilor_deps/wilor/models/wilor.py` - `pred_cam_t` now added to output dict

## Medium Priority Issues

### Unused Imports (Dead Code)
| File | Unused Imports |
|------|----------------|
| `vltk/api/main.py` | `asyncio`, `UploadFile`, `File`, `StreamingResponse` |
| `vltk/extraction/mediapipe.py` | `List` |
| `vltk/extraction/wilor.py` | `List` |
| `vltk/extraction/nlf.py` | `field`, `List` |
| `vltk/extraction/uplift.py` | `field`, `Tuple` |
| `vltk/analysis/datasets.py` | `SegmentList` |
| `vltk/glossing/vocabulary.py` | `Set`, `Any` |
| `vltk/data/datasets/wlasl.py` | `re` |
| `vltk/data/datasets/asldict.py` | `PoseSequence` |
| `vltk/data/datasets/bobsl.py` | `PoseSequence` |
| `vltk/utils/research.py` | `defaultdict` |

### O(n) Lookup Inefficiency
**File:** `vltk/data/datasets/base.py:115-119`

`get_by_id` checks if `sample_id` is in `self._index` but `_index` is a `List`, not a `Set`. This is O(n) when it should be O(1).

Similar issues in:
- `vltk/data/datasets/wlasl.py:184-191`
- `vltk/data/datasets/how2sign.py:186-191`
- `vltk/data/datasets/phoenix.py:167-172`

### O(n^2) Performance
**File:** `vltk/analysis/datasets.py:294-309`

`vocabulary_growth` re-iterates through all samples from the beginning at each window checkpoint.

### Silent Exception Handling
Multiple files catch exceptions silently without logging:
- `vltk/extraction/wilor.py:186`
- `vltk/extraction/nlf.py:184`
- `vltk/data/datasets/bslcp.py:180-182,256-263`
- `vltk/data/datasets/bobsl.py:379-390`
- `vltk/api/main.py:313-314` and 10+ other locations
- `vltk/utils/research.py:107,227,293,345`

### Code Duplication
Video finding logic is nearly identical in:
- `vltk/data/datasets/asldict.py`
- `vltk/data/datasets/wlasl.py`
- `vltk/data/datasets/csl_daily.py`
- `vltk/data/datasets/how2sign.py`
- `vltk/data/datasets/phoenix.py`
- `vltk/data/datasets/asl_citizen.py`
- `vltk/data/datasets/ytsl.py`

Should be refactored into a base class utility method.

## Low Priority Issues

### Type Annotation Inconsistencies
- Mixed `dict`/`Dict` syntax across files
- Missing type annotations on various function parameters
- `vltk/io/h5.py:119-123` uses lowercase `tuple` (Python 3.9+) inconsistently
- **FIXED:** `vltk/data/feature_discovery.py` - `detect_naming_pattern` return type corrected

### Documentation Issues
- `vltk/__init__.py:7-13` - Docstring shows imports that aren't actually re-exported
- `vltk/data/formats.py:92-107` - `convert_poses()` docstring contradicts implementation
- `vltk/processing/features.py:203-211` - Math error (says 15*3=41, actually 45)
- Inconsistent citation formats across dataset files

### Naming Inconsistencies
- `signer_id` vs `signer` vs `speaker` vs `participant_id` across datasets
- `read_elan` vs `read_eaf` function naming
- `context_words` vs `context_window` parameter naming

### `load_poses` Parameter Not Implemented
Most datasets accept `load_poses` parameter but always return `poses=None`:
- wlasl.py, csl_daily.py, how2sign.py, phoenix.py, asl_citizen.py, ytsl.py, bobsl.py, asldict.py

Only `bslcp.py` actually implements `_load_poses()`.

## Summary Statistics

| Category | Original | Fixed | Remaining |
|----------|----------|-------|-----------|
| Critical/Security | 3 | 3 | 0 |
| Hardcoded Paths | 8+ | 8+ | 0 |
| Division by Zero Risks | 2 | 2 | 0 |
| Runtime Error Risks | 3 | 3 | 0 |
| Unused Imports | 15+ | 0 | 15+ |
| Performance Issues | 4 | 0 | 4 |
| Silent Exceptions | 20+ | 0 | 20+ |
| Code Duplication | 3 | 0 | 3 |
| Type Issues | 10+ | 1 | 9+ |
| Documentation Issues | 5+ | 0 | 5+ |

## Recent Fixes (2026-01-28)

1. **Feature Connection System** - Added complete feature connection system:
   - `vltk/data/feature_manager.py` - Core feature management
   - `vltk/data/feature_discovery.py` - Feature file discovery with fuzzy matching
   - API endpoints for connecting, scanning, and extracting features
   - Frontend components for feature management UI

2. **API Response Models** - Added proper Pydantic response models:
   - `FeatureScanJobModel`
   - `FeatureAvailabilityResponseModel`
   - `FeatureExtractionResponseModel`

3. **API Tests** - Added 17 new tests for feature connection endpoints

4. **Security** - Added `validate_path()` to `connect_features` endpoint

5. **Bug Fix** - Fixed `pred_cam_t` not being added to output dict in WiLoR model

## Recommended Fix Order (Remaining)

1. **Performance** - Add dictionary lookup for sample IDs
2. **Dead code** - Remove unused imports
3. **Error handling** - Add logging for silent exceptions
4. **Code duplication** - Refactor video finding logic into base class
5. **Documentation** - Fix docstring inconsistencies
