# VLTK Codebase Bloat Audit Report

Date: 2026-02-06
Auditor: Bloat Killer
Scope: Full codebase

## Executive Summary

The VLTK codebase is approximately 44K lines Python, 46K lines TypeScript, 18K lines tests. Core architecture is sound with good base classes for datasets, config dataclasses for extractors, and proper separation of concerns. Rapid development has left significant technical debt in the API layer, frontend pages, and vendored code.

Critical: 4, Major: 14, Minor: 12, Positive: 6

---

## CRITICAL

### C1. Binary Model Weights in Git History (706MB .git directory)

Files: vltk/weights/nlf/nlf_l_multi_0.3.2.torchscript (471MB), vltk/weights/signrep/ckpt.pt (213MB)

Two large model weight files are tracked in git history despite .gitignore rules. The .git directory is 706MB. Every clone downloads 700MB+ of binary data.

Fix: Remove from git history using git filter-repo or BFG Repo Cleaner. Use Git LFS or runtime download instead.

### C2. FileExistsError Shadows Python Built-in

File: vltk/io/safe_write.py:37

Custom FileExistsError class shadows builtins.FileExistsError. Any code importing from this module that also catches the built-in will get unexpected behavior.

Fix: Rename to SafeFileExistsError or FileAlreadyExistsError.

### C3. Feature Extraction Endpoint is a Stub

File: vltk/api/routers/features.py:538

The start_feature_extraction endpoint has a TODO comment (Actually run extraction in background). It creates a job record but never runs extraction. Users trigger jobs that silently do nothing.

### C4. Bare except: in Vendored Segmentor Code

Files: _signsegmentor/models.py:137, helpers.py:294, pose_normalizations.py:55

Bare except: swallows KeyboardInterrupt and SystemExit, making the application unkillable during segmentation failures. Since this runs in background jobs, stuck jobs cannot be cancelled.

---

## MAJOR

### M1. 10 Unused Imports in analysis.py Router

File: vltk/api/routers/analysis.py:22-58

Ruff reports 10 unused imports: BatchSearchResponse, BatchSearchResultItem, ContextPattern, ContextPatternsResponse, CrossDatasetInfo, CrossDatasetSearchResponse, DurationComparisonResponse, ParallelExamplesResponse, VocabularyComparisonResponse. Plus F811 redefinitions at lines 1344/1424.

### M2. numpy at Module Level in API Routers

Files: analysis.py:18, embeddings.py:22, poses.py:12

The segments.py router already lazy-imports numpy inside functions. The other routers should follow the same pattern for consistency.

### M3. api/models.py is a 1657-Line Monolith

File: vltk/api/models.py (1657 lines, ~80+ Pydantic models)

Every model for all 13 API routers in one file. Should be split by domain into models/video.py, models/extraction.py, models/segments.py, models/analysis.py, models/features.py, models/sessions.py with models/__init__.py for re-exports.

### M4. Frontend Dataset Lists Duplicated in 3 Places

- frontend/src/pages/Datasets.tsx:56-167 FALLBACK_DATASETS (11 datasets with full metadata)
- frontend/src/pages/Analysis.tsx:41-45 AVAILABLE_DATASETS (3 datasets)
- frontend/src/components/DataSourceSelector.tsx:26 AVAILABLE_DATASETS

Fix: Create a single constants/datasets.ts with the canonical registry.

### M5. api/index.ts is 1578 Lines with 129 Exports

File: frontend/src/api/index.ts

Contains every API function, inline interface definitions (GPUInfo, JobInfo, SystemStatusResponse, GlossSearchResult, DatasetConnection, etc.), timeout/retry config, and fetchAPI base function. Many interfaces duplicate types from types/index.ts.

Fix: Split by domain into api/client.ts, api/videos.ts, api/extraction.ts, api/segments.ts, api/datasets.ts, api/analysis.ts, api/embeddings.ts, api/jobs.ts, api/search.ts, api/settings.ts.

### M6. segments.py Router is 2325 Lines

File: vltk/api/routers/segments.py (2325 lines)

Handles session storage, CRUD, ELAN operations, GPU inference jobs, metric evaluation, WebSocket connections, and caching. Should be split into session management, ELAN operations, and segmentation inference modules.

### M7. Datasets.tsx is 2459 Lines

File: frontend/src/pages/Datasets.tsx (2459 lines)

Contains 167 lines of hardcoded metadata, DatasetGridView, DatasetDetailPanel, FeaturesTabContent, two skeleton components, multiple useQuery hooks, and complex filtering/sorting. Should be split into DatasetGrid.tsx, DatasetDetail.tsx, FeaturesPanel.tsx, SampleBrowser.tsx.

### M8. Types Duplicated Between api/index.ts and types/index.ts

api/index.ts defines GPUInfo, JobInfo, SystemStatusResponse, GlossSearchResult, DatasetConnection, UserSettings inline when types/index.ts exists for shared types. Also DatasetDisplayInfo defined independently in DatasetComparison.tsx:42 and Datasets.tsx:169.

### M9. get_remote_address Imported But Unused

File: vltk/api/dependencies.py:22 - slowapi.util.get_remote_address imported but never used.

### M10. 80 Ruff Violations Across Codebase

63 auto-fixable (unused imports, import sorting). Remainder in vendored code or test files. Non-vendored: test import sorting, line length, unused variables.

### M11. Vendored Code Not Excluded from Lint Tools

File: pyproject.toml:110

Only wilor_deps excluded from ruff. Need to also exclude nlf_deps, _signsegmentor, signrep_models from ruff, mypy, and coverage. This generates 60+ false positive warnings.

### M12. Stale Files at Project Root

- segmenter_feat.md (13.6KB planning doc)
- testing/poses/ (manual test data, should be in tests/fixtures/)
- Deleted but previously tracked: CODEBASE_ISSUES.md, CODEBASE_REVIEW_REPORT.md, CRITIC_REPORT.md, IMPROVEMENTS.md, INTEGRATION_VERIFICATION.md

### M13. In-Memory Session Storage with No Persistence

File: vltk/api/routers/segments.py:82-88

Sessions lost on restart, no cleanup task visible, memory grows unbounded. Data loss risk for users.

### M14. Inline Cache Duplicates cache.py LRUCache

analysis.py router implements manual TTL cache (dict + threading.Lock + time check) when vltk/api/cache.py (833 lines) provides LRUCache with TTL, thread safety, and statistics.

---

## MINOR

- m1. DatasetDisplayInfo vs DatasetDisplay naming inconsistency (DatasetComparison.tsx:42 vs Datasets.tsx:169)
- m2. ComingSoon.tsx component possibly unused placeholder
- m3. testing/ directory at root should be in tests/fixtures/
- m4. Hardcoded API timeout constants should be configurable per-environment
- m5. Skeleton loading components inconsistently placed (inline vs separate files)
- m6. vltk/glossing/ module not documented in CLAUDE.md Module Structure table
- m7. Domain components at components/ root level should be in subdirectories (GlossSearch, DatasetComparison, FeatureAvailabilityMatrix, GPUStatusPanel)
- m8. PoseViewer3D.tsx name collision (wrapper at components/ and actual viewer at components/viewer/)
- m9. Deprecated segmentor_path field in api/models.py:81 needs removal timeline
- m10. pyproject.toml coverage omit missing vendored code directories
- m11. Analysis router reinvents cache that already exists in cache.py
- m12. vltk-api script entry point may fail (points to ASGI app object instead of callable function)

---

## POSITIVE

- P1. Dataset Loader Base Class: Clean ABC with _load_index() and _load_sample(), consistently used across all 11 loaders
- P2. Extraction Config Pattern: Consistent Config dataclass + extract_*() functions per extractor
- P3. Exception Hierarchy: VLTKError base with domain-specific subclasses (DatasetError, ExtractionError, etc.)
- P4. Lazy Import Pattern: Core __init__.py and extraction modules properly lazy-import heavy deps
- P5. Frontend UI Components: Clean CVA + Radix UI primitives in components/ui/
- P6. Pydantic Validation: Comprehensive field validators, model validators, descriptive error messages in SegmentData and related models

---

## Configuration Issues

- CI1. ruff exclude: Add nlf_deps, _signsegmentor, signrep_models
- CI2. mypy exclude: Same directories need exclusion
- CI3. coverage omit: Same directories need exclusion
- CI4. vltk-api entry point: Points to ASGI app object, not a callable function

---

## File Size Analysis

Python Backend (Top 5 Non-Vendored):
- api/routers/segments.py: 2325 lines (too large, split)
- api/routers/analysis.py: 2034 lines (too large, split)
- io/converters.py: 1745 lines (acceptable)
- api/models.py: 1657 lines (too large, split)
- linguistics/phonology.py: 1391 lines (acceptable, domain complexity)

Frontend (Top 5):
- pages/Datasets.tsx: 2459 lines (too large, split)
- api/index.ts: 1578 lines (too large, split)
- segmenter/DualTimeline.tsx: 1419 lines (borderline)
- stores/useSegmenterStore.ts: 1272 lines (acceptable)
- analysis/CrossDataset.tsx: 1118 lines (borderline)

---

## Priority Actions

Immediate (before next feature):
1. Fix ruff/mypy/coverage excludes for vendored code
2. Run ruff check --fix (63 auto-fixes)
3. Rename FileExistsError to SafeFileExistsError
4. Remove weight files from git history

Short Term (within sprint):
5. Split api/models.py by domain
6. Split frontend api/index.ts by domain
7. Create shared dataset constants (constants/datasets.ts)
8. Fix extraction stub endpoint or remove it
9. Use LRUCache from cache.py instead of inline caches

Medium Term (next sprint):
10. Split segments.py router (sessions, ELAN, inference)
11. Split Datasets.tsx into sub-components
12. Consolidate frontend types into types/ directory
13. Clean up orphaned files at project root
14. Add session persistence or background cleanup
