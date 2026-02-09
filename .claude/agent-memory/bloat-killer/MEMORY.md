# Bloat Killer Memory

## Project Overview
- VLTK: Sign language research toolkit
- Python backend (~44K lines), React frontend (~46K lines), Tests (~18K lines)
- Vendored code: wilor_deps, nlf_deps, _signsegmentor, signrep_models (EXCLUDE from lint)

## Key Findings (2026-02-06 Audit)

### Critical Bloat (unfixed)
- segmenter.py:41-194 -- RestrictedUnpickler defined 2x in same file (identical ALLOWED_MODULES + find_class)
- Feature-loading code (angle concat + hamer load) copy-pasted 3x: segmenter.py:389-408, segments.py:465-485, segments.py:2109-2136
- Magic numbers 22, 41, 41 for angle dims in all 3 copies
- 706MB .git dir: weights tracked in history (nlf 471MB, signrep 213MB)

### Style Violations (unfixed)
- numpy at module level in 3 API routers: analysis.py:18, poses.py:12, embeddings.py:22
- analysis.py:1281 inline _vocab_comparison_cache (unbounded) when cache.py LRUCache exists
- Switch.tsx:38-69 className blocks duplicated between labeled/unlabeled variants
- ToolCard.tsx:154 redundant `export default` (named export on line 35 + barrel file)
- Settings.tsx:40-41 placeholder URLs GITHUB_URL='#' DOCS_URL='#'

### Architecture Debt
- api/models.py: 1657 lines, ~80 Pydantic models in one file - needs split
- api/routers/segments.py: 2325 lines - sessions, CRUD, ELAN, GPU, metrics, WS all mixed
- api/routers/analysis.py: 2034 lines
- Frontend api/index.ts: 1578 lines, 129 exports - needs domain split
- Frontend Datasets.tsx: 2459 lines - needs component extraction

### Duplication
- Dataset lists hardcoded in frontend (Datasets, Analysis) -- DataSourceSelector removed
- Types duplicated between api/index.ts and types/index.ts
- DatasetDisplayInfo vs DatasetDisplay in 2 components

### Cleanup Completed (2026-02-06)
- Deleted: DatasetConnectionWizard.tsx, DatasetConnectionStatus.tsx, DataSourceSelector.tsx, useDatasetConnection.ts
- Removed from api/index.ts: connectDataset, listDatasetConnections, deleteDatasetConnection, clearAllConnections, getConnectedDatasetVideos + associated types (DatasetConnection, ConnectDatasetRequest, ConnectDatasetResponse)
- Kept: validateDatasetConnections + DatasetValidationStatus + DatasetValidationResponse (still used by WorkspaceVideoSelector, analysis/index, WorkspaceDatasetSelector)
- Removed connections section from queryKeys.ts
- Removed datasets section from Settings.tsx (was showing old connection management UI)
- Removed barrel exports from components/index.ts and hooks/index.ts
- Removed DataSourceSelector from Data.tsx
- api/index.ts went from ~1708 lines to ~1632 lines (~76 lines removed)

### Config Issues
- pyproject.toml ruff exclude only has wilor_deps (need nlf_deps, _signsegmentor, signrep_models)
- Same dirs need mypy exclude and coverage omit

### Good Patterns to Preserve
- safe_error_detail() in dependencies.py -- clean, appropriate abstraction
- BaseDataset ABC with _load_index/_load_sample (11 loaders)
- Config dataclass + extract_*() per extractor
- VLTKError exception hierarchy (no longer shadows builtins)
- Lazy imports in core __init__.py
- defusedxml with stdlib fallback in elan.py
- Seeded RNG fixtures via np.random.default_rng(42) in conftest.py
- Format family mapping in formats.py convert_poses()
- Frontend UI components (CVA + Radix)
- Pydantic validators on SegmentData

### Frontend Redesign Review (2026-02-07)
**Fixed:**
1. PlaybackControlsBar.tsx: duplicate `cn`/`formatTime` imports merged
2. ViewModeContent.tsx: duplicate `handleTimeUpdate`/`handleSeek` consolidated
3. SegmentModeContent.tsx: 5 useCallbacks with stale `[]` deps fixed
4. pages/index.ts: dead `Data`, `Jobs`, `Tools`, `Dashboard` barrel exports removed
5. useStudioMode.ts: unused `modeParam`/`setSearchParams` removed from return
6. hooks/index.ts: dead `usePictureInPicture` export removed
7. studio/index.ts: dead `ResizableStudioLayout`/`LayoutToggle`/`useLayoutDirection` exports removed

**Dead files (barrel-removed, not deleted):** PiPPlaceholder.tsx, ResizableStudioLayout.tsx, LayoutToggle.tsx, usePictureInPicture.ts

**Good patterns:** Clean 1612->114 line decomposition, `ReturnType<typeof hook>` for prop types, lazy PoseViewer3D, consistent naming

### Vendored Code Notes (do not lint/fix)
- signrep_models/final_model.py: print() lines 25,48; bare except line 46
- _signsegmentor/helpers.py: its own RestrictedUnpickler (3rd copy)
- wilor_deps: another RestrictedUnpickler (4th copy)
