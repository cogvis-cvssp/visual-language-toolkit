# VLTK Consolidated Audit Action Plan

Generated: 2026-02-06 by Principal Engineer
Sources: Frontend, Backend, Test, Design, and Architecture agent audits

---

## 1. Severity-Ranked Master Issue List

Issues are deduplicated across all five agent reports. Items marked [FIX NOW] are low-risk, high-impact and should be done this session. Items marked [DISCUSS] need architectural decisions first.

### CRITICAL (must fix, security or correctness risk)

| ID | Issue | Source | Status |
|----|-------|--------|--------|
| C1 | `torch.load(weights_only=False)` in 3 non-vendored locations (segments.py:467, segments.py:2119, segmenter.py:299) enables arbitrary code execution via pickle deserialization. The data being loaded is numpy arrays saved by the pipeline -- should use `numpy.load()` or `torch.load(..., weights_only=True)` with `torch.serialization.add_safe_globals`. | Arch | [FIX NOW] |
| C2 | `exceptions.py` shadows builtins `IOError` (line 179) and `FileNotFoundError` (line 188). Callers already import with aliases (`as VLTKFileNotFoundError`), proving the names are confusing. Rename to `VLTKIOError` and `VLTKFileNotFoundError`. | Arch | [FIX NOW] |
| C3 | `useSegmenterUnsavedChangesWarning` runs `addEventListener`/`setInterval` at module scope, outside `useEffect`. This is NOT a proper React hook. It also is exported but never called by any component. | Frontend | [FIX NOW] |
| C4 | `process.env.NODE_ENV` used in App.tsx:131 and ErrorBoundary.tsx:78 -- will always be `undefined` in Vite. Should be `import.meta.env.MODE`. | Frontend | [FIX NOW] |
| C5 | `poses.data.tolist()` in poses router can explode memory on large PoseSequence (e.g. 10K frames x 178 joints x 3 coords = 5.3M floats serialized to Python lists). | Backend | [DISCUSS] |
| C6 | Blocking synchronous I/O in async handlers (settings, datasets, segments routers). | Backend | [DISCUSS] |
| C7 | Unbounded video discovery can OOM the server (no pagination/limit). | Backend | [DISCUSS] |

### HIGH (significant quality/maintenance risk)

| ID | Issue | Source | Status |
|----|-------|--------|--------|
| H1 | 1 failing test: `TestNLFExtractor::test_load_requires_model_path` expects `ConfigurationError` but code no longer raises it. | Test | [FIX NOW] |
| H2 | `framer-motion` installed (~140KB gzipped) but zero imports in any source file. Dead dependency. | Design+Frontend | [FIX NOW] |
| H3 | Duplicate `SegmentationMetrics` types: camelCase vs snake_case field names (frontend type drift from backend). | Frontend | [FIX NOW] |
| H4 | 5 unused domain Zustand stores (useUIStore, useDataSourceStore, useExtractionStore, useViewerStore, useAnalysisStore) -- appStore.ts duplicates all their state, and 31 files import appStore directly. Domain stores are dead code. | Frontend | [FIX NOW] |
| H5 | Duplicate `useEventListener` defined in App.tsx (lines 206-224) AND hooks/useEventListener.ts. | Frontend | [FIX NOW] |
| H6 | Duplicate `ErrorBoundary`: Dashboard.tsx (lines 54-84) vs components/common/ErrorBoundary.tsx. | Frontend+Design | [FIX NOW] |
| H7 | Duplicate `ToolCard` component: Dashboard.tsx vs Tools.tsx with different implementations. | Design | [FIX NOW] |
| H8 | `/export` route missing `WithRouteErrorBoundary` wrapper. | Frontend | [FIX NOW] |
| H9 | `AnnotationBrowser` page exported from pages/index.ts but never routed -- dead code. | Frontend | [FIX NOW] |
| H10 | `conftest.py` fixtures use `np.random.randn()` without seeding -- fragile, can produce non-deterministic test failures. | Test | [FIX NOW] |
| H11 | Error messages leak internal server paths in several API endpoints. | Backend | [FIX NOW] |
| H12 | `@app.on_event("startup")` deprecated in FastAPI (main.py:180). Should use lifespan context manager. | Backend+Arch | [DISCUSS] |
| H13 | In-memory state (sessions, jobs, connections, embeddings) lost on restart. | Arch | [DISCUSS] |
| H14 | Duplicate job management systems (extraction.py vs jobs.py). | Arch | [DISCUSS] |
| H15 | No authentication on any API endpoint. | Arch | [DISCUSS] |
| H16 | `_user_dataset_cache` has no max size -- memory leak vector. | Backend | [FIX NOW] |
| H17 | `signrep_models/final_model.py:24` uses `torch.load` without `weights_only=True`. Not vendored, in our embedding module. | Arch | [FIX NOW] |

### MEDIUM (quality/consistency issues)

| ID | Issue | Source | Status |
|----|-------|--------|--------|
| M1 | 85 hardcoded gray/slate Tailwind colors bypassing design tokens. | Design | [FIX NOW] |
| M2 | ~40 `rounded-lg/md/xl` usages conflict with the 2px sharp radius theme. | Design | [FIX NOW] |
| M3 | Tooltip uses `bg-gray-900 dark:bg-gray-700` instead of popover tokens. | Design | [FIX NOW] |
| M4 | Multiple `ErrorBoundary` implementations (3 total: App.tsx, common/, Dashboard). | Frontend | covered by H6 |
| M5 | No lazy loading for pages -- all eagerly imported in App.tsx including three.js/recharts. | Frontend | [DISCUSS] |
| M6 | XML parsing without defusedxml in ELAN parsing. | Backend | [FIX NOW] |
| M7 | Fixture shadowing: `test_h5_io.py` defines its own `sample_poses` that shadows conftest's. | Test | [FIX NOW] |
| M8 | `convert_poses()` is a stub that does nothing. | Arch | [FIX NOW] |
| M9 | Frontend-backend type drift (general). | Arch | [DISCUSS] |
| M10 | Inconsistent caching strategies (TTL varies, some unbounded). | Arch+Backend | [DISCUSS] |
| M11 | Hardcoded GitHub/docs URLs pointing to placeholder repos. | Frontend | [FIX NOW] |
| M12 | Inline Toggle component inside Settings.tsx instead of shared component. | Frontend | [FIX NOW] |
| M13 | Progress bar uses `rounded-full` conflicting with sharp theme. | Design | [FIX NOW] |
| M14 | ServerConnectionGate uses `rounded-xl/rounded-2xl` (only place). | Design | [FIX NOW] |
| M15 | Notification toast uses raw color classes instead of design tokens. | Design | [FIX NOW] |
| M16 | Tool category colors hardcoded as Tailwind instead of CSS vars. | Design | [FIX NOW] |
| M17 | Settings page uses native `confirm()` instead of proper dialog. | Frontend | [DISCUSS] |
| M18 | Unused `len()` calls in features.py. | Backend | [FIX NOW] |
| M19 | No `@pytest.mark` markers for selective test runs (slow, api, integration). | Test | [FIX NOW] |

### LOW (nice to have)

| ID | Issue | Source | Status |
|----|-------|--------|--------|
| L1 | Only 9 files use `aria-*` attributes in components/. | Frontend | session 2 |
| L2 | No request ID / correlation tracking in API. | Backend | session 2 |
| L3 | Health endpoint logs on every call. | Backend | [FIX NOW] |
| L4 | No skeleton shimmer loading effect in Dashboard. | Design | session 2 |
| L5 | CommandPalette lacks open/close animation. | Design | session 2 |
| L6 | Sidebar has no mobile breakpoint / hamburger menu. | Design | session 2 |
| L7 | prefers-reduced-motion only covers segmentation tool CSS. | Design | session 2 |
| L8 | Custom Tooltip missing keyboard/focus trigger support. | Design | session 2 |
| L9 | No property-based tests (Hypothesis). | Test | session 2 |
| L10 | Missing assertion messages in many tests. | Test | session 2 |

---

## 2. Agent Assignments (This Session -- [FIX NOW] Items Only)

### BACKEND ENGINEER

Priority order -- do these sequentially:

1. **C1: Fix `torch.load(weights_only=False)` in non-vendored code**
   - `vltk/api/routers/segments.py:467` -- the data is numpy arrays, switch to `numpy.load()` or use `torch.load(..., weights_only=True)` with allowed classes
   - `vltk/api/routers/segments.py:2119` -- same fix
   - `vltk/segmentation/segmenter.py:299` -- same fix
   - `vltk/embedding/signrep_models/final_model.py:24` (H17) -- add `weights_only=True`
   - NOTE: `_signsegmentor/` is vendored, do not touch

2. **C2: Rename shadowed builtins in `vltk/exceptions.py`**
   - Rename `IOError` to `VLTKIOError` at line 179
   - Rename `FileNotFoundError` to `VLTKFileNotFoundError` at line 188
   - Update all 3 import sites (elan.py:19, segmenter.py:23, annotations.py:18) -- they already alias, so just update the import name
   - Search for any other references (raise, except, isinstance)

3. **H11: Redact internal paths from error messages**
   - Audit all HTTPException detail strings that include file paths
   - Replace with generic messages, log full paths server-side only

4. **H16: Add max size to `_user_dataset_cache`**
   - Add `max_size=50` (matching other caches) to prevent unbounded growth

5. **M6: Add defusedxml for ELAN XML parsing**
   - Replace `xml.etree.ElementTree.parse()` with `defusedxml.ElementTree.parse()` in elan.py
   - Add `defusedxml` to dependencies

6. **M8: Remove or implement `convert_poses()` stub**
   - If it is a public API stub, add `raise NotImplementedError("...")` with clear message
   - If dead code, remove it

7. **M18: Remove unused `len()` calls in features.py**

8. **L3: Suppress health endpoint logging** (add log level filter or skip logging for /health)

### FRONTEND ENGINEER

Priority order:

1. **C3: Fix or remove `useSegmenterUnsavedChangesWarning`**
   - It is never called by any component (only exported from stores/index.ts)
   - Either: (a) remove it entirely as dead code, or (b) rewrite properly with useEffect and actually use it in the Segmenter page
   - Recommendation: Remove it. The SegmenterStore already has session recovery via persistence.

2. **C4: Replace `process.env.NODE_ENV` with `import.meta.env.MODE`**
   - `frontend/src/App.tsx:131`
   - `frontend/src/components/common/ErrorBoundary.tsx:78`

3. **H3: Fix duplicate `SegmentationMetrics` type**
   - Find both definitions, determine which matches the backend, delete the other
   - Ensure all consumers use the canonical type

4. **H4: Remove 5 dead domain Zustand stores**
   - Delete: `useUIStore.ts`, `useDataSourceStore.ts`, `useExtractionStore.ts`, `useViewerStore.ts`, `useAnalysisStore.ts`
   - Remove their exports from `stores/index.ts`
   - Verify no component actually imports them (appStore owns all state)

5. **H5: Remove duplicate `useEventListener` from App.tsx**
   - Delete lines 206-224 in App.tsx
   - Import from `hooks/useEventListener.ts` instead (if needed)

6. **H6: Remove duplicate `ErrorBoundary` from Dashboard.tsx**
   - Delete lines 54-84 in Dashboard.tsx
   - Use `components/common/ErrorBoundary.tsx` instead

7. **H7: Consolidate duplicate `ToolCard`** -- pick one, delete the other, share it

8. **H8: Add `WithRouteErrorBoundary` to `/export` route**

9. **H9: Remove dead `AnnotationBrowser` page**
   - Delete `frontend/src/pages/AnnotationBrowser.tsx`
   - Remove export from `pages/index.ts`

10. **H2: Remove `framer-motion` from package.json**
    - `npm uninstall framer-motion`

11. **M11: Fix placeholder URLs** (GitHub, docs links in Settings.tsx, ServerConnectionGate.tsx)

12. **M12: Extract inline Toggle from Settings.tsx** into shared component or use Radix Switch

### DESIGN ENGINEER

Priority order:

1. **M1 + M3 + M15 + M16: Replace hardcoded colors with design tokens**
   - Priority files (most violations): GPUStatusPanel, ServerTerminal, PrerequisiteChecker, Tooltip
   - Replace `bg-gray-*`, `text-gray-*`, `border-gray-*` with token equivalents (`bg-muted`, `text-muted-foreground`, `border-border`, etc.)
   - Replace notification `text-green-500` etc. with `text-success`
   - Replace tool card hardcoded colors with CSS var equivalents

2. **M2 + M13 + M14: Fix border radius inconsistencies**
   - Replace all `rounded-lg`, `rounded-md`, `rounded-xl`, `rounded-2xl` with `rounded-sm` (2px theme)
   - Exception: `rounded-full` is OK for avatar circles and pill badges
   - Priority targets: ServerConnectionGate, LoadingState skeletons, progress bars

3. **H7 (support): Verify unified ToolCard uses design tokens after frontend consolidates it**

### TEST ENGINEER

Priority order:

1. **H1: Fix the 1 failing test**
   - `tests/test_extraction.py::TestNLFExtractor::test_load_requires_model_path`
   - Investigate what the NLF extractor actually does now when no model path is given
   - Update the test expectation to match current behavior, OR fix the extractor to raise ConfigurationError

2. **H10: Add seeds to random fixtures in conftest.py**
   - Replace `np.random.randn(...)` with `np.random.default_rng(42).standard_normal(...)`
   - All fixture functions that generate random data

3. **M7: Fix fixture shadowing**
   - Rename `test_h5_io.py::sample_poses` to `h5_sample_poses` or similar

4. **M19: Add pytest markers**
   - Register markers in `pyproject.toml`: `slow`, `api`, `integration`, `gpu`
   - Add `@pytest.mark.api` to all test files in `tests/api/`
   - Add `@pytest.mark.slow` to any test taking >5 seconds

5. **Verify all fixes from other agents**
   - Run `pytest` after each agent batch completes
   - Confirm the failing test is fixed
   - Confirm no regressions from exception renames, torch.load changes, etc.

---

## 3. Execution Order

The work should proceed in waves to minimize conflicts:

### Wave 1: Independent, zero-risk fixes (parallel)
- TEST: Fix failing test (H1), seed fixtures (H10), fix shadowing (M7)
- BACKEND: Fix torch.load (C1, H17), rename exceptions (C2)
- FRONTEND: Remove dead code (H9, H4, H2, H5 duplicate, H6 duplicate, C3)
- DESIGN: Fix border radius (M2, M13, M14)

### Wave 2: Dependent fixes (parallel, after Wave 1)
- BACKEND: Path redaction (H11), cache limits (H16), defusedxml (M6), stubs (M8), dead code (M18, L3)
- FRONTEND: Fix process.env (C4), fix SegmentationMetrics type (H3), error boundary (H8), consolidate ToolCard (H7), placeholders (M11), Toggle (M12)
- DESIGN: Replace hardcoded colors (M1, M3, M15, M16)
- TEST: Add markers (M19), then run full suite to verify all changes

### Wave 3: Verification
- TEST: Full `pytest` run, confirm 0 failures
- ALL: `black vltk tests && ruff check vltk tests && mypy vltk` -- clean

---

## 4. Items Explicitly Deferred ([DISCUSS])

These require architectural decisions and should NOT be done this session:

| ID | Issue | Why deferred |
|----|-------|-------------|
| C5 | poses.data.tolist() memory bomb | Needs API design decision: pagination? streaming? chunked response? |
| C6 | Blocking sync I/O in async handlers | Pervasive pattern, needs systematic run_in_executor wrapping |
| C7 | Unbounded video discovery | Needs pagination design across discovery + API |
| H12 | Deprecated on_event("startup") | Low risk, FastAPI still supports it, but migration to lifespan needs testing |
| H13 | In-memory state loss on restart | Needs persistence strategy decision (SQLite? Redis? filesystem?) |
| H14 | Duplicate job management | Needs consolidation design |
| H15 | No API authentication | Needs auth strategy (JWT? API keys? session-based?) |
| M5 | No page lazy loading | Needs React.lazy + Suspense wrapping, bundle analysis first |
| M9 | Frontend-backend type drift | Needs code generation strategy (OpenAPI -> TypeScript types) |
| M10 | Inconsistent caching | Needs unified cache policy document |
| M17 | Native confirm() dialog | Minor UX issue, can be done anytime |

---

## 5. Success Criteria

After this session, the codebase should have:
- 0 failing tests (currently 1)
- 0 `torch.load(weights_only=False)` in non-vendored code
- 0 builtin-shadowing exception names
- 0 dead frontend dependencies (framer-motion removed)
- 0 dead frontend components (AnnotationBrowser, unused stores removed)
- 0 duplicate component implementations
- All `process.env.NODE_ENV` replaced with `import.meta.env.MODE`
- Consistent border radius across all components
- Deterministic test fixtures (seeded RNG)
- All linting passes: black, ruff, mypy
