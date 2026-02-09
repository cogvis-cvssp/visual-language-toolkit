# Principal Engineer Memory - VLTK Project

## Audit Consolidation (2026-02-06)
- Consolidated findings from 5 agent audits into action plan
- Full action plan at: `.claude/agent-memory/principal-engineer/audit-action-plan.md`
- 50 unique issues identified, 33 marked [FIX NOW], 11 deferred for discussion
- 4 CRITICAL, 17 HIGH, 19 MEDIUM, 10 LOW

## Key Architectural Findings
- `torch.load(weights_only=False)` in 3 non-vendored files (security risk)
- `exceptions.py` shadows builtins IOError and FileNotFoundError
- 5 dead Zustand stores (appStore duplicates all state)
- framer-motion installed but zero usage (dead dependency)
- No API authentication on any endpoint (deferred -- needs design)
- In-memory state lost on restart (deferred -- needs persistence strategy)

## Codebase Conventions Confirmed
- Lazy imports for heavy deps (torch, mediapipe, sklearn)
- TYPE_CHECKING guards for optional deps
- Config dataclass + extract_*() per extractor
- Dataset loaders inherit base.py
- `_signsegmentor/` and `wilor_deps/` are vendored -- do not lint/modify
- Design tokens: HSL CSS vars, 2px border radius, Inter/JetBrains Mono fonts
- Frontend: appStore.ts is the actual state store (domain stores are dead)

## Workspace Migration Status (2026-02-06)
- Full audit report: `.claude/agent-memory/principal-engineer/workspace-audit-report.md`
- Backend workspace API (scan/match/status) is complete and tested
- Frontend workspace store + setup component exists
- BUT: entire analysis subsystem still routes through `/datasets/{name}/...` endpoints
- 36 findings: 3 CRITICAL, 33 HIGH, 5 MEDIUM
- Key blocker: WorkspaceDatasetSelector still calls listDatasets/validateDatasetConnections
- All analysis hooks (useLinguistic.ts, useQuality.ts) pass dataset name to old endpoints
- Hardcoded datasets: Analysis.tsx lines 41-45, FeatureConnectionWizard.tsx line 243
- Migration order: backend endpoints -> api/index.ts -> queryKeys -> appStore -> hooks -> components -> pages
- Design decisions needed: CrossDataset page, DatasetComparison, backend endpoint strategy

## Multi-Workspace + Annotations Architecture (2026-02-07)
- Full plan: `.claude/agent-memory/principal-engineer/multi-workspace-annotations-plan.md`
- 3 features: Multi-Workspace, Viewer Annotations, Segmenter Tier Selection
- 5 architecture decisions (AD-1 through AD-5)
- 4 implementation phases, ~14 work items, ~50 new tests
- Key decisions: path refs (no copy/symlink), client-side tier filtering, reuse /segments/load
- New models: VideoRef, WorkspaceConfig, WorkspacesFile, TierSelector
- New components: AnnotationTierDisplay, TierSelector, WorkspaceSwitcher
- Migration: workspace.json -> workspaces.json with auto "Default" workspace

## Frontend Redesign Architecture (2026-02-07)
- Full plan: `.claude/agent-memory/principal-engineer/frontend-redesign-plan.md`
- Studio.tsx: 1612 lines monolith -> 20 files, ~180 line orchestrator
- Library: `react-resizable-panels` for horizontal/vertical split layout
- PiP: Browser API primary, draggable floating panel fallback
- 6 new hooks extracted from Studio.tsx inline logic
- New `components/studio/` directory for all Studio sub-components
- Legacy Viewer.tsx (1172 lines) + Segmenter.tsx (1251 lines) to be deleted
- Key layout: video panel (25-75%) | data panel (25-75%), always visible annotations
- 20 technical labels mapped to linguist-friendly alternatives
- State: No new stores; existing appStore + segmenterStore sufficient

## Frontend State Architecture Notes
- appStore.ts: ~785 lines, handles viewer state, data source, extraction, workspace, notifications
- useAppStore has shallow selectors (useViewerPlayback, useViewerPaths, etc.)
- segmenterStore.ts: separate store for segment editing (undo/redo, predictions)
- workspaceStore.ts: workspace scanning, matches, video discovery
- Zustand persist: only persists theme, sidebar, extraction paths, output path, recent items, data source (without videos array)

## Test Suite Status
- 1273 tests passing (1 pre-existing flake in tsne)
- 51% coverage overall, API routers at 35% avg
- conftest.py fixtures now seeded (fixed in audit)
