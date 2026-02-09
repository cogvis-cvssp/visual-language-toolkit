# Frontend Audit Agent Memory

## Architecture Overview
- **Stack**: React 18, TypeScript, Vite, TailwindCSS, Zustand, React Query, React Router
- **Entry**: main.tsx -> ServerConnectionGate -> App.tsx (routes)
- **Layout**: Layout.tsx wraps all routes with sidebar + header
- **Stores**: appStore (god-store, persisted 'vltk-storage') + workspaceStore ('vltk-workspace') + useSegmenterStore
- **API**: api/index.ts (~1579 lines), queryKeys.ts factory
- **UI**: Radix UI primitives, lucide-react icons, cva variants

## Pages/Routes (Post-Redesign 2026-02-07)
- / (Project/Datasets), /studio (unified viewer+segmenter), /process (extraction)
- /analysis (layout) -> vocabulary, concordance, ngrams, cooccurrence, quality, reliability, non-manual, phonology, cross-dataset, embeddings
- /settings
- Legacy redirects: /viewer->/studio, /segmenter->/studio?mode=segment, /extract->/process, /datasets->/

## Studio Decomposition (2026-02-07)
- **Orchestrator**: Studio.tsx (114 lines) - routes to EmptyStudioState, ViewModeContent, SegmentModeContent
- **20 sub-components** in `components/studio/`
- **6 hooks**: useStudioMode, useViewerData, useOverlayManager, useSegmenterData, usePlaybackControls, usePictureInPicture
- ResizableStudioLayout + LayoutToggle created but NOT wired in (available for future use)
- PiPPlaceholder + usePictureInPicture created but NOT wired into ViewModeContent/VideoPanel
- react-resizable-panels v4.6.2 (Group, Panel, Separator, useDefaultLayout API)

## Fixed Issues (2026-02-07 Redesign Test)
- Stale route navigations in GlossSearch.tsx, Dashboard.tsx, Data.tsx, Jobs.tsx, Tools.tsx
  - /viewer -> /studio, /segmenter -> /studio?mode=segment, /extract -> /process, /datasets -> /

## Resizable Layout (Fixed 2026-02-07)
- ResizableStudioLayout is now wired into both ViewModeContent and SegmentModeContent
- LayoutToggle/useLayoutDirection is wired into both mode contents
- **Size convention**: Numeric = pixels, string = percentages. `defaultSize="50"` = 50%, `defaultSize={50}` = 50px.
- **Storage keys**: `react-resizable-panels:${[id, ...panelIds].join(":")}`. Adding `panelIds` changes key format.
- Panel IDs: `studio-video`, `studio-data`. Per-orientation storage keys.
- Overflow chain: `overflow-hidden` on wrapper -> `overflow-hidden` on Panel -> `overflow-auto` on content.

## Known Unwired Features
- PiP (isPiP, onPiPToggle, pipSupported): VideoPlayer accepts props but VideoPanel doesn't pass them
- PiPPlaceholder: Component exists but not used

## Analysis Pages Architecture
- **AnalysisHub** (index.tsx): Uses `api.listDatasets()` + `api.validateDatasetConnections()` directly (LEGACY)
- **Dedicated pages**: Use `WorkspaceDatasetSelector` + `useWorkspaceAwareDataset` hook
- **CrossDataset**: Uses `api.listDatasets()` directly (no workspace awareness)
- **Placeholder pages** (Reliability, NonManual, Phonology): Use `ComingSoon` component

## Design System
- HSL CSS vars (light + dark), cva for Button (9 variants) + Card (4 variants)
- 14px body, 2px border-radius
- font-mono: correctly used for data values (timestamps, paths, frame numbers, kbd shortcuts)
- Natural language labels in sidebar and toolbar buttons

## Key File Sizes (Post-Decomposition)
- Studio.tsx: 114 lines (was 1612)
- ViewModeContent.tsx: 229 | SegmentModeContent.tsx: 207
- useViewerData.ts: 166 | useSegmenterData.ts: 237
- appStore.ts ~785 | Layout.tsx ~893 | api/index.ts ~1579

## Build Stats
- Main chunk: ~1176 KB (gzip 316 KB) - large, could benefit from code splitting
- PoseViewer3D: Already lazy-loaded (849 KB chunk)

## Full Audit Reports
- Initial: `.claude/reports/frontend_audit.md` (33 issues)
- Redesign test: inline (2026-02-07)
