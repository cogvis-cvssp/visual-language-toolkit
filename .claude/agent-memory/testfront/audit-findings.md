# Frontend Audit Findings - 2026-02-06

## Critical Issues Found
1. useSegmenterUnsavedChangesWarning - NOT a proper React hook, side effects outside useEffect
2. Dashboard dual export (named + default) - potential import resolution issue
3. AnnotationBrowser exported but never routed
4. process.env.NODE_ENV won't work in Vite (use import.meta.env.MODE)
5. Duplicate SegmentationMetrics types with DIFFERENT field names (camelCase vs snake_case)
6. /export route missing error boundary wrapper
7. Viewer.tsx multiple useEffect hooks with missing dependency arrays
8. Segmenter useSegmenterUnsavedChangesWarning not called anywhere

## High Issues
1. Accessibility: Only 9 files in components/ use aria-* attributes
2. No lazy loading for pages (all eagerly imported in App.tsx)
3. Only 1 file uses React.memo, minimal memo() usage
4. Video dropdown in Viewer has no click-outside-to-close
5. Settings page uses native confirm() instead of proper dialog
6. useEventListener defined BOTH in App.tsx AND hooks/useEventListener.ts

## Medium Issues
1. Hardcoded GitHub/docs URLs pointing to placeholder repos
2. Inline Toggle component defined inside Settings.tsx
3. Three.js + drei imported even when only 2D view is used (lazy loaded at Viewer level but still)
4. Multiple ErrorBoundary implementations (App.tsx inline, common/ErrorBoundary.tsx, Dashboard local)

## What Works Well
- Comprehensive error boundary coverage per route
- Good store decomposition (6 domain stores + backward compat)
- Proper React Query usage with staleTime configuration
- Keyboard shortcuts in Viewer and Segmenter
- Segmenter store with full undo/redo and persistence
- ServerConnectionGate provides good UX for server-down state
- CommandPalette with fuzzy search
- Technical design aesthetic is consistent
