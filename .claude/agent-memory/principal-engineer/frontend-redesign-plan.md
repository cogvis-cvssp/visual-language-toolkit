# Frontend Redesign: Studio.tsx Decomposition & Resizable Panel Layout

**Date:** 2026-02-07
**Author:** Principal Engineer
**Status:** Architecture Plan (for review)

---

## 1. Problem Statement

Studio.tsx is a 1612-line monolith that combines View mode and Segment mode into a single component. Additionally, the legacy Viewer.tsx (1172 lines) and Segmenter.tsx (1251 lines) still exist with duplicated logic. Key UX problems for sign language linguists:

1. **Video has fixed size** -- linguists cannot enlarge videos to see fine hand movements
2. **Annotations scroll below the fold** -- timeline/annotations are obscured when watching video
3. **No pop-out video** -- linguists cannot float the video above their annotation work
4. **Technical labels** -- strings like "NO_DATA_SOURCE", "POSE_DATA", "SEGS" are unfriendly
5. **No resizable panels** -- users cannot customize the layout for their workflow

## 2. Architecture Decisions

### AD-1: Resizable Panel Library

**Recommendation:** `react-resizable-panels` (npm: `react-resizable-panels`)

**Why:**
- Zero-dependency, lightweight (~4KB gzipped)
- Keyboard accessible (arrow keys to resize)
- Persists layout to localStorage out-of-the-box
- Works with CSS flexbox (no absolute positioning)
- Already used widely in VS Code-style layouts
- Supports min/max constraints, collapsible panels
- No conflict with existing Radix UI / Tailwind setup

**Rejected alternatives:**
- `react-grid-layout`: Overkill for panel splits, brings drag-and-drop grid that we don't need
- `allotment`: Good but less React-idiomatic, heavier
- Custom CSS resize: No keyboard accessibility, no persistence, fragile

### AD-2: Layout Strategy

**Two-panel horizontal split** (default) with mode-dependent content:

```
┌─────────────────────────────────────────────┐
│ Toolbar (mode tabs, video selector, actions)│
├───────────────────┬─────────────────────────┤
│                   │                         │
│   Video Panel     │   Data Panel            │
│   (resizable)     │   (resizable)           │
│                   │                         │
│   - VideoPlayer   │  View mode:             │
│   - PiP button    │   - Pose Viewer         │
│   - Overlay ctrls │   - Segment Timeline    │
│                   │   - Annotation Tiers    │
│                   │   - Segment Details     │
│                   │                         │
│                   │  Segment mode:          │
│                   │   - DualTimeline        │
│                   │   - Metrics Panel       │
│                   │   - Segment Properties  │
│                   │                         │
├───────────────────┴─────────────────────────┤
│ Playback Controls Bar (always visible)      │
└─────────────────────────────────────────────┘
```

**Key constraints:**
- Video panel: min 25% / max 75% of width, default 50%
- Data panel: min 25% / max 75%, default 50%
- Playback controls bar: fixed height, outside the resizable area
- Layout persisted to localStorage via `react-resizable-panels` `autoSaveId`
- Timeline/annotations are INSIDE the data panel's scrollable area, never below the fold
- In segment mode, the DualTimeline fills the data panel vertically

**Alternative: Vertical split** (video on top, data below) available via a layout toggle button in the toolbar. The user can switch between horizontal and vertical splits. The layout preference persists.

### AD-3: Pop-out / Picture-in-Picture

**Two-tier approach:**

1. **Browser PiP API (primary)** -- Uses `HTMLVideoElement.requestPictureInPicture()`. This is the simplest and most reliable approach. The browser renders the video in a floating OS-level window that stays on top. Keyboard shortcuts continue to work in the main window. Supported in Chrome, Edge, Firefox, Safari.

2. **Floating draggable panel (fallback)** -- For browsers without PiP support or when the user wants the video inside the app window (e.g., to see overlay controls), we render a draggable floating `<div>` with fixed positioning. This uses the browser's native `ResizeObserver` and `pointerdown/move/up` for drag -- no library needed.

**Implementation:**
- Add a "Pop out" button (Lucide `PictureInPicture2` icon) to the VideoPlayer controls
- When PiP is active, the video panel shows a "Video is floating -- click to return" placeholder
- PiP exit (via browser chrome or our button) returns the video to its panel
- The floating panel variant uses `position: fixed; z-index: 9999` with a drag handle
- Video time sync continues via the existing `currentTime` / `onTimeUpdate` props -- PiP doesn't break this because the `<video>` element remains the same DOM node

### AD-4: State Management Strategy

**No new stores.** The existing `appStore.ts` (viewer state) and `segmenterStore.ts` (segment mode state) are sufficient. The decomposed components receive state via props drilled from Studio.tsx or via the existing Zustand hooks.

**New local state in Studio.tsx (minimal):**
- `layoutDirection: 'horizontal' | 'vertical'` (persisted via `react-resizable-panels`)
- `isPiPActive: boolean`
- Existing state remains unchanged

### AD-5: Component File Size Policy

Every new component file must be **under 200 lines** (excluding imports and type definitions). If a component approaches 200 lines, it should be further decomposed or its logic extracted into a custom hook.

---

## 3. Component Decomposition

### 3.1 New Component Tree

```
Studio.tsx (~180 lines)
├── StudioToolbar.tsx (~150 lines)
│   ├── ModeTabBar.tsx (~30 lines) [exists, extract from Studio.tsx]
│   ├── VideoSelector.tsx (~60 lines)
│   ├── ViewModeToolbar.tsx (~80 lines) [view mode feature toggles + overlay buttons]
│   └── SegmentModeToolbar.tsx (~80 lines) [GT load, predict, evaluate, export buttons]
│
├── VideoPanel.tsx (~120 lines)
│   ├── VideoPlayer.tsx [exists, add PiP support]
│   └── PiPPlaceholder.tsx (~30 lines) [shown when video is in PiP]
│
├── ViewModeDataPanel.tsx (~150 lines)
│   ├── PoseViewerPanel.tsx (~80 lines)
│   ├── SegmentTimeline.tsx (~60 lines) [wraps Timeline with zoom controls]
│   ├── AnnotationPanel.tsx (~60 lines) [wraps AnnotationTierDisplay]
│   └── SegmentDetailsSidebar.tsx (~100 lines) [extracted from inline JSX]
│
├── SegmentModeDataPanel.tsx (~120 lines)
│   ├── DualTimeline [exists]
│   ├── MetricsPanel.tsx (~80 lines) [exists in Studio.tsx, extract]
│   ├── SegmentProperties.tsx (~80 lines) [exists in Studio.tsx, extract]
│   └── SegmenterVideoPopover.tsx (~100 lines) [exists in Studio.tsx, extract]
│
├── PlaybackControlsBar.tsx (~100 lines)
│   ├── TransportControls.tsx (~50 lines) [play/pause, skip, frame step]
│   ├── SpeedSelector.tsx (~50 lines) [playback speed dropdown]
│   └── TimeDisplay.tsx (~30 lines) [time + frame counters]
│
├── ShortcutsModal.tsx (~60 lines) [extracted from inline modal JSX]
│
└── EmptyStudioState.tsx (~60 lines) [the "no video loaded" state]
```

### 3.2 File Breakdown

| File | Lines (est.) | Responsibility |
|------|------|----------------|
| `Studio.tsx` | ~180 | Orchestrator: mode routing, panel layout, state wiring |
| `StudioToolbar.tsx` | ~150 | Toolbar rendering, delegates to sub-toolbars by mode |
| `ModeTabBar.tsx` | ~30 | View/Segment tab switcher (already exists inline) |
| `VideoSelector.tsx` | ~60 | Video dropdown selector |
| `ViewModeToolbar.tsx` | ~80 | Landmarks, Segments, Annotations, overlay toggles, view mode selector |
| `SegmentModeToolbar.tsx` | ~80 | Load GT, Tier Selector, Predict, Evaluate, Extract, Export buttons |
| `VideoPanel.tsx` | ~120 | Video player wrapper with PiP button, overlay controls |
| `PiPPlaceholder.tsx` | ~30 | "Video floating" placeholder |
| `ViewModeDataPanel.tsx` | ~150 | View mode right panel: pose viewer, timeline, annotations |
| `PoseViewerPanel.tsx` | ~80 | 2D/3D/Mesh pose viewer with lazy loading |
| `SegmentTimeline.tsx` | ~60 | Timeline + zoom controls wrapper |
| `AnnotationPanel.tsx` | ~60 | Annotation tier display wrapper |
| `SegmentDetailsSidebar.tsx` | ~100 | Selected segment details (view mode) |
| `SegmentModeDataPanel.tsx` | ~120 | Segment mode right panel: DualTimeline, metrics, properties |
| `MetricsPanel.tsx` | ~80 | GT/Prediction counts + F1/IoU metrics |
| `SegmentProperties.tsx` | ~80 | Selected segment properties (segment mode) |
| `SegmenterVideoPopover.tsx` | ~100 | Video source selection popover |
| `PlaybackControlsBar.tsx` | ~100 | Playback transport, speed, time display |
| `ShortcutsModal.tsx` | ~60 | Keyboard shortcuts help modal |
| `EmptyStudioState.tsx` | ~60 | Empty state with path inputs |

**Total: ~1700 lines across 20 files** (vs 1612 in one file + 1172 Viewer + 1251 Segmenter = 4035 lines of duplicated logic)

### 3.3 Custom Hooks to Extract

| Hook | Source | Responsibility |
|------|--------|----------------|
| `useStudioMode.ts` (~30 lines) | Studio.tsx lines 303-318 | URL param sync for mode |
| `useViewerData.ts` (~80 lines) | Studio.tsx lines 566-698 | Feature detection, pose/segment queries, auto-path population |
| `useOverlayManager.ts` (~80 lines) | Studio.tsx lines 580-678 | Overlay check, generation, job tracking |
| `useSegmenterData.ts` (~80 lines) | Studio.tsx lines 403-498 | Segmenter state, GT loading, tier filtering |
| `usePlaybackControls.ts` (~50 lines) | Studio.tsx lines 700-737 | Frame skip, seek, speed, zoom handlers |
| `usePictureInPicture.ts` (~40 lines) | New | PiP API integration, fallback state |

---

## 4. Resizable Panel Layout Implementation

### 4.1 Dependencies

```bash
npm install react-resizable-panels
```

### 4.2 Studio.tsx Layout Code (Simplified)

```tsx
import { Panel, PanelGroup, PanelResizeHandle } from 'react-resizable-panels'

function Studio() {
  const { mode } = useStudioMode()
  const [layoutDirection, setLayoutDirection] = useState<'horizontal' | 'vertical'>('horizontal')

  return (
    <div className="h-full flex flex-col">
      <StudioToolbar mode={mode} layoutDirection={layoutDirection} onLayoutChange={setLayoutDirection} />

      <PanelGroup
        direction={layoutDirection}
        autoSaveId="studio-layout"
        className="flex-1"
      >
        <Panel defaultSize={50} minSize={25} maxSize={75}>
          <VideoPanel />
        </Panel>

        <PanelResizeHandle className="w-1.5 bg-border hover:bg-primary/50 transition-colors" />

        <Panel defaultSize={50} minSize={25}>
          {mode === 'view' ? <ViewModeDataPanel /> : <SegmentModeDataPanel />}
        </Panel>
      </PanelGroup>

      <PlaybackControlsBar />
    </div>
  )
}
```

### 4.3 Resize Handle Styling

```css
/* In index.css */
[data-panel-resize-handle-id] {
  @apply relative transition-colors;
}

[data-panel-resize-handle-id]:hover,
[data-panel-resize-handle-id][data-resize-handle-active] {
  @apply bg-primary/40;
}

/* Vertical grab indicator */
[data-panel-resize-handle-id]::after {
  content: '';
  @apply absolute top-1/2 left-1/2 -translate-x-1/2 -translate-y-1/2;
  @apply w-1 h-8 rounded-full bg-muted-foreground/30;
}
```

---

## 5. Pop-out / PiP Implementation

### 5.1 usePictureInPicture Hook

```tsx
function usePictureInPicture(videoRef: RefObject<HTMLVideoElement>) {
  const [isPiP, setIsPiP] = useState(false)
  const supported = typeof document !== 'undefined' && 'pictureInPictureEnabled' in document

  const enterPiP = useCallback(async () => {
    if (!videoRef.current || !supported) return
    try {
      await videoRef.current.requestPictureInPicture()
      setIsPiP(true)
    } catch (err) {
      console.warn('PiP not available:', err)
    }
  }, [videoRef, supported])

  const exitPiP = useCallback(async () => {
    if (document.pictureInPictureElement) {
      await document.exitPictureInPicture()
      setIsPiP(false)
    }
  }, [])

  // Listen for PiP exit via browser chrome
  useEffect(() => {
    const video = videoRef.current
    if (!video) return
    const handleLeave = () => setIsPiP(false)
    video.addEventListener('leavepictureinpicture', handleLeave)
    return () => video.removeEventListener('leavepictureinpicture', handleLeave)
  }, [videoRef])

  return { isPiP, enterPiP, exitPiP, supported }
}
```

### 5.2 VideoPlayer Changes

Add a PiP button to the existing controls bar:

```tsx
// In VideoPlayer.tsx controls section
{pipSupported && (
  <Button variant="ghost" size="icon" className="text-white hover:bg-white/20" onClick={isPiP ? exitPiP : enterPiP}>
    <PictureInPicture2 className="w-5 h-5" />
  </Button>
)}
```

Expose the `videoRef` so the parent can pass it to `usePictureInPicture`:

```tsx
interface VideoPlayerProps {
  // ...existing props
  onVideoRef?: (ref: HTMLVideoElement | null) => void
}
```

### 5.3 PiPPlaceholder Component

When PiP is active, the video panel shows:

```tsx
function PiPPlaceholder({ onReturn }: { onReturn: () => void }) {
  return (
    <div className="h-full flex items-center justify-center bg-muted/20 border border-dashed border-border">
      <div className="text-center">
        <PictureInPicture2 className="w-8 h-8 mx-auto mb-3 text-muted-foreground" />
        <p className="text-sm text-muted-foreground mb-3">Video is floating</p>
        <Button variant="outline" size="sm" onClick={onReturn}>
          Return to panel
        </Button>
      </div>
    </div>
  )
}
```

---

## 6. User-Friendly Language Map

Replace all technical/developer-facing labels with linguist-friendly alternatives:

| Current (Technical) | New (Linguist-Friendly) | Context |
|---------------------|------------------------|---------|
| `NO_DATA_SOURCE` | "No video loaded" | Empty state heading |
| `SELECT_VIDEO` | "Choose a video to begin" | Video placeholder |
| `NO_VIDEOS_FOUND` | "No videos found" | Empty dropdown (already good in Studio) |
| `POSE_DATA` | "Body Tracking" | Pose viewer panel title |
| `NO_POSE_DATA` | "No body tracking data" | Pose viewer empty state |
| `SEGS` | "Segments" | Toolbar toggle button |
| `POSE` | "Landmarks" | Toolbar toggle button (already updated in Studio) |
| `ANNOT` | "Annotations" | Toolbar toggle button (already updated in Studio) |
| `TIMELINE` | "Timeline" | Section heading |
| `NO_SEGMENTS` | "No segments available" | Empty timeline state |
| `NO_ELAN_FILE` | "No annotation file paired" | Empty annotation state |
| `LOADING_ANNOTATIONS...` | "Loading annotations..." | Loading state |
| `NO_ANNOTATION_TIERS` | "No annotation tiers found" | AnnotationTierDisplay empty |
| `LOADING_3D...` | "Loading 3D viewer..." | 3D viewer lazy load |
| `3D_VIEWER_UNAVAILABLE` | "3D viewer unavailable" | 3D viewer error fallback |
| `VIDEO_SOURCE` | "Video" | Viewer card title |
| `SHORTCUTS` | "Keyboard Shortcuts" | Shortcuts modal title |
| `GO_TO_START` | "Go to start" | Segment detail button |
| `GO_TO_END` | "Go to end" | Segment detail button |
| `select_video` | "Choose a video..." | Video selector placeholder |
| `SEGMENT` (toolbar) | "Segment" | Mode tab |
| `VIEWER` | "Studio" | Page title (already done) |
| `Load GT` | "Load Ground Truth" | Segmenter button (already updated in Studio) |
| `F{currentFrame}` | `Frame {currentFrame}` | Frame counter |

**Guidelines for new labels:**
- Use sentence case, not ALL_CAPS
- Use natural language ("No video loaded") not code identifiers ("NO_DATA_SOURCE")
- Icons help convey meaning -- keep existing icon usage
- Tooltips provide detail when button text is abbreviated

---

## 7. Legacy File Cleanup

### Files to Delete After Migration

| File | Lines | Reason |
|------|-------|--------|
| `frontend/src/pages/Viewer.tsx` | 1172 | All functionality absorbed into Studio view mode |
| `frontend/src/pages/Segmenter.tsx` | 1251 | All functionality absorbed into Studio segment mode |

### Route Changes

The existing routes `/viewer` and `/segmenter` already redirect to `/studio` and `/studio?mode=segment` respectively via the App.tsx router. After confirming no external links point to the old routes, the redirect entries and legacy files can be removed.

---

## 8. Implementation Phases

### Phase 1: Infrastructure (Task #2)
1. Install `react-resizable-panels`
2. Create the resizable panel skeleton in Studio.tsx (PanelGroup + two Panels)
3. Add resize handle styling to index.css
4. Add layout direction toggle (horizontal/vertical) in toolbar
5. Verify the layout persists across page reloads

### Phase 2: PiP (Task #3)
1. Create `usePictureInPicture.ts` hook
2. Add PiP button to VideoPlayer.tsx
3. Create PiPPlaceholder.tsx
4. Wire into VideoPanel.tsx

### Phase 3: Language & Design (Task #4)
1. Replace all technical labels per the map in Section 6
2. Update AnnotationTierDisplay.tsx empty state text
3. Update Viewer.tsx labels (if still used as a reference)
4. Visual polish pass on panel borders, spacing

### Phase 4: Decomposition (Task #5)
1. Extract hooks: `useStudioMode`, `useViewerData`, `useOverlayManager`, `useSegmenterData`, `usePlaybackControls`
2. Extract components per Section 3.2 table
3. Rewrite Studio.tsx as the ~180-line orchestrator
4. Delete Viewer.tsx and Segmenter.tsx (legacy)
5. Update barrel exports in `pages/index.ts`

### Phase 5: Testing (Task #6)
1. Verify both View and Segment modes work end-to-end
2. Test resizable panels at extreme sizes (min/max constraints)
3. Test PiP in Chrome, Firefox, Safari
4. Test keyboard shortcuts in both modes
5. Test layout persistence across reloads
6. Test empty states (no video, no poses, no segments, no ELAN)
7. Test overlay generation and display
8. Verify no regressions in existing functionality

### Phase 6: Code Quality (Task #7)
1. Run bloat-killer agent on all new/modified files
2. Verify all files under 200 lines
3. Check for dead code from legacy files
4. Verify TypeScript types are clean

---

## 9. Risk Assessment

| Risk | Likelihood | Impact | Mitigation |
|------|-----------|--------|------------|
| react-resizable-panels conflicts with existing flex layout | Low | Medium | Test early in Phase 1; library is flexbox-native |
| PiP API not supported in older browsers | Medium | Low | Graceful fallback: hide the PiP button when unsupported |
| State management breaks during decomposition | Medium | High | Decompose incrementally; test each extraction before continuing |
| Overlay video sync breaks in PiP | Low | Medium | Overlay video is a separate `<video>` element that stays in the DOM; PiP only moves the primary video |
| Layout direction change loses panel sizes | Low | Low | react-resizable-panels uses separate autoSaveId per direction |
| Legacy route breakage | Low | Medium | Keep redirects in App.tsx for 1 release cycle |

---

## 10. Success Criteria

1. Studio.tsx is under 200 lines
2. No component file exceeds 200 lines (excluding types/imports)
3. Video panel is resizable from 25-75% width (or height in vertical mode)
4. PiP works in Chrome and Firefox (Safari is a bonus)
5. Timeline and annotations are ALWAYS visible without scrolling in horizontal layout
6. All keyboard shortcuts work in both modes
7. Layout preferences persist across sessions
8. All existing tests pass
9. No technical labels visible to users (per Section 6 map)
10. Legacy Viewer.tsx and Segmenter.tsx deleted

---

## Appendix A: Prop Interfaces for Key Components

### StudioToolbar

```tsx
interface StudioToolbarProps {
  mode: StudioMode
  onModeChange: (mode: StudioMode) => void
  layoutDirection: 'horizontal' | 'vertical'
  onLayoutDirectionChange: (dir: 'horizontal' | 'vertical') => void
  // View mode
  hasPoseFeatures: boolean
  hasSegmentFeatures: boolean
  hasAnnotations: boolean
  has3DFeatures: boolean
  showPoseOverlay: boolean
  showSegments: boolean
  showAnnotations: boolean
  poseViewMode: PoseViewMode
  onTogglePoseOverlay: () => void
  onToggleSegments: () => void
  onToggleAnnotations: () => void
  onPoseViewModeChange: (mode: PoseViewMode) => void
  // Overlay
  currentFeatures: ExtractedFeatures | null
  activeOverlay: string | null
  overlayGeneratingType: string | null
  onOverlayToggle: (type: string) => void
  // Video selector
  videos: VideoInfo[]
  selectedVideo: VideoInfo | null
  currentVideoPath: string | undefined
  onVideoSelect: (video: VideoInfo) => void
  // Status
  currentTime: number
  duration: number
  currentFrame: number
  totalFrames: number | undefined
  // Shortcuts
  showShortcuts: boolean
  onToggleShortcuts: () => void
}
```

### VideoPanel

```tsx
interface VideoPanelProps {
  videoUrl: string | undefined
  currentTime: number
  isPlaying: boolean
  onTimeUpdate: (time: number) => void
  onPlayPause: (playing: boolean) => void
  onDurationChange: (duration: number) => void
  playbackSpeed: number
  overlayUrl?: string
  showOverlay?: boolean
  isPiP: boolean
  onEnterPiP: () => void
  onExitPiP: () => void
  pipSupported: boolean
}
```

### PlaybackControlsBar

```tsx
interface PlaybackControlsBarProps {
  currentTime: number
  duration: number
  currentFrame: number
  totalFrames: number | undefined
  isPlaying: boolean
  playbackSpeed: number
  onPlayPause: () => void
  onSkipFrames: (n: number) => void
  onSpeedChange: (speed: number) => void
  disabled: boolean
}
```

---

## Appendix B: Directory Structure After Redesign

```
frontend/src/
├── components/
│   ├── studio/                    # NEW: Studio sub-components
│   │   ├── StudioToolbar.tsx
│   │   ├── ModeTabBar.tsx
│   │   ├── VideoSelector.tsx
│   │   ├── ViewModeToolbar.tsx
│   │   ├── SegmentModeToolbar.tsx
│   │   ├── VideoPanel.tsx
│   │   ├── PiPPlaceholder.tsx
│   │   ├── ViewModeDataPanel.tsx
│   │   ├── PoseViewerPanel.tsx
│   │   ├── SegmentTimeline.tsx
│   │   ├── AnnotationPanel.tsx
│   │   ├── SegmentDetailsSidebar.tsx
│   │   ├── SegmentModeDataPanel.tsx
│   │   ├── PlaybackControlsBar.tsx
│   │   ├── ShortcutsModal.tsx
│   │   ├── EmptyStudioState.tsx
│   │   └── index.ts               # Barrel export
│   ├── segmenter/                  # Existing, unchanged
│   │   ├── DualTimeline.tsx
│   │   ├── ExportDialog.tsx
│   │   ├── MetricsPanel.tsx        # MOVED from Studio.tsx inline
│   │   ├── SegmentProperties.tsx   # MOVED from Studio.tsx inline
│   │   ├── ...
│   │   └── index.ts
│   ├── viewer/                     # Existing
│   │   ├── AnnotationTierDisplay.tsx
│   │   └── index.ts
│   └── VideoPlayer.tsx             # Existing, PiP additions
│
├── hooks/
│   ├── useStudioMode.ts            # NEW
│   ├── useViewerData.ts            # NEW
│   ├── useOverlayManager.ts        # NEW
│   ├── useSegmenterData.ts         # NEW
│   ├── usePlaybackControls.ts      # NEW
│   ├── usePictureInPicture.ts      # NEW
│   └── ...existing hooks
│
├── pages/
│   ├── Studio.tsx                  # REWRITTEN: ~180 lines
│   ├── index.ts                    # Updated exports
│   └── ...other pages
```
