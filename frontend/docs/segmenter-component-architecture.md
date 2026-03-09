# SLTK Segmenter Tool - Component Architecture

**Author:** FE-2 (Senior React Component Architect)
**Date:** 2026-02-02
**Stack:** React 18 + TypeScript + Zustand + TanStack Query

---

## 1. Overview

The Segmenter Tool is a dedicated page for comparing, editing, and evaluating temporal segmentations in sign language video data. It enables researchers to:

- Load ground truth annotations and model predictions side-by-side
- Visualize segment boundaries on synchronized dual timelines
- Edit segments (create, modify, delete)
- Evaluate segmentation metrics (IoU, boundary precision/recall, F1)
- Export corrected annotations to ELAN (.eaf) or JSON formats

---

## 2. Component Hierarchy

```
SegmenterPage
├── SegmenterToolbar
│   ├── VideoSourceSelector
│   ├── AnnotationLoader (ground truth)
│   ├── PredictionLoader (model output)
│   ├── EvaluateButton
│   ├── ExportMenu
│   └── ViewModeToggle
│
├── VideoSyncPanel
│   ├── VideoPlayer (reused)
│   ├── PoseOverlay (optional)
│   └── PlaybackControls
│       ├── PlayPauseButton
│       ├── FrameSteppers
│       ├── SpeedControl
│       └── TimeDisplay
│
├── DualTimelineView
│   ├── TimeRuler
│   ├── GroundTruthTimeline
│   │   ├── TierTrack[] (reused MultiTierTimeline internals)
│   │   └── SegmentHandle[] (for editing)
│   ├── PredictionTimeline
│   │   ├── TierTrack[]
│   │   └── SegmentHandle[]
│   ├── Playhead
│   ├── ComparisonOverlay (shows IoU per segment)
│   └── ZoomControls
│
├── SegmentPropertiesPanel
│   ├── SelectedSegmentInfo
│   │   ├── TimeRange (editable)
│   │   ├── LabelInput
│   │   ├── TierSelector
│   │   └── ConfidenceDisplay
│   ├── SegmentActions
│   │   ├── SplitSegmentButton
│   │   ├── MergeSegmentsButton
│   │   ├── DeleteSegmentButton
│   │   └── DuplicateSegmentButton
│   └── QuickNavigation
│       ├── PrevSegmentButton
│       └── NextSegmentButton
│
├── MetricsPanel (collapsible)
│   ├── MetricsSummary
│   │   ├── BoundaryPrecision
│   │   ├── BoundaryRecall
│   │   ├── BoundaryF1
│   │   └── MeanIoU
│   ├── PerTierMetrics
│   └── PerSegmentBreakdown (table)
│
└── ExportPanel (modal/drawer)
    ├── FormatSelector (ELAN, JSON, CSV)
    ├── TierFilter
    ├── OutputPathInput
    └── ExportButton
```

---

## 3. TypeScript Interfaces

### 3.1 Core Data Types (extend existing `/src/types/index.ts`)

```typescript
// Already exists - reuse
export interface Segment {
  start: number
  end: number
  label?: string
  confidence?: number
  tier: string
}

// New types for Segmenter
export interface EditableSegment extends Segment {
  id: string                    // Unique ID for tracking edits
  source: 'ground_truth' | 'prediction' | 'user_created'
  modified?: boolean            // Has been edited from original
  iouScore?: number            // IoU with matching segment from other source
  matchedSegmentId?: string    // ID of matched segment for comparison
}

export interface SegmenterSession {
  videoPath: string
  groundTruthPath?: string
  predictionPath?: string
  groundTruthSegments: EditableSegment[]
  predictionSegments: EditableSegment[]
  metrics?: SegmentationMetrics
  hasUnsavedChanges: boolean
}

export interface SegmentationMetrics {
  boundary_precision: number
  boundary_recall: number
  boundary_f1: number
  mean_iou: number
  per_tier_metrics?: Record<string, {
    precision: number
    recall: number
    f1: number
    iou: number
    count: number
  }>
  per_segment_iou?: Array<{
    ground_truth_id: string
    prediction_id?: string
    iou: number
    label: string
  }>
}

export interface SegmentEdit {
  type: 'create' | 'modify' | 'delete' | 'split' | 'merge'
  timestamp: number
  segmentIds: string[]
  previousState?: EditableSegment[]
  newState?: EditableSegment[]
}
```

### 3.2 Component Props

```typescript
// =========================================================================
// SegmenterPage
// =========================================================================
// No props - top-level page component, uses route params and stores

// =========================================================================
// SegmenterToolbar
// =========================================================================
export interface SegmenterToolbarProps {
  session: SegmenterSession | null
  onLoadVideo: (path: string) => void
  onLoadGroundTruth: (path: string) => Promise<void>
  onLoadPrediction: (path: string) => Promise<void>
  onEvaluate: () => Promise<void>
  onExport: () => void
  isEvaluating: boolean
  className?: string
}

// =========================================================================
// VideoSyncPanel
// =========================================================================
export interface VideoSyncPanelProps {
  videoPath?: string
  currentTime: number
  duration: number
  isPlaying: boolean
  playbackSpeed: number
  fps?: number
  showPoseOverlay?: boolean
  posePath?: string
  onTimeUpdate: (time: number) => void
  onPlayPause: (playing: boolean) => void
  onSpeedChange: (speed: number) => void
  onDurationChange: (duration: number) => void
  onSeek: (time: number) => void
  className?: string
}

// =========================================================================
// DualTimelineView
// =========================================================================
export interface DualTimelineViewProps {
  duration: number
  currentTime: number
  groundTruthSegments: EditableSegment[]
  predictionSegments: EditableSegment[]
  selectedSegmentId?: string
  zoom: number
  showComparison: boolean
  editableSource: 'ground_truth' | 'prediction' | 'both'
  onSeek: (time: number) => void
  onSegmentClick: (segment: EditableSegment) => void
  onSegmentEdit: (segment: EditableSegment) => void
  onSegmentCreate: (start: number, end: number, source: 'ground_truth' | 'prediction') => void
  onZoomChange: (zoom: number) => void
  className?: string
}

export interface TimelineTrackProps {
  segments: EditableSegment[]
  duration: number
  currentTime: number
  label: string
  color: string
  isEditable: boolean
  selectedSegmentId?: string
  showIoU: boolean
  onSegmentClick: (segment: EditableSegment) => void
  onSegmentDragStart: (segment: EditableSegment, handle: 'start' | 'end' | 'body') => void
  onSegmentDrag: (segment: EditableSegment, newStart: number, newEnd: number) => void
  onSegmentDragEnd: (segment: EditableSegment) => void
  onSegmentCreate: (start: number, end: number) => void
}

export interface SegmentHandleProps {
  segment: EditableSegment
  position: 'start' | 'end'
  onDragStart: () => void
  onDrag: (deltaTime: number) => void
  onDragEnd: () => void
}

// =========================================================================
// SegmentPropertiesPanel
// =========================================================================
export interface SegmentPropertiesPanelProps {
  segment: EditableSegment | null
  allSegments: EditableSegment[]
  availableTiers: string[]
  onUpdate: (segment: EditableSegment) => void
  onDelete: (segmentId: string) => void
  onSplit: (segmentId: string, splitTime: number) => void
  onMerge: (segmentIds: string[]) => void
  onNavigate: (direction: 'prev' | 'next') => void
  className?: string
}

export interface SelectedSegmentInfoProps {
  segment: EditableSegment
  availableTiers: string[]
  onStartChange: (time: number) => void
  onEndChange: (time: number) => void
  onLabelChange: (label: string) => void
  onTierChange: (tier: string) => void
}

// =========================================================================
// MetricsPanel
// =========================================================================
export interface MetricsPanelProps {
  metrics: SegmentationMetrics | null
  isLoading: boolean
  onRefresh: () => void
  expanded: boolean
  onToggleExpanded: () => void
  className?: string
}

export interface MetricCardProps {
  label: string
  value: number
  format: 'percent' | 'decimal'
  trend?: 'up' | 'down' | 'neutral'
  description?: string
}

// =========================================================================
// ExportPanel
// =========================================================================
export interface ExportPanelProps {
  isOpen: boolean
  onClose: () => void
  segments: EditableSegment[]
  videoPath?: string
  defaultFilename: string
  onExport: (config: ExportConfig) => Promise<void>
  isExporting: boolean
}

export interface ExportConfig {
  format: 'elan' | 'json' | 'csv'
  outputPath: string
  includeTiers: string[]
  includeConfidence: boolean
  source: 'ground_truth' | 'prediction' | 'merged'
}
```

---

## 4. State Management

### 4.1 New Zustand Store: `useSegmenterStore.ts`

```typescript
import { create } from 'zustand'
import { v4 as uuidv4 } from 'uuid'
import type { EditableSegment, SegmenterSession, SegmentationMetrics, SegmentEdit } from '@/types'

interface SegmenterState {
  // Session
  session: SegmenterSession | null
  initSession: (videoPath: string) => void
  clearSession: () => void

  // Segment Loading
  setGroundTruthSegments: (segments: EditableSegment[]) => void
  setPredictionSegments: (segments: EditableSegment[]) => void

  // Playback
  currentTime: number
  setCurrentTime: (time: number) => void
  duration: number
  setDuration: (duration: number) => void
  isPlaying: boolean
  setIsPlaying: (playing: boolean) => void
  playbackSpeed: number
  setPlaybackSpeed: (speed: number) => void

  // Selection
  selectedSegmentId: string | null
  selectSegment: (id: string | null) => void
  selectedSource: 'ground_truth' | 'prediction' | null
  setSelectedSource: (source: 'ground_truth' | 'prediction' | null) => void

  // Editing
  editHistory: SegmentEdit[]
  canUndo: boolean
  canRedo: boolean
  updateSegment: (segment: EditableSegment) => void
  createSegment: (start: number, end: number, source: 'ground_truth' | 'prediction', tier?: string) => void
  deleteSegment: (id: string) => void
  splitSegment: (id: string, splitTime: number) => void
  mergeSegments: (ids: string[]) => void
  undo: () => void
  redo: () => void

  // Comparison
  showComparison: boolean
  toggleComparison: () => void
  toleranceSec: number
  setToleranceSec: (tolerance: number) => void

  // Metrics
  metrics: SegmentationMetrics | null
  setMetrics: (metrics: SegmentationMetrics | null) => void

  // View
  zoom: number
  setZoom: (zoom: number) => void
  metricsExpanded: boolean
  toggleMetricsExpanded: () => void
  editableSource: 'ground_truth' | 'prediction' | 'both'
  setEditableSource: (source: 'ground_truth' | 'prediction' | 'both') => void

  // Export
  isExportPanelOpen: boolean
  openExportPanel: () => void
  closeExportPanel: () => void
}

export const useSegmenterStore = create<SegmenterState>()((set, get) => ({
  // Session
  session: null,
  initSession: (videoPath) => set({
    session: {
      videoPath,
      groundTruthSegments: [],
      predictionSegments: [],
      hasUnsavedChanges: false,
    },
    currentTime: 0,
    selectedSegmentId: null,
    metrics: null,
    editHistory: [],
  }),
  clearSession: () => set({
    session: null,
    currentTime: 0,
    selectedSegmentId: null,
    metrics: null,
    editHistory: [],
  }),

  // Segment Loading
  setGroundTruthSegments: (segments) => set((state) => ({
    session: state.session ? {
      ...state.session,
      groundTruthSegments: segments.map(s => ({ ...s, source: 'ground_truth' as const })),
    } : null,
  })),
  setPredictionSegments: (segments) => set((state) => ({
    session: state.session ? {
      ...state.session,
      predictionSegments: segments.map(s => ({ ...s, source: 'prediction' as const })),
    } : null,
  })),

  // Playback
  currentTime: 0,
  setCurrentTime: (time) => set({ currentTime: time }),
  duration: 0,
  setDuration: (duration) => set({ duration }),
  isPlaying: false,
  setIsPlaying: (playing) => set({ isPlaying: playing }),
  playbackSpeed: 1,
  setPlaybackSpeed: (speed) => set({ playbackSpeed: speed }),

  // Selection
  selectedSegmentId: null,
  selectSegment: (id) => set({ selectedSegmentId: id }),
  selectedSource: null,
  setSelectedSource: (source) => set({ selectedSource: source }),

  // Editing (with undo/redo support)
  editHistory: [],
  canUndo: false,
  canRedo: false,

  updateSegment: (segment) => set((state) => {
    if (!state.session) return state

    const source = segment.source
    const segments = source === 'ground_truth'
      ? state.session.groundTruthSegments
      : state.session.predictionSegments

    const index = segments.findIndex(s => s.id === segment.id)
    if (index === -1) return state

    const newSegments = [...segments]
    newSegments[index] = { ...segment, modified: true }

    return {
      session: {
        ...state.session,
        [source === 'ground_truth' ? 'groundTruthSegments' : 'predictionSegments']: newSegments,
        hasUnsavedChanges: true,
      },
      editHistory: [...state.editHistory, {
        type: 'modify',
        timestamp: Date.now(),
        segmentIds: [segment.id],
        previousState: [segments[index]],
        newState: [newSegments[index]],
      }],
      canUndo: true,
    }
  }),

  createSegment: (start, end, source, tier = 'default') => set((state) => {
    if (!state.session) return state

    const newSegment: EditableSegment = {
      id: uuidv4(),
      start,
      end,
      tier,
      source,
      modified: false,
    }

    const key = source === 'ground_truth' ? 'groundTruthSegments' : 'predictionSegments'
    const segments = [...state.session[key], newSegment].sort((a, b) => a.start - b.start)

    return {
      session: {
        ...state.session,
        [key]: segments,
        hasUnsavedChanges: true,
      },
      selectedSegmentId: newSegment.id,
      editHistory: [...state.editHistory, {
        type: 'create',
        timestamp: Date.now(),
        segmentIds: [newSegment.id],
        newState: [newSegment],
      }],
      canUndo: true,
    }
  }),

  deleteSegment: (id) => set((state) => {
    if (!state.session) return state

    let deleted: EditableSegment | undefined
    let source: 'ground_truth' | 'prediction' = 'ground_truth'

    const gtFiltered = state.session.groundTruthSegments.filter(s => {
      if (s.id === id) { deleted = s; return false }
      return true
    })

    if (!deleted) {
      source = 'prediction'
      const predFiltered = state.session.predictionSegments.filter(s => {
        if (s.id === id) { deleted = s; return false }
        return true
      })
      if (deleted) {
        return {
          session: {
            ...state.session,
            predictionSegments: predFiltered,
            hasUnsavedChanges: true,
          },
          selectedSegmentId: state.selectedSegmentId === id ? null : state.selectedSegmentId,
          editHistory: [...state.editHistory, {
            type: 'delete',
            timestamp: Date.now(),
            segmentIds: [id],
            previousState: [deleted],
          }],
          canUndo: true,
        }
      }
    } else {
      return {
        session: {
          ...state.session,
          groundTruthSegments: gtFiltered,
          hasUnsavedChanges: true,
        },
        selectedSegmentId: state.selectedSegmentId === id ? null : state.selectedSegmentId,
        editHistory: [...state.editHistory, {
          type: 'delete',
          timestamp: Date.now(),
          segmentIds: [id],
          previousState: [deleted],
        }],
        canUndo: true,
      }
    }

    return state
  }),

  splitSegment: (id, splitTime) => set((state) => {
    if (!state.session) return state

    // Find segment in either source
    let segment = state.session.groundTruthSegments.find(s => s.id === id)
    let source: 'ground_truth' | 'prediction' = 'ground_truth'
    if (!segment) {
      segment = state.session.predictionSegments.find(s => s.id === id)
      source = 'prediction'
    }
    if (!segment || splitTime <= segment.start || splitTime >= segment.end) return state

    const seg1: EditableSegment = { ...segment, end: splitTime, modified: true }
    const seg2: EditableSegment = { ...segment, id: uuidv4(), start: splitTime, modified: true }

    const key = source === 'ground_truth' ? 'groundTruthSegments' : 'predictionSegments'
    const segments = state.session[key]
      .filter(s => s.id !== id)
      .concat([seg1, seg2])
      .sort((a, b) => a.start - b.start)

    return {
      session: {
        ...state.session,
        [key]: segments,
        hasUnsavedChanges: true,
      },
      editHistory: [...state.editHistory, {
        type: 'split',
        timestamp: Date.now(),
        segmentIds: [segment.id, seg1.id, seg2.id],
        previousState: [segment],
        newState: [seg1, seg2],
      }],
      canUndo: true,
    }
  }),

  mergeSegments: (ids) => set((state) => {
    if (!state.session || ids.length < 2) return state

    // Find all segments (must be from same source)
    const gtSegs = state.session.groundTruthSegments.filter(s => ids.includes(s.id))
    const predSegs = state.session.predictionSegments.filter(s => ids.includes(s.id))

    let segments: EditableSegment[]
    let source: 'ground_truth' | 'prediction'

    if (gtSegs.length === ids.length) {
      segments = gtSegs
      source = 'ground_truth'
    } else if (predSegs.length === ids.length) {
      segments = predSegs
      source = 'prediction'
    } else {
      return state // Can't merge across sources
    }

    segments.sort((a, b) => a.start - b.start)
    const merged: EditableSegment = {
      id: uuidv4(),
      start: segments[0].start,
      end: segments[segments.length - 1].end,
      label: segments[0].label,
      tier: segments[0].tier,
      source,
      modified: true,
    }

    const key = source === 'ground_truth' ? 'groundTruthSegments' : 'predictionSegments'
    const newSegments = state.session[key]
      .filter(s => !ids.includes(s.id))
      .concat([merged])
      .sort((a, b) => a.start - b.start)

    return {
      session: {
        ...state.session,
        [key]: newSegments,
        hasUnsavedChanges: true,
      },
      selectedSegmentId: merged.id,
      editHistory: [...state.editHistory, {
        type: 'merge',
        timestamp: Date.now(),
        segmentIds: [...ids, merged.id],
        previousState: segments,
        newState: [merged],
      }],
      canUndo: true,
    }
  }),

  undo: () => set((state) => {
    // TODO: Implement undo from editHistory
    return state
  }),

  redo: () => set((state) => {
    // TODO: Implement redo
    return state
  }),

  // Comparison
  showComparison: true,
  toggleComparison: () => set((state) => ({ showComparison: !state.showComparison })),
  toleranceSec: 0.1,
  setToleranceSec: (tolerance) => set({ toleranceSec: tolerance }),

  // Metrics
  metrics: null,
  setMetrics: (metrics) => set({ metrics }),

  // View
  zoom: 1,
  setZoom: (zoom) => set({ zoom: Math.max(0.5, Math.min(4, zoom)) }),
  metricsExpanded: false,
  toggleMetricsExpanded: () => set((state) => ({ metricsExpanded: !state.metricsExpanded })),
  editableSource: 'prediction',
  setEditableSource: (source) => set({ editableSource: source }),

  // Export
  isExportPanelOpen: false,
  openExportPanel: () => set({ isExportPanelOpen: true }),
  closeExportPanel: () => set({ isExportPanelOpen: false }),
}))
```

### 4.2 State Flow Diagram

```
                              +-----------------+
                              |  SegmenterStore |
                              +-----------------+
                                      |
        +-----------------------------+-----------------------------+
        |                             |                             |
        v                             v                             v
+----------------+          +------------------+          +------------------+
|SegmenterToolbar|          |  VideoSyncPanel  |          | DualTimelineView |
|----------------|          |------------------|          |------------------|
| - Load files   |          | - currentTime    |--------->| - segments       |
| - Evaluate     |          | - isPlaying      |          | - zoom           |
| - Export       |          | - playbackSpeed  |<---------| - selection      |
+----------------+          +------------------+          +------------------+
        |                             ^                             |
        |                             |                             |
        v                             |                             v
+----------------+          +-----------------+          +------------------+
|   MetricsPanel |          |   useSegments   |          |SegmentProperties |
|----------------|          |    (hook)       |          |------------------|
| - metrics      |          +-----------------+          | - selectedSegment|
| - per-tier     |                                       | - edit actions   |
+----------------+                                       +------------------+
```

---

## 5. Reusability Analysis

### 5.1 Existing Components to Reuse

| Component | Location | Reuse Strategy |
|-----------|----------|----------------|
| `VideoPlayer` | `/components/VideoPlayer.tsx` | **Direct reuse** - wrap with sync controls |
| `Timeline` | `/components/Timeline.tsx` | **Extend** - add edit handles, drag-to-create |
| `MultiTierTimeline` | `/components/MultiTierTimeline.tsx` | **Extract internals** - reuse tier track rendering |
| `Button`, `Card`, `Input`, `Tooltip` | `/components/ui/` | **Direct reuse** |
| `PoseViewer2D` | `/components/PoseViewer2D.tsx` | **Direct reuse** - optional overlay |

### 5.2 New Components to Build

| Component | Priority | Complexity | Notes |
|-----------|----------|------------|-------|
| `SegmenterPage` | P0 | Medium | Page layout, store integration |
| `SegmenterToolbar` | P0 | Low | File loaders, action buttons |
| `DualTimelineView` | P0 | High | Core feature - dual tracks with sync |
| `TimelineTrack` | P0 | Medium | Extract from MultiTierTimeline, add editing |
| `SegmentHandle` | P0 | Medium | Draggable resize handles |
| `SegmentPropertiesPanel` | P1 | Low | Form inputs for segment editing |
| `MetricsPanel` | P1 | Low | Display evaluation results |
| `ExportPanel` | P2 | Low | Modal for export configuration |
| `ComparisonOverlay` | P2 | Medium | Visual IoU comparison on timeline |

### 5.3 Shared Hooks

```typescript
// New hooks for Segmenter
export function useSegmentDrag(
  segment: EditableSegment,
  duration: number,
  onUpdate: (segment: EditableSegment) => void
): {
  isDragging: boolean
  handleStart: 'start' | 'end' | 'body' | null
  startDrag: (handle: 'start' | 'end' | 'body', e: React.MouseEvent) => void
}

export function useTimelineZoom(
  containerRef: React.RefObject<HTMLDivElement>,
  initialZoom: number
): {
  zoom: number
  setZoom: (z: number) => void
  handleWheel: (e: WheelEvent) => void
  panOffset: number
  setPanOffset: (offset: number) => void
}

export function useKeyboardShortcuts(shortcuts: Record<string, () => void>): void

// Existing hooks to leverage
export { useSegments } from '@/hooks/useSegments'
export { useEventListener } from '@/hooks/useEventListener'
```

---

## 6. API Integration

### 6.1 Required API Endpoints (existing)

```typescript
// Segments
api.loadSegments(path: string): Promise<SegmentsResponse>
api.evaluateSegments(predictions, references, tolerance): Promise<SegmentationMetrics>
api.exportSegments(segments, outputPath, videoPath): Promise<{ status, path }>

// Video
api.getVideoStreamUrl(path: string): string
api.getVideoInfo(path: string): Promise<VideoInfo>

// Poses (optional)
api.getPoseFrame(path: string, frame: number): Promise<PoseFrame>
```

### 6.2 New TanStack Query Hooks

```typescript
// /hooks/useSegmenterQueries.ts

export function useEvaluateSegments() {
  return useMutation({
    mutationFn: ({
      predictions,
      references,
      toleranceSec,
    }: {
      predictions: EditableSegment[]
      references: EditableSegment[]
      toleranceSec: number
    }) => api.evaluateSegments(
      // Convert to paths or inline data based on API
    ),
    onSuccess: (data) => {
      useSegmenterStore.getState().setMetrics(data)
    },
  })
}

export function useExportSegments() {
  return useMutation({
    mutationFn: (config: ExportConfig) => api.exportSegments(
      useSegmenterStore.getState().session?.predictionSegments || [],
      config.outputPath,
      useSegmenterStore.getState().session?.videoPath
    ),
  })
}
```

---

## 7. Keyboard Shortcuts

| Shortcut | Action |
|----------|--------|
| `Space` | Play/Pause |
| `J` / `K` | Previous/Next frame |
| `[` / `]` | Previous/Next segment |
| `Ctrl+Z` | Undo |
| `Ctrl+Shift+Z` | Redo |
| `Delete` | Delete selected segment |
| `S` | Split segment at playhead |
| `M` | Merge selected segments |
| `N` | Create new segment at playhead |
| `G` | Toggle ground truth editable |
| `P` | Toggle prediction editable |
| `C` | Toggle comparison overlay |
| `Ctrl+E` | Open export panel |
| `+` / `-` | Zoom in/out timeline |

---

## 8. File Structure

```
frontend/src/
├── pages/
│   └── Segmenter.tsx                    # Main page component
│
├── components/
│   └── segmenter/
│       ├── SegmenterToolbar.tsx
│       ├── VideoSyncPanel.tsx
│       ├── DualTimelineView.tsx
│       ├── TimelineTrack.tsx
│       ├── SegmentHandle.tsx
│       ├── SegmentPropertiesPanel.tsx
│       ├── MetricsPanel.tsx
│       ├── ExportPanel.tsx
│       └── ComparisonOverlay.tsx
│
├── stores/
│   └── useSegmenterStore.ts
│
├── hooks/
│   ├── useSegmentDrag.ts
│   ├── useTimelineZoom.ts
│   └── useSegmenterQueries.ts
│
└── types/
    └── index.ts                         # Add EditableSegment, SegmenterSession, etc.
```

---

## 9. Styling Guidelines

- Follow existing technical/brutalist design language
- Use monospace fonts for time displays and metrics
- Color-code sources: Ground truth = blue palette, Prediction = orange palette
- Highlight IoU comparison with gradient (green = high, red = low)
- Use existing Card variant="technical" for panels
- Maintain consistent spacing with existing pages (gap-3, p-4, etc.)

---

## 10. Implementation Order

### Phase 1: Core Functionality (P0)
1. Create `useSegmenterStore.ts`
2. Build `SegmenterPage` layout
3. Implement `VideoSyncPanel` (reuse VideoPlayer)
4. Build `DualTimelineView` with basic segment display
5. Add `SegmenterToolbar` with load/evaluate actions

### Phase 2: Editing (P1)
6. Add `SegmentHandle` drag interactions
7. Implement `SegmentPropertiesPanel`
8. Add create/delete/split/merge operations
9. Build `MetricsPanel`

### Phase 3: Polish (P2)
10. Add `ComparisonOverlay` visual
11. Implement undo/redo
12. Build `ExportPanel`
13. Add keyboard shortcuts
14. Performance optimization (virtualization for large segment lists)

---

## 11. Testing Strategy

### Unit Tests
- Store actions (create, update, delete, merge, split)
- IoU calculation logic
- Segment time overlap detection

### Integration Tests
- Load ground truth and predictions from files
- Evaluate and display metrics
- Export workflow

### E2E Tests
- Full workflow: Load video -> Load segments -> Edit -> Evaluate -> Export

---

## 12. Performance Considerations

- **Virtualization**: For videos with 1000+ segments, virtualize timeline rendering
- **Debounced updates**: Debounce segment drag updates (16ms for 60fps)
- **Memoization**: Memoize segment grouping and IoU calculations
- **Lazy loading**: Only load pose data when overlay is enabled
- **Canvas rendering**: Consider canvas-based timeline for very large datasets

---

## 13. Accessibility

- All interactive elements have keyboard focus
- ARIA labels for timeline segments
- Screen reader announcements for segment selection changes
- High contrast mode support via existing theme system
- Time inputs accept keyboard entry with validation

---

*Document Version: 1.0*
*Last Updated: 2026-02-02*
