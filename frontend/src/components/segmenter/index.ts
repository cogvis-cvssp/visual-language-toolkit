// Segmenter components for the Segmentation Tool
export {
  DualTimeline,
  type DualTimelineProps,
  type DualTimelineHandle,
  type DualTimelineSegment,
  type SegmentSource,
  type TierConfig,
  type TimeRange,
  type AlignmentMarker,
} from './DualTimeline'

export { ExportDialog, type ExportDialogProps } from './ExportDialog'

export { TierSelector, type TierSelectorProps } from './TierSelector'

export {
  WorkspaceVideoSelector,
  type WorkspaceVideoSelectorProps,
} from './WorkspaceVideoSelector'

// Segment Editing Components
export { EditableSegment } from './EditableSegment'
export { SegmentEditor } from './SegmentEditor'

// Confirmation Dialog for destructive actions
export { ConfirmDialog, type ConfirmDialogProps } from './ConfirmDialog'

// Skeleton Loading State
export { TimelineSkeleton } from './TimelineSkeleton'

// Constants
export {
  ADJACENCY_TOLERANCE_SEC,
  MIN_SEGMENT_DURATION_SEC,
  DEFAULT_NEW_SEGMENT_DURATION_SEC,
  MAX_HISTORY_SIZE,
  MIN_SEGMENT_LABEL_WIDTH_PX,
  MIN_SEGMENT_WIDTH_PERCENT,
  DEFAULT_TIER_COLORS,
  getTierStyle,
  DEFAULT_KEYBOARD_SHORTCUTS,
} from './constants'

// Segment Editor Hook
export {
  useSegmentEditor,
  generateSegmentId,
  toEditableSegments,
  toSegments,
  areAdjacent,
  sortByTime,
} from './useSegmentEditor'

// Segment Editor Types
export type {
  EditableSegmentData,
  SegmentEditAction,
  HistoryEntry,
  DragState,
  SelectionState,
  EditableSegmentProps,
  SegmentEditorProps,
  ShortcutConfig,
} from './types'

export { DEFAULT_SHORTCUTS } from './types'

// ============================================================================
// Performance Optimization Utilities & Hooks
// ============================================================================

// Performance utilities
export {
  // Virtual scrolling
  calculateVirtualScroll,
  type VirtualScrollConfig,
  type VirtualScrollResult,
  // Viewport culling
  getVisibleSegments,
  sortSegmentsByTime,
  type SegmentVisibilityConfig,
  // Segment aggregation
  aggregateSegments,
  type AggregatedSegment,
  // Debouncing & throttling
  debounce,
  throttle,
  rafThrottle,
  // Performance measurement
  PerformanceMeasurer,
  type PerformanceMetrics,
  // Canvas rendering
  setupHighDPICanvas,
  segmentsToCanvasRects,
  renderSegmentsToCanvas,
  type CanvasRenderConfig,
  type CanvasSegmentRect,
  // Benchmarking
  generateTestSegments,
  runBenchmark,
  // React optimization helpers
  areSegmentsEqual,
  getSegmentKey,
  chunkSegments,
} from './utils/performance'

// Performance hooks
export {
  useVisibleSegments,
  useVirtualScroll,
  useAggregatedSegments,
  useDebouncedView,
  usePerformanceMonitor,
  type UseVisibleSegmentsOptions,
  type UseVisibleSegmentsResult,
  type UseVirtualScrollOptions,
  type UseVirtualScrollResult,
  type UseAggregatedSegmentsOptions,
  type UseAggregatedSegmentsResult,
  type UseDebouncedViewOptions,
  type UseDebouncedViewResult,
  type UsePerformanceMonitorResult,
} from './hooks'

// Keyboard shortcuts hook
export {
  useKeyboardShortcuts,
  EXTENDED_SHORTCUTS,
  SHORTCUT_HELP,
  getShortcutDescription,
  type SegmentShortcutActions,
  type UseKeyboardShortcutsOptions,
  type ExtendedShortcutConfig,
} from './hooks'

// Extracted from Studio.tsx
export { MetricsPanel } from './MetricsPanel'
export { SegmentProperties } from './SegmentProperties'
