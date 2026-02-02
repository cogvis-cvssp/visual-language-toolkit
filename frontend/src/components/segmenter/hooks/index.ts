/**
 * Segmenter hooks index
 */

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
} from './useVirtualSegments'

export {
  useKeyboardShortcuts,
  EXTENDED_SHORTCUTS,
  SHORTCUT_HELP,
  getShortcutDescription,
  type SegmentShortcutActions,
  type UseKeyboardShortcutsOptions,
  type ExtendedShortcutConfig,
} from './useKeyboardShortcuts'
