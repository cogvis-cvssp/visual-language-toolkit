/**
 * Store exports
 *
 * - useAppStore: Unified app state (theme, sidebar, notifications, data source, extraction, viewer, analysis)
 * - useSegmenterStore: Segmentation tool state with undo/redo support
 */

export {
  useSegmenterStore,
  useGroundTruthSegments,
  usePredictedSegments,
  useSegmenterViewState,
  useSegmenterSelection,
  useSegmenterEditState,
  useSegmenterHistory,
  useSegmenterPersistence,
  useSegmenterAutoSave,
} from './useSegmenterStore'
export type {
  SegmenterSegment,
  HistoryEntry,
  HistoryActionType,
  SegmenterEditMode,
  EditTarget,
  ViewState,
  SelectionState,
  ClipboardState,
} from './useSegmenterStore'

// Main app store
export { useAppStore } from './appStore'

// Workspace store
export { useWorkspaceStore } from './workspaceStore'
