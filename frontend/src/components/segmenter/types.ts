import type { Segment } from '@/types'

/**
 * Extended segment type with unique ID for editing operations
 */
export interface EditableSegmentData extends Segment {
  /** Unique identifier for this segment instance */
  id: string
  /** Whether this segment has unsaved changes */
  isDirty?: boolean
}

/**
 * Action types for undo/redo history
 */
export type SegmentEditAction =
  | { type: 'UPDATE_BOUNDARY'; segmentId: string; field: 'start' | 'end'; oldValue: number; newValue: number }
  | { type: 'DELETE_SEGMENTS'; segments: EditableSegmentData[] }
  | { type: 'MERGE_SEGMENTS'; segments: EditableSegmentData[]; merged: EditableSegmentData }
  | { type: 'SPLIT_SEGMENT'; original: EditableSegmentData; parts: [EditableSegmentData, EditableSegmentData] }
  | { type: 'ADD_SEGMENT'; segment: EditableSegmentData }
  | { type: 'UPDATE_LABEL'; segmentId: string; oldLabel: string; newLabel: string }

/**
 * Undo/redo history entry
 */
export interface HistoryEntry {
  action: SegmentEditAction
  timestamp: number
}

/**
 * Drag state for segment boundary editing
 */
export interface DragState {
  segmentId: string
  edge: 'start' | 'end'
  initialValue: number
  initialMouseX: number
}

/**
 * Selection state for segments
 */
export interface SelectionState {
  selectedIds: Set<string>
  lastSelectedId: string | null
}

/**
 * Merge validation error types
 */
export type MergeValidationError =
  | { type: 'not_adjacent'; segmentIds: string[] }
  | { type: 'different_tiers'; tiers: string[] }
  | { type: 'insufficient_selection' }
  | null

/**
 * Boundary constraint info for drag operations
 */
export interface BoundaryConstraints {
  minStart: number
  maxEnd: number
  previousSegmentEnd: number | null
  nextSegmentStart: number | null
  /** Distance to boundary limit (for visual warning) */
  distanceToLimit: number | null
  /** Whether currently at the boundary limit */
  atLimit: boolean
}

/**
 * Tier color configuration for customizable tier styling.
 * Can be passed to components to override default tier colors.
 */
export interface TierColorConfig {
  bg: string
  text: string
  label: string
}

/**
 * Props for EditableSegment component
 */
export interface EditableSegmentProps {
  segment: EditableSegmentData
  duration: number
  isSelected: boolean
  isMultiSelected: boolean
  tierColor: string
  onSelect: (id: string, addToSelection: boolean, rangeSelect: boolean) => void
  onBoundaryChange: (id: string, edge: 'start' | 'end', newValue: number) => void
  onBoundaryChangeStart: (id: string, edge: 'start' | 'end') => void
  onBoundaryChangeEnd: () => void
  showLabel?: boolean
  minSegmentWidth?: number
  /** Whether this segment has a merge validation error */
  hasMergeError?: boolean
  /** Boundary constraints for overlap prevention */
  boundaryConstraints?: BoundaryConstraints
}

/**
 * Props for SegmentEditor component
 */
export interface SegmentEditorProps {
  segments: EditableSegmentData[]
  duration: number
  currentTime: number
  onSeek: (time: number) => void
  onSegmentsChange: (segments: EditableSegmentData[]) => void
  onSelectionChange?: (selectedIds: string[]) => void
  readOnly?: boolean
  showLabels?: boolean
  className?: string
  /** Optional: Play/pause callback for Space key */
  onPlayPause?: () => void
  /** Optional: Whether media is currently playing (for UI feedback) */
  isPlaying?: boolean
  /** Small seek step in seconds (default: 0.1 for arrow keys) */
  seekStepSmall?: number
  /** Large seek step in seconds (default: 5 for Shift+arrow keys) */
  seekStepLarge?: number
  /** Whether to show keyboard shortcuts help button */
  showShortcutsHelp?: boolean
  /** Custom tier colors (overrides DEFAULT_TIER_COLORS) */
  tierColors?: Record<string, TierColorConfig>
  /** Whether to confirm before deleting segments */
  confirmDelete?: boolean
  /** Whether segments are currently loading */
  isLoading?: boolean
}

/**
 * Keyboard shortcut configuration
 */
export interface ShortcutConfig {
  delete: string[]
  merge: string[]
  split: string[]
  selectAll: string[]
  undo: string[]
  redo: string[]
}

export const DEFAULT_SHORTCUTS: ShortcutConfig = {
  delete: ['Delete', 'Backspace'],
  merge: ['m', 'M'],
  split: ['s', 'S'],
  selectAll: ['a', 'A'], // with Ctrl/Cmd
  undo: ['z', 'Z'], // with Ctrl/Cmd
  redo: ['y', 'Y', 'Z'], // Y or Shift+Ctrl+Z
}
