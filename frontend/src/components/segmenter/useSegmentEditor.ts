import { useCallback, useReducer, useRef, useEffect } from 'react'
import type { Segment } from '@/types'
import type {
  EditableSegmentData,
  SegmentEditAction,
  HistoryEntry,
  SelectionState,
  MergeValidationError,
  BoundaryConstraints,
} from './types'

// ============================================================================
// Constants (imported from centralized constants file)
// ============================================================================

import {
  ADJACENCY_TOLERANCE_SEC,
  MIN_SEGMENT_DURATION_SEC,
  MAX_HISTORY_SIZE as IMPORTED_MAX_HISTORY_SIZE,
} from './constants'

/** Snap threshold in seconds - segments within this distance will snap to neighbor boundary */
const SNAP_THRESHOLD = MIN_SEGMENT_DURATION_SEC // Use centralized constant

/** Minimum segment duration in seconds */
const MIN_SEGMENT_DURATION = MIN_SEGMENT_DURATION_SEC // Use centralized constant

// ============================================================================
// Utility Functions
// ============================================================================

/**
 * Generate a unique ID for a segment using UUID for guaranteed uniqueness.
 * Falls back to timestamp + random string for environments without crypto.randomUUID().
 */
export function generateSegmentId(): string {
  // Use crypto.randomUUID() if available (modern browsers)
  if (typeof crypto !== 'undefined' && typeof crypto.randomUUID === 'function') {
    return `seg_${crypto.randomUUID()}`
  }
  // Fallback for older environments: timestamp + random string
  return `seg_${Date.now()}_${Math.random().toString(36).substring(2, 11)}`
}

/**
 * Convert regular segments to editable segments with IDs
 */
export function toEditableSegments(segments: Segment[]): EditableSegmentData[] {
  return segments.map((seg) => ({
    ...seg,
    id: generateSegmentId(),
    isDirty: false,
  }))
}

/**
 * Convert editable segments back to regular segments
 */
export function toSegments(editableSegments: EditableSegmentData[]): Segment[] {
  return editableSegments.map(({ id, isDirty, ...seg }) => seg)
}

/**
 * Check if two segments are adjacent (within tolerance)
 */
export function areAdjacent(
  a: EditableSegmentData,
  b: EditableSegmentData,
  tolerance = ADJACENCY_TOLERANCE_SEC
): boolean {
  if (a.tier !== b.tier) return false
  return Math.abs(a.end - b.start) <= tolerance || Math.abs(b.end - a.start) <= tolerance
}

/**
 * Sort segments by start time
 */
export function sortByTime(segments: EditableSegmentData[]): EditableSegmentData[] {
  return [...segments].sort((a, b) => a.start - b.start || a.end - b.end)
}

/**
 * Find adjacent segments on the same tier for boundary constraints
 */
export function findAdjacentSegments(
  segment: EditableSegmentData,
  allSegments: EditableSegmentData[]
): { previous: EditableSegmentData | null; next: EditableSegmentData | null } {
  // Filter to same tier and sort by start time
  const sameTierSegments = sortByTime(
    allSegments.filter((s) => s.tier === segment.tier && s.id !== segment.id)
  )

  let previous: EditableSegmentData | null = null
  let next: EditableSegmentData | null = null

  for (const s of sameTierSegments) {
    // Previous segment: ends before or at our start
    if (s.end <= segment.start) {
      // Keep the closest one (last one before us)
      if (!previous || s.end > previous.end) {
        previous = s
      }
    }
    // Next segment: starts at or after our end
    if (s.start >= segment.end) {
      // Keep the closest one (first one after us)
      if (!next || s.start < next.start) {
        next = s
      }
    }
  }

  return { previous, next }
}

/**
 * Calculate boundary constraints for a segment
 */
export function getBoundaryConstraints(
  segment: EditableSegmentData,
  allSegments: EditableSegmentData[],
  edge: 'start' | 'end',
  duration: number
): BoundaryConstraints {
  const { previous, next } = findAdjacentSegments(segment, allSegments)

  const minStart = previous ? previous.end : 0
  const maxEnd = next ? next.start : duration

  const constraints: BoundaryConstraints = {
    minStart,
    maxEnd,
    previousSegmentEnd: previous?.end ?? null,
    nextSegmentStart: next?.start ?? null,
    distanceToLimit: null,
    atLimit: false,
  }

  // Calculate distance to limit for visual warning
  if (edge === 'start' && previous) {
    constraints.distanceToLimit = segment.start - previous.end
    constraints.atLimit = constraints.distanceToLimit <= SNAP_THRESHOLD
  } else if (edge === 'end' && next) {
    constraints.distanceToLimit = next.start - segment.end
    constraints.atLimit = constraints.distanceToLimit <= SNAP_THRESHOLD
  }

  return constraints
}

/**
 * Apply boundary constraints to a value, with snap-to-neighbor behavior
 */
export function constrainBoundary(
  value: number,
  edge: 'start' | 'end',
  segment: EditableSegmentData,
  constraints: BoundaryConstraints
): number {
  let constrained = value

  if (edge === 'start') {
    // Constrain: can't go before previous segment's end
    constrained = Math.max(constraints.minStart, constrained)
    // Constrain: can't exceed our own end - minimum duration
    constrained = Math.min(segment.end - MIN_SEGMENT_DURATION, constrained)
    // Snap to neighbor boundary when within threshold
    if (constraints.previousSegmentEnd !== null &&
        Math.abs(constrained - constraints.previousSegmentEnd) <= SNAP_THRESHOLD) {
      constrained = constraints.previousSegmentEnd
    }
  } else {
    // Constrain: can't go after next segment's start
    constrained = Math.min(constraints.maxEnd, constrained)
    // Constrain: can't go below our own start + minimum duration
    constrained = Math.max(segment.start + MIN_SEGMENT_DURATION, constrained)
    // Snap to neighbor boundary when within threshold
    if (constraints.nextSegmentStart !== null &&
        Math.abs(constrained - constraints.nextSegmentStart) <= SNAP_THRESHOLD) {
      constrained = constraints.nextSegmentStart
    }
  }

  return constrained
}

// ============================================================================
// State Types
// ============================================================================

interface EditorState {
  segments: EditableSegmentData[]
  selection: SelectionState
  history: HistoryEntry[]
  historyIndex: number
  isDragging: boolean
  /** Current merge validation error (for user feedback) */
  mergeError: MergeValidationError
  /** Segment IDs that failed merge validation (for visual highlighting) */
  mergeErrorSegmentIds: Set<string>
  /** Active boundary constraints during drag */
  activeBoundaryConstraints: BoundaryConstraints | null
}

type EditorAction =
  | { type: 'SET_SEGMENTS'; segments: EditableSegmentData[] }
  | { type: 'SELECT'; id: string; addToSelection: boolean; rangeSelect: boolean }
  | { type: 'SELECT_ALL' }
  | { type: 'DESELECT_ALL' }
  | { type: 'UPDATE_BOUNDARY'; id: string; edge: 'start' | 'end'; value: number; commit: boolean; duration: number }
  | { type: 'DELETE_SELECTED' }
  | { type: 'MERGE_SELECTED' }
  | { type: 'SPLIT_AT'; segmentId: string; time: number }
  | { type: 'UPDATE_LABEL'; id: string; label: string }
  | { type: 'ADD_SEGMENT'; segment: EditableSegmentData }
  | { type: 'UNDO' }
  | { type: 'REDO' }
  | { type: 'SET_DRAGGING'; isDragging: boolean }
  | { type: 'COMMIT_HISTORY'; action: SegmentEditAction }
  | { type: 'CLEAR_MERGE_ERROR' }
  | { type: 'SET_BOUNDARY_CONSTRAINTS'; constraints: BoundaryConstraints | null }

// Use the imported constant (aliased to avoid naming conflict with local reference)
const MAX_HISTORY_SIZE = IMPORTED_MAX_HISTORY_SIZE

// ============================================================================
// Reducer
// ============================================================================

function editorReducer(state: EditorState, action: EditorAction): EditorState {
  switch (action.type) {
    case 'SET_SEGMENTS':
      return {
        ...state,
        segments: action.segments,
        selection: { selectedIds: new Set(), lastSelectedId: null },
      }

    case 'SELECT': {
      const { id, addToSelection, rangeSelect } = action
      const newSelectedIds = new Set(state.selection.selectedIds)

      if (rangeSelect && state.selection.lastSelectedId) {
        // Range selection: select all segments between last selected and current
        const sortedSegments = sortByTime(state.segments)
        const lastIndex = sortedSegments.findIndex(
          (s) => s.id === state.selection.lastSelectedId
        )
        const currentIndex = sortedSegments.findIndex((s) => s.id === id)

        if (lastIndex !== -1 && currentIndex !== -1) {
          const [start, end] = [
            Math.min(lastIndex, currentIndex),
            Math.max(lastIndex, currentIndex),
          ]
          // Add all segments in range to selection
          for (let i = start; i <= end; i++) {
            newSelectedIds.add(sortedSegments[i].id)
          }
        }
      } else if (addToSelection) {
        // Toggle selection for this segment
        if (newSelectedIds.has(id)) {
          newSelectedIds.delete(id)
        } else {
          newSelectedIds.add(id)
        }
      } else {
        // Single selection: clear and select only this one
        newSelectedIds.clear()
        newSelectedIds.add(id)
      }

      return {
        ...state,
        selection: {
          selectedIds: newSelectedIds,
          lastSelectedId: id,
        },
      }
    }

    case 'SELECT_ALL':
      return {
        ...state,
        selection: {
          selectedIds: new Set(state.segments.map((s) => s.id)),
          lastSelectedId: state.selection.lastSelectedId,
        },
      }

    case 'DESELECT_ALL':
      return {
        ...state,
        selection: { selectedIds: new Set(), lastSelectedId: null },
      }

    case 'UPDATE_BOUNDARY': {
      const { id, edge, value, commit, duration } = action
      const segmentIndex = state.segments.findIndex((s) => s.id === id)
      if (segmentIndex === -1) return state

      const segment = state.segments[segmentIndex]
      const newSegments = [...state.segments]

      // Calculate boundary constraints to prevent overlap
      const constraints = getBoundaryConstraints(segment, state.segments, edge, duration)

      // Apply constraints with snap behavior
      const newValue = constrainBoundary(value, edge, segment, constraints)

      newSegments[segmentIndex] = {
        ...segment,
        [edge]: newValue,
        isDirty: true,
      }

      // Update active boundary constraints for visual feedback
      const updatedConstraints = getBoundaryConstraints(
        newSegments[segmentIndex],
        newSegments,
        edge,
        duration
      )

      if (commit) {
        // Add to history when committing
        const historyAction: SegmentEditAction = {
          type: 'UPDATE_BOUNDARY',
          segmentId: id,
          field: edge,
          oldValue: segment[edge],
          newValue,
        }
        return {
          ...state,
          segments: newSegments,
          activeBoundaryConstraints: null,
          history: [
            ...state.history.slice(0, state.historyIndex + 1),
            { action: historyAction, timestamp: Date.now() },
          ].slice(-MAX_HISTORY_SIZE),
          historyIndex: Math.min(state.historyIndex + 1, MAX_HISTORY_SIZE - 1),
        }
      }

      return {
        ...state,
        segments: newSegments,
        activeBoundaryConstraints: updatedConstraints,
      }
    }

    case 'DELETE_SELECTED': {
      const selectedIds = state.selection.selectedIds
      if (selectedIds.size === 0) return state

      const deletedSegments = state.segments.filter((s) => selectedIds.has(s.id))
      const remainingSegments = state.segments.filter((s) => !selectedIds.has(s.id))

      const historyAction: SegmentEditAction = {
        type: 'DELETE_SEGMENTS',
        segments: deletedSegments,
      }

      return {
        ...state,
        segments: remainingSegments,
        selection: { selectedIds: new Set(), lastSelectedId: null },
        history: [
          ...state.history.slice(0, state.historyIndex + 1),
          { action: historyAction, timestamp: Date.now() },
        ].slice(-MAX_HISTORY_SIZE),
        historyIndex: Math.min(state.historyIndex + 1, MAX_HISTORY_SIZE - 1),
      }
    }

    case 'MERGE_SELECTED': {
      const selectedIds = state.selection.selectedIds
      if (selectedIds.size < 2) {
        return {
          ...state,
          mergeError: { type: 'insufficient_selection' },
          mergeErrorSegmentIds: new Set(selectedIds),
        }
      }

      const selectedSegments = sortByTime(
        state.segments.filter((s) => selectedIds.has(s.id))
      )

      // Check if all selected segments are from the same tier
      const tiers = new Set(selectedSegments.map((s) => s.tier))
      if (tiers.size > 1) {
        return {
          ...state,
          mergeError: { type: 'different_tiers', tiers: Array.from(tiers) },
          mergeErrorSegmentIds: new Set(selectedSegments.map((s) => s.id)),
        }
      }

      // Check if all selected segments are adjacent
      const nonAdjacentIds: string[] = []
      for (let i = 0; i < selectedSegments.length - 1; i++) {
        if (!areAdjacent(selectedSegments[i], selectedSegments[i + 1])) {
          nonAdjacentIds.push(selectedSegments[i].id, selectedSegments[i + 1].id)
        }
      }

      if (nonAdjacentIds.length > 0) {
        return {
          ...state,
          mergeError: { type: 'not_adjacent', segmentIds: nonAdjacentIds },
          mergeErrorSegmentIds: new Set(nonAdjacentIds),
        }
      }

      // Create merged segment
      const merged: EditableSegmentData = {
        id: generateSegmentId(),
        start: Math.min(...selectedSegments.map((s) => s.start)),
        end: Math.max(...selectedSegments.map((s) => s.end)),
        tier: selectedSegments[0].tier,
        label: selectedSegments.map((s) => s.label).filter(Boolean).join(' + '),
        confidence: selectedSegments.reduce(
          (sum, s) => sum + (s.confidence || 0),
          0
        ) / selectedSegments.length,
        isDirty: true,
      }

      const remainingSegments = state.segments.filter((s) => !selectedIds.has(s.id))
      const newSegments = sortByTime([...remainingSegments, merged])

      const historyAction: SegmentEditAction = {
        type: 'MERGE_SEGMENTS',
        segments: selectedSegments,
        merged,
      }

      return {
        ...state,
        segments: newSegments,
        selection: { selectedIds: new Set([merged.id]), lastSelectedId: merged.id },
        mergeError: null,
        mergeErrorSegmentIds: new Set(),
        history: [
          ...state.history.slice(0, state.historyIndex + 1),
          { action: historyAction, timestamp: Date.now() },
        ].slice(-MAX_HISTORY_SIZE),
        historyIndex: Math.min(state.historyIndex + 1, MAX_HISTORY_SIZE - 1),
      }
    }

    case 'SPLIT_AT': {
      const { segmentId, time } = action
      const segmentIndex = state.segments.findIndex((s) => s.id === segmentId)
      if (segmentIndex === -1) return state

      const segment = state.segments[segmentIndex]

      // Validate split position (caller should show user feedback if needed)
      if (time <= segment.start || time >= segment.end) {
        return state
      }

      // Create two new segments
      const part1: EditableSegmentData = {
        ...segment,
        id: generateSegmentId(),
        end: time,
        label: segment.label ? `${segment.label} (1)` : undefined,
        isDirty: true,
      }

      const part2: EditableSegmentData = {
        ...segment,
        id: generateSegmentId(),
        start: time,
        label: segment.label ? `${segment.label} (2)` : undefined,
        isDirty: true,
      }

      const newSegments = [
        ...state.segments.slice(0, segmentIndex),
        part1,
        part2,
        ...state.segments.slice(segmentIndex + 1),
      ]

      const historyAction: SegmentEditAction = {
        type: 'SPLIT_SEGMENT',
        original: segment,
        parts: [part1, part2],
      }

      return {
        ...state,
        segments: sortByTime(newSegments),
        selection: {
          selectedIds: new Set([part1.id, part2.id]),
          lastSelectedId: part2.id,
        },
        history: [
          ...state.history.slice(0, state.historyIndex + 1),
          { action: historyAction, timestamp: Date.now() },
        ].slice(-MAX_HISTORY_SIZE),
        historyIndex: Math.min(state.historyIndex + 1, MAX_HISTORY_SIZE - 1),
      }
    }

    case 'UPDATE_LABEL': {
      const { id, label } = action
      const segmentIndex = state.segments.findIndex((s) => s.id === id)
      if (segmentIndex === -1) return state

      const segment = state.segments[segmentIndex]
      const oldLabel = segment.label || ''

      const newSegments = [...state.segments]
      newSegments[segmentIndex] = {
        ...segment,
        label,
        isDirty: true,
      }

      const historyAction: SegmentEditAction = {
        type: 'UPDATE_LABEL',
        segmentId: id,
        oldLabel,
        newLabel: label,
      }

      return {
        ...state,
        segments: newSegments,
        history: [
          ...state.history.slice(0, state.historyIndex + 1),
          { action: historyAction, timestamp: Date.now() },
        ].slice(-MAX_HISTORY_SIZE),
        historyIndex: Math.min(state.historyIndex + 1, MAX_HISTORY_SIZE - 1),
      }
    }

    case 'ADD_SEGMENT': {
      const newSegments = sortByTime([...state.segments, action.segment])

      const historyAction: SegmentEditAction = {
        type: 'ADD_SEGMENT',
        segment: action.segment,
      }

      return {
        ...state,
        segments: newSegments,
        selection: {
          selectedIds: new Set([action.segment.id]),
          lastSelectedId: action.segment.id,
        },
        history: [
          ...state.history.slice(0, state.historyIndex + 1),
          { action: historyAction, timestamp: Date.now() },
        ].slice(-MAX_HISTORY_SIZE),
        historyIndex: Math.min(state.historyIndex + 1, MAX_HISTORY_SIZE - 1),
      }
    }

    case 'UNDO': {
      if (state.historyIndex < 0) return state

      const entry = state.history[state.historyIndex]
      const action = entry.action

      let newSegments = state.segments

      switch (action.type) {
        case 'UPDATE_BOUNDARY': {
          const idx = newSegments.findIndex((s) => s.id === action.segmentId)
          if (idx !== -1) {
            newSegments = [...newSegments]
            newSegments[idx] = {
              ...newSegments[idx],
              [action.field]: action.oldValue,
            }
          }
          break
        }
        case 'DELETE_SEGMENTS':
          newSegments = sortByTime([...newSegments, ...action.segments])
          break
        case 'MERGE_SEGMENTS':
          newSegments = sortByTime([
            ...newSegments.filter((s) => s.id !== action.merged.id),
            ...action.segments,
          ])
          break
        case 'SPLIT_SEGMENT':
          newSegments = sortByTime([
            ...newSegments.filter(
              (s) => s.id !== action.parts[0].id && s.id !== action.parts[1].id
            ),
            action.original,
          ])
          break
        case 'ADD_SEGMENT':
          newSegments = newSegments.filter((s) => s.id !== action.segment.id)
          break
        case 'UPDATE_LABEL': {
          const idx = newSegments.findIndex((s) => s.id === action.segmentId)
          if (idx !== -1) {
            newSegments = [...newSegments]
            newSegments[idx] = {
              ...newSegments[idx],
              label: action.oldLabel,
            }
          }
          break
        }
      }

      return {
        ...state,
        segments: newSegments,
        historyIndex: state.historyIndex - 1,
      }
    }

    case 'REDO': {
      if (state.historyIndex >= state.history.length - 1) return state

      const entry = state.history[state.historyIndex + 1]
      const action = entry.action

      let newSegments = state.segments

      switch (action.type) {
        case 'UPDATE_BOUNDARY': {
          const idx = newSegments.findIndex((s) => s.id === action.segmentId)
          if (idx !== -1) {
            newSegments = [...newSegments]
            newSegments[idx] = {
              ...newSegments[idx],
              [action.field]: action.newValue,
            }
          }
          break
        }
        case 'DELETE_SEGMENTS':
          newSegments = newSegments.filter(
            (s) => !action.segments.some((del) => del.id === s.id)
          )
          break
        case 'MERGE_SEGMENTS':
          newSegments = sortByTime([
            ...newSegments.filter(
              (s) => !action.segments.some((orig) => orig.id === s.id)
            ),
            action.merged,
          ])
          break
        case 'SPLIT_SEGMENT':
          newSegments = sortByTime([
            ...newSegments.filter((s) => s.id !== action.original.id),
            ...action.parts,
          ])
          break
        case 'ADD_SEGMENT':
          newSegments = sortByTime([...newSegments, action.segment])
          break
        case 'UPDATE_LABEL': {
          const idx = newSegments.findIndex((s) => s.id === action.segmentId)
          if (idx !== -1) {
            newSegments = [...newSegments]
            newSegments[idx] = {
              ...newSegments[idx],
              label: action.newLabel,
            }
          }
          break
        }
      }

      return {
        ...state,
        segments: newSegments,
        historyIndex: state.historyIndex + 1,
      }
    }

    case 'SET_DRAGGING':
      return { ...state, isDragging: action.isDragging }

    case 'COMMIT_HISTORY':
      return {
        ...state,
        history: [
          ...state.history.slice(0, state.historyIndex + 1),
          { action: action.action, timestamp: Date.now() },
        ].slice(-MAX_HISTORY_SIZE),
        historyIndex: Math.min(state.historyIndex + 1, MAX_HISTORY_SIZE - 1),
      }

    case 'CLEAR_MERGE_ERROR':
      return {
        ...state,
        mergeError: null,
        mergeErrorSegmentIds: new Set(),
      }

    case 'SET_BOUNDARY_CONSTRAINTS':
      return {
        ...state,
        activeBoundaryConstraints: action.constraints,
      }

    default:
      return state
  }
}

// ============================================================================
// Hook
// ============================================================================

export interface UseSegmentEditorOptions {
  initialSegments?: EditableSegmentData[]
  onChange?: (segments: EditableSegmentData[]) => void
  onSelectionChange?: (selectedIds: string[]) => void
  /** Callback for merge validation errors */
  onMergeError?: (error: MergeValidationError) => void
  /** Total duration of the video (for boundary constraint calculations) */
  duration?: number
}

export interface UseSegmentEditorReturn {
  // State
  segments: EditableSegmentData[]
  selectedIds: Set<string>
  canUndo: boolean
  canRedo: boolean
  isDragging: boolean
  /** Current merge validation error */
  mergeError: MergeValidationError
  /** Segment IDs that failed merge validation (for visual highlighting) */
  mergeErrorSegmentIds: Set<string>
  /** Active boundary constraints during drag */
  activeBoundaryConstraints: BoundaryConstraints | null

  // Selection actions
  select: (id: string, addToSelection?: boolean, rangeSelect?: boolean) => void
  selectAll: () => void
  deselectAll: () => void

  // Edit actions
  updateBoundary: (id: string, edge: 'start' | 'end', value: number, commit?: boolean) => void
  deleteSelected: () => void
  mergeSelected: () => void
  splitAt: (segmentId: string, time: number) => void
  updateLabel: (id: string, label: string) => void
  addSegment: (segment: Omit<EditableSegmentData, 'id'>) => void

  // History actions
  undo: () => void
  redo: () => void

  // Drag state
  setDragging: (isDragging: boolean) => void

  // Error state
  clearMergeError: () => void

  // Setters
  setSegments: (segments: EditableSegmentData[]) => void

  // Helpers
  getSelectedSegments: () => EditableSegmentData[]
  findSegmentAtTime: (time: number, tier?: string) => EditableSegmentData | undefined
  getBoundaryConstraintsForSegment: (segmentId: string, edge: 'start' | 'end') => BoundaryConstraints | null
}

export function useSegmentEditor(
  options: UseSegmentEditorOptions = {}
): UseSegmentEditorReturn {
  const { initialSegments = [], onChange, onSelectionChange, onMergeError, duration = 0 } = options

  const initialState: EditorState = {
    segments: initialSegments,
    selection: { selectedIds: new Set(), lastSelectedId: null },
    history: [],
    historyIndex: -1,
    isDragging: false,
    mergeError: null,
    mergeErrorSegmentIds: new Set(),
    activeBoundaryConstraints: null,
  }

  const [state, dispatch] = useReducer(editorReducer, initialState)
  const prevSegmentsRef = useRef(state.segments)
  const prevSelectionRef = useRef(state.selection.selectedIds)
  const prevMergeErrorRef = useRef(state.mergeError)
  const durationRef = useRef(duration)

  // Keep duration ref up to date
  durationRef.current = duration

  // Notify on segment changes
  if (state.segments !== prevSegmentsRef.current) {
    prevSegmentsRef.current = state.segments
    onChange?.(state.segments)
  }

  // Notify on selection changes
  if (state.selection.selectedIds !== prevSelectionRef.current) {
    prevSelectionRef.current = state.selection.selectedIds
    onSelectionChange?.(Array.from(state.selection.selectedIds))
  }

  // Notify on merge error changes
  useEffect(() => {
    if (state.mergeError !== prevMergeErrorRef.current) {
      prevMergeErrorRef.current = state.mergeError
      if (state.mergeError && onMergeError) {
        onMergeError(state.mergeError)
      }
    }
  }, [state.mergeError, onMergeError])

  // Selection actions
  const select = useCallback(
    (id: string, addToSelection = false, rangeSelect = false) => {
      dispatch({ type: 'SELECT', id, addToSelection, rangeSelect })
    },
    []
  )

  const selectAll = useCallback(() => {
    dispatch({ type: 'SELECT_ALL' })
  }, [])

  const deselectAll = useCallback(() => {
    dispatch({ type: 'DESELECT_ALL' })
  }, [])

  // Edit actions
  const updateBoundary = useCallback(
    (id: string, edge: 'start' | 'end', value: number, commit = false) => {
      dispatch({ type: 'UPDATE_BOUNDARY', id, edge, value, commit, duration: durationRef.current })
    },
    []
  )

  const deleteSelected = useCallback(() => {
    dispatch({ type: 'DELETE_SELECTED' })
  }, [])

  const mergeSelected = useCallback(() => {
    dispatch({ type: 'MERGE_SELECTED' })
  }, [])

  const splitAt = useCallback((segmentId: string, time: number) => {
    dispatch({ type: 'SPLIT_AT', segmentId, time })
  }, [])

  const updateLabel = useCallback((id: string, label: string) => {
    dispatch({ type: 'UPDATE_LABEL', id, label })
  }, [])

  const addSegment = useCallback((segment: Omit<EditableSegmentData, 'id'>) => {
    const newSegment: EditableSegmentData = {
      ...segment,
      id: generateSegmentId(),
      isDirty: true,
    }
    dispatch({ type: 'ADD_SEGMENT', segment: newSegment })
  }, [])

  // History actions
  const undo = useCallback(() => {
    dispatch({ type: 'UNDO' })
  }, [])

  const redo = useCallback(() => {
    dispatch({ type: 'REDO' })
  }, [])

  // Drag state
  const setDragging = useCallback((isDragging: boolean) => {
    dispatch({ type: 'SET_DRAGGING', isDragging })
  }, [])

  // Clear merge error
  const clearMergeError = useCallback(() => {
    dispatch({ type: 'CLEAR_MERGE_ERROR' })
  }, [])

  // Setters
  const setSegments = useCallback((segments: EditableSegmentData[]) => {
    dispatch({ type: 'SET_SEGMENTS', segments })
  }, [])

  // Helpers
  const getSelectedSegments = useCallback(() => {
    return state.segments.filter((s) => state.selection.selectedIds.has(s.id))
  }, [state.segments, state.selection.selectedIds])

  const findSegmentAtTime = useCallback(
    (time: number, tier?: string) => {
      return state.segments.find((s) => {
        const inTimeRange = s.start <= time && time <= s.end
        const matchesTier = tier === undefined || s.tier === tier
        return inTimeRange && matchesTier
      })
    },
    [state.segments]
  )

  const getBoundaryConstraintsForSegment = useCallback(
    (segmentId: string, edge: 'start' | 'end'): BoundaryConstraints | null => {
      const segment = state.segments.find((s) => s.id === segmentId)
      if (!segment) return null
      return getBoundaryConstraints(segment, state.segments, edge, durationRef.current)
    },
    [state.segments]
  )

  const canUndo = state.historyIndex >= 0
  const canRedo = state.historyIndex < state.history.length - 1

  return {
    segments: state.segments,
    selectedIds: state.selection.selectedIds,
    canUndo,
    canRedo,
    isDragging: state.isDragging,
    mergeError: state.mergeError,
    mergeErrorSegmentIds: state.mergeErrorSegmentIds,
    activeBoundaryConstraints: state.activeBoundaryConstraints,
    select,
    selectAll,
    deselectAll,
    updateBoundary,
    deleteSelected,
    mergeSelected,
    splitAt,
    updateLabel,
    addSegment,
    undo,
    redo,
    setDragging,
    clearMergeError,
    setSegments,
    getSelectedSegments,
    findSegmentAtTime,
    getBoundaryConstraintsForSegment,
  }
}
