import { create } from 'zustand'
import { subscribeWithSelector, persist } from 'zustand/middleware'
import type { Segment } from '@/types'

// ============================================================================
// localStorage Keys and Auto-save Configuration
// ============================================================================

const STORAGE_KEY = 'vltk-segmenter-state'
const AUTO_SAVE_INTERVAL = 30000 // 30 seconds
const MAX_PERSISTED_HISTORY_SIZE = 50 // Limit history in localStorage to save space

// ============================================================================
// Type Definitions
// ============================================================================

/**
 * Segment with a unique ID for tracking in the segmenter
 */
export interface SegmenterSegment extends Segment {
  id: string
  source: 'ground-truth' | 'predicted' | 'user'
  isModified?: boolean
}

/**
 * Types of actions that can be undone/redone
 */
export type HistoryActionType =
  | 'add'
  | 'delete'
  | 'update'
  | 'move'
  | 'resize'
  | 'merge'
  | 'split'
  | 'batch'
  | 'label-change'

/**
 * A single history entry for undo/redo
 */
export interface HistoryEntry {
  id: string
  timestamp: number
  actionType: HistoryActionType
  description: string
  /** Segments state before the action */
  beforeState: {
    groundTruth: SegmenterSegment[]
    predicted: SegmenterSegment[]
  }
  /** Segments state after the action */
  afterState: {
    groundTruth: SegmenterSegment[]
    predicted: SegmenterSegment[]
  }
}

/**
 * Edit mode for the segmenter
 */
export type SegmenterEditMode = 'select' | 'draw' | 'resize' | 'move' | 'split'

/**
 * Which segment source is currently being edited
 */
export type EditTarget = 'ground-truth' | 'predicted' | 'both'

/**
 * View state for the timeline
 */
export interface ViewState {
  /** Current zoom level (1 = 100%, 2 = 200% etc.) */
  zoom: number
  /** Horizontal offset in pixels for panning */
  offset: number
  /** Current playhead position in seconds */
  playheadTime: number
  /** Video duration in seconds */
  duration: number
  /** Visible tier filters */
  visibleTiers: Set<string>
  /** Whether to show labels on segments */
  showLabels: boolean
  /** Whether to show confidence values */
  showConfidence: boolean
  /** Minimum confidence threshold for display */
  minConfidenceThreshold: number
}

/**
 * Selection state
 */
export interface SelectionState {
  /** Currently selected segment IDs */
  selectedIds: Set<string>
  /** ID of segment being hovered */
  hoveredId: string | null
  /** Whether multi-select mode is active (Shift key) */
  multiSelectMode: boolean
  /** Selection rectangle for drag-select */
  selectionRect: {
    startX: number
    startY: number
    endX: number
    endY: number
  } | null
}

/**
 * Clipboard for copy/paste operations
 */
export interface ClipboardState {
  segments: SegmenterSegment[]
  copiedAt: number
}

// ============================================================================
// Store State Interface
// ============================================================================

interface SegmenterState {
  // ============================================================================
  // Segment Data
  // ============================================================================

  /** Ground truth segments (typically from annotations) */
  groundTruthSegments: SegmenterSegment[]
  /** Predicted segments (from model output) */
  predictedSegments: SegmenterSegment[]

  // ============================================================================
  // History (Undo/Redo)
  // ============================================================================

  /** History stack for undo/redo */
  history: HistoryEntry[]
  /** Current position in history (-1 means at latest state) */
  historyIndex: number
  /** Maximum history entries to keep */
  maxHistorySize: number

  // ============================================================================
  // View State
  // ============================================================================

  viewState: ViewState

  // ============================================================================
  // Selection State
  // ============================================================================

  selection: SelectionState

  // ============================================================================
  // Edit State
  // ============================================================================

  /** Current edit mode */
  editMode: SegmenterEditMode
  /** Which segments are being edited */
  editTarget: EditTarget
  /** Whether there are unsaved changes */
  isDirty: boolean
  /** Segment currently being dragged/resized */
  activeSegmentId: string | null
  /** Clipboard for copy/paste */
  clipboard: ClipboardState | null

  // ============================================================================
  // Data Actions
  // ============================================================================

  /** Load ground truth segments */
  setGroundTruthSegments: (segments: Segment[]) => void
  /** Load predicted segments */
  setPredictedSegments: (segments: Segment[]) => void
  /** Add a new segment */
  addSegment: (segment: Omit<SegmenterSegment, 'id'>, source: 'ground-truth' | 'predicted' | 'user') => string
  /** Update an existing segment */
  updateSegment: (id: string, updates: Partial<Omit<SegmenterSegment, 'id'>>) => void
  /** Delete a segment by ID */
  deleteSegment: (id: string) => void
  /** Delete multiple segments */
  deleteSegments: (ids: string[]) => void
  /** Merge selected segments */
  mergeSegments: (ids: string[]) => void
  /** Split a segment at a given time */
  splitSegment: (id: string, splitTime: number) => void
  /** Clear all segments */
  clearAllSegments: () => void

  // ============================================================================
  // History Actions
  // ============================================================================

  /** Undo the last action */
  undo: () => boolean
  /** Redo the last undone action */
  redo: () => boolean
  /** Check if undo is available */
  canUndo: () => boolean
  /** Check if redo is available */
  canRedo: () => boolean
  /** Clear all history */
  clearHistory: () => void
  /** Save current state to history with description */
  saveToHistory: (actionType: HistoryActionType, description: string) => void

  // ============================================================================
  // View Actions
  // ============================================================================

  /** Set zoom level */
  setZoom: (zoom: number) => void
  /** Set horizontal offset */
  setOffset: (offset: number) => void
  /** Set playhead time */
  setPlayheadTime: (time: number) => void
  /** Set video duration */
  setDuration: (duration: number) => void
  /** Toggle tier visibility */
  toggleTierVisibility: (tier: string) => void
  /** Set all view state at once */
  setViewState: (state: Partial<ViewState>) => void
  /** Reset view to default */
  resetView: () => void

  // ============================================================================
  // Selection Actions
  // ============================================================================

  /** Select a segment */
  selectSegment: (id: string, addToSelection?: boolean) => void
  /** Deselect a segment */
  deselectSegment: (id: string) => void
  /** Clear all selection */
  clearSelection: () => void
  /** Select all segments */
  selectAll: () => void
  /** Set hover state */
  setHoveredSegment: (id: string | null) => void
  /** Set multi-select mode */
  setMultiSelectMode: (enabled: boolean) => void
  /** Set selection rectangle */
  setSelectionRect: (rect: SelectionState['selectionRect']) => void
  /** Get selected segments */
  getSelectedSegments: () => SegmenterSegment[]

  // ============================================================================
  // Edit Actions
  // ============================================================================

  /** Set edit mode */
  setEditMode: (mode: SegmenterEditMode) => void
  /** Set edit target */
  setEditTarget: (target: EditTarget) => void
  /** Set active segment (being dragged/resized) */
  setActiveSegment: (id: string | null) => void
  /** Mark as dirty (has unsaved changes) */
  setDirty: (dirty: boolean) => void

  // ============================================================================
  // Clipboard Actions
  // ============================================================================

  /** Copy selected segments to clipboard */
  copySelected: () => void
  /** Cut selected segments */
  cutSelected: () => void
  /** Paste from clipboard */
  paste: (targetTime?: number) => void

  // ============================================================================
  // Utility Actions
  // ============================================================================

  /** Reset the entire store */
  reset: () => void
  /** Get a segment by ID */
  getSegmentById: (id: string) => SegmenterSegment | undefined
  /** Get all segments (combined) */
  getAllSegments: () => SegmenterSegment[]
  /** Get segments at a specific time */
  getSegmentsAtTime: (time: number) => SegmenterSegment[]

  // ============================================================================
  // Persistence and Recovery Actions
  // ============================================================================

  /** Timestamp of last auto-save */
  lastAutoSaveTime: number
  /** Whether there's a recovered session available */
  hasRecoveredSession: boolean
  /** Source file path of the current session (for identification) */
  sessionSourcePath: string | null
  /** Set the session source path */
  setSessionSourcePath: (path: string | null) => void
  /** Accept the recovered session (clear recovery flag) */
  acceptRecoveredSession: () => void
  /** Discard the recovered session and start fresh */
  discardRecoveredSession: () => void
  /** Manually trigger save to localStorage */
  saveToLocalStorage: () => void
  /** Mark that auto-save just occurred */
  markAutoSaved: () => void
}

// ============================================================================
// Helper Functions
// ============================================================================

/**
 * Generate a unique ID for a segment
 */
function generateSegmentId(): string {
  return typeof crypto !== 'undefined' && crypto.randomUUID
    ? crypto.randomUUID()
    : `seg-${Date.now()}-${Math.random().toString(36).substring(2, 11)}`
}

/**
 * Generate a unique ID for a history entry
 */
function generateHistoryId(): string {
  return typeof crypto !== 'undefined' && crypto.randomUUID
    ? crypto.randomUUID()
    : `hist-${Date.now()}-${Math.random().toString(36).substring(2, 11)}`
}

/**
 * Convert regular Segment to SegmenterSegment
 */
function toSegmenterSegment(
  segment: Segment,
  source: 'ground-truth' | 'predicted' | 'user'
): SegmenterSegment {
  return {
    ...segment,
    id: generateSegmentId(),
    source,
    isModified: false,
  }
}

/**
 * Deep clone segments array
 */
function cloneSegments(segments: SegmenterSegment[]): SegmenterSegment[] {
  return segments.map(seg => ({ ...seg }))
}

// ============================================================================
// Initial State
// ============================================================================

const initialViewState: ViewState = {
  zoom: 1,
  offset: 0,
  playheadTime: 0,
  duration: 0,
  visibleTiers: new Set(),
  showLabels: true,
  showConfidence: true,
  minConfidenceThreshold: 0,
}

const initialSelectionState: SelectionState = {
  selectedIds: new Set(),
  hoveredId: null,
  multiSelectMode: false,
  selectionRect: null,
}

const MAX_HISTORY_SIZE = 100

// ============================================================================
// Store Implementation
// ============================================================================

export const useSegmenterStore = create<SegmenterState>()(
  persist(
    subscribeWithSelector((set, get) => ({
      // ============================================================================
      // Initial State
      // ============================================================================

      groundTruthSegments: [],
      predictedSegments: [],
      history: [],
      historyIndex: -1,
      maxHistorySize: MAX_HISTORY_SIZE,
      viewState: { ...initialViewState },
      selection: { ...initialSelectionState },
      editMode: 'select',
      editTarget: 'ground-truth',
      isDirty: false,
      activeSegmentId: null,
      clipboard: null,
      lastAutoSaveTime: 0,
      hasRecoveredSession: false,
      sessionSourcePath: null,

    // ============================================================================
    // Data Actions
    // ============================================================================

    setGroundTruthSegments: (segments) => {
      const segmenterSegments = segments.map(s => toSegmenterSegment(s, 'ground-truth'))

      // Update visible tiers based on new segments
      const tiers = new Set(segmenterSegments.map(s => s.tier))

      set((state) => ({
        groundTruthSegments: segmenterSegments,
        viewState: {
          ...state.viewState,
          visibleTiers: tiers,
        },
        isDirty: false,
      }))

      // Clear history when loading new segments
      get().clearHistory()
    },

    setPredictedSegments: (segments) => {
      const segmenterSegments = segments.map(s => toSegmenterSegment(s, 'predicted'))

      // Merge tiers with existing
      const currentTiers = get().viewState.visibleTiers
      const newTiers = new Set([...currentTiers, ...segmenterSegments.map(s => s.tier)])

      set((state) => ({
        predictedSegments: segmenterSegments,
        viewState: {
          ...state.viewState,
          visibleTiers: newTiers,
        },
      }))
    },

    addSegment: (segment, source) => {
      const state = get()
      const id = generateSegmentId()
      const newSegment: SegmenterSegment = {
        ...segment,
        id,
        source,
        isModified: source === 'user',
      }

      // Save current state to history
      state.saveToHistory('add', `Add segment: ${segment.label || 'unlabeled'}`)

      if (source === 'ground-truth') {
        set((s) => ({
          groundTruthSegments: [...s.groundTruthSegments, newSegment],
          isDirty: true,
        }))
      } else {
        set((s) => ({
          predictedSegments: [...s.predictedSegments, newSegment],
          isDirty: true,
        }))
      }

      return id
    },

    updateSegment: (id, updates) => {
      const state = get()
      const segment = state.getSegmentById(id)
      if (!segment) return

      // Save to history
      state.saveToHistory('update', `Update segment: ${segment.label || id}`)

      const updateFn = (segments: SegmenterSegment[]) =>
        segments.map(s => s.id === id ? { ...s, ...updates, isModified: true } : s)

      if (segment.source === 'ground-truth') {
        set((s) => ({
          groundTruthSegments: updateFn(s.groundTruthSegments),
          isDirty: true,
        }))
      } else {
        set((s) => ({
          predictedSegments: updateFn(s.predictedSegments),
          isDirty: true,
        }))
      }
    },

    deleteSegment: (id) => {
      const state = get()
      const segment = state.getSegmentById(id)
      if (!segment) return

      // Save to history
      state.saveToHistory('delete', `Delete segment: ${segment.label || id}`)

      // Also deselect
      state.deselectSegment(id)

      if (segment.source === 'ground-truth') {
        set((s) => ({
          groundTruthSegments: s.groundTruthSegments.filter(seg => seg.id !== id),
          isDirty: true,
        }))
      } else {
        set((s) => ({
          predictedSegments: s.predictedSegments.filter(seg => seg.id !== id),
          isDirty: true,
        }))
      }
    },

    deleteSegments: (ids) => {
      const state = get()
      if (ids.length === 0) return

      // Save to history
      state.saveToHistory('batch', `Delete ${ids.length} segments`)

      const idSet = new Set(ids)

      // Clear selection for deleted segments
      ids.forEach(id => state.deselectSegment(id))

      set((s) => ({
        groundTruthSegments: s.groundTruthSegments.filter(seg => !idSet.has(seg.id)),
        predictedSegments: s.predictedSegments.filter(seg => !idSet.has(seg.id)),
        isDirty: true,
      }))
    },

    mergeSegments: (ids) => {
      const state = get()
      if (ids.length < 2) return

      const segments = ids
        .map(id => state.getSegmentById(id))
        .filter((s): s is SegmenterSegment => s !== undefined)
        .sort((a, b) => a.start - b.start)

      if (segments.length < 2) return

      // All segments must be from same source and tier
      const source = segments[0].source
      const tier = segments[0].tier
      if (!segments.every(s => s.source === source && s.tier === tier)) {
        console.warn('Cannot merge segments from different sources or tiers')
        return
      }

      // Save to history
      state.saveToHistory('merge', `Merge ${segments.length} segments`)

      // Create merged segment
      const mergedSegment: SegmenterSegment = {
        id: generateSegmentId(),
        start: segments[0].start,
        end: segments[segments.length - 1].end,
        label: segments.map(s => s.label).filter(Boolean).join(' + ') || undefined,
        tier,
        source,
        isModified: true,
        confidence: segments.reduce((acc, s) => acc + (s.confidence || 0), 0) / segments.length,
      }

      const idSet = new Set(ids)

      if (source === 'ground-truth') {
        set((s) => ({
          groundTruthSegments: [
            ...s.groundTruthSegments.filter(seg => !idSet.has(seg.id)),
            mergedSegment,
          ],
          isDirty: true,
        }))
      } else {
        set((s) => ({
          predictedSegments: [
            ...s.predictedSegments.filter(seg => !idSet.has(seg.id)),
            mergedSegment,
          ],
          isDirty: true,
        }))
      }

      // Select the new merged segment
      state.clearSelection()
      state.selectSegment(mergedSegment.id)
    },

    splitSegment: (id, splitTime) => {
      const state = get()
      const segment = state.getSegmentById(id)
      if (!segment) return

      // Validate split time
      if (splitTime <= segment.start || splitTime >= segment.end) {
        console.warn('Split time must be within segment bounds')
        return
      }

      // Save to history
      state.saveToHistory('split', `Split segment: ${segment.label || id}`)

      // Create two new segments
      const firstSegment: SegmenterSegment = {
        ...segment,
        id: generateSegmentId(),
        end: splitTime,
        isModified: true,
      }

      const secondSegment: SegmenterSegment = {
        ...segment,
        id: generateSegmentId(),
        start: splitTime,
        isModified: true,
      }

      if (segment.source === 'ground-truth') {
        set((s) => ({
          groundTruthSegments: [
            ...s.groundTruthSegments.filter(seg => seg.id !== id),
            firstSegment,
            secondSegment,
          ],
          isDirty: true,
        }))
      } else {
        set((s) => ({
          predictedSegments: [
            ...s.predictedSegments.filter(seg => seg.id !== id),
            firstSegment,
            secondSegment,
          ],
          isDirty: true,
        }))
      }

      // Select both new segments
      state.clearSelection()
      state.selectSegment(firstSegment.id)
      state.selectSegment(secondSegment.id, true)
    },

    clearAllSegments: () => {
      const state = get()
      state.saveToHistory('batch', 'Clear all segments')

      set({
        groundTruthSegments: [],
        predictedSegments: [],
        selection: { ...initialSelectionState },
        isDirty: true,
      })
    },

    // ============================================================================
    // History Actions
    // ============================================================================

    saveToHistory: (actionType, description) => {
      const state = get()

      // Create history entry
      const entry: HistoryEntry = {
        id: generateHistoryId(),
        timestamp: Date.now(),
        actionType,
        description,
        beforeState: {
          groundTruth: cloneSegments(state.groundTruthSegments),
          predicted: cloneSegments(state.predictedSegments),
        },
        afterState: {
          groundTruth: [], // Will be filled after action
          predicted: [],
        },
      }

      set((s) => {
        // If we're not at the end of history, truncate forward history
        const newHistory = s.historyIndex >= 0
          ? s.history.slice(0, s.historyIndex + 1)
          : [...s.history]

        // Add new entry
        newHistory.push(entry)

        // Trim to max size
        while (newHistory.length > s.maxHistorySize) {
          newHistory.shift()
        }

        return {
          history: newHistory,
          historyIndex: newHistory.length - 1,
        }
      })

      // Schedule update of afterState (after the action completes)
      setTimeout(() => {
        const currentState = get()
        set((s) => ({
          history: s.history.map((h, i) =>
            i === s.historyIndex
              ? {
                  ...h,
                  afterState: {
                    groundTruth: cloneSegments(currentState.groundTruthSegments),
                    predicted: cloneSegments(currentState.predictedSegments),
                  },
                }
              : h
          ),
        }))
      }, 0)
    },

    undo: () => {
      const state = get()
      if (!state.canUndo()) return false

      const currentIndex = state.historyIndex
      const entry = state.history[currentIndex]

      if (!entry) return false

      // Restore before state
      set({
        groundTruthSegments: cloneSegments(entry.beforeState.groundTruth),
        predictedSegments: cloneSegments(entry.beforeState.predicted),
        historyIndex: currentIndex - 1,
        isDirty: currentIndex > 0,
      })

      return true
    },

    redo: () => {
      const state = get()
      if (!state.canRedo()) return false

      const nextIndex = state.historyIndex + 1
      const entry = state.history[nextIndex]

      if (!entry) return false

      // Restore after state
      set({
        groundTruthSegments: cloneSegments(entry.afterState.groundTruth),
        predictedSegments: cloneSegments(entry.afterState.predicted),
        historyIndex: nextIndex,
        isDirty: true,
      })

      return true
    },

    canUndo: () => {
      const state = get()
      return state.historyIndex >= 0 && state.history.length > 0
    },

    canRedo: () => {
      const state = get()
      return state.historyIndex < state.history.length - 1
    },

    clearHistory: () => {
      set({
        history: [],
        historyIndex: -1,
      })
    },

    // ============================================================================
    // View Actions
    // ============================================================================

    setZoom: (zoom) => {
      set((s) => ({
        viewState: { ...s.viewState, zoom: Math.max(0.1, Math.min(10, zoom)) },
      }))
    },

    setOffset: (offset) => {
      set((s) => ({
        viewState: { ...s.viewState, offset: Math.max(0, offset) },
      }))
    },

    setPlayheadTime: (time) => {
      set((s) => ({
        viewState: { ...s.viewState, playheadTime: Math.max(0, Math.min(time, s.viewState.duration)) },
      }))
    },

    setDuration: (duration) => {
      set((s) => ({
        viewState: { ...s.viewState, duration: Math.max(0, duration) },
      }))
    },

    toggleTierVisibility: (tier) => {
      set((s) => {
        const newTiers = new Set(s.viewState.visibleTiers)
        if (newTiers.has(tier)) {
          newTiers.delete(tier)
        } else {
          newTiers.add(tier)
        }
        return {
          viewState: { ...s.viewState, visibleTiers: newTiers },
        }
      })
    },

    setViewState: (state) => {
      set((s) => ({
        viewState: { ...s.viewState, ...state },
      }))
    },

    resetView: () => {
      set({ viewState: { ...initialViewState } })
    },

    // ============================================================================
    // Selection Actions
    // ============================================================================

    selectSegment: (id, addToSelection = false) => {
      set((s) => {
        const newSelected = addToSelection
          ? new Set([...s.selection.selectedIds, id])
          : new Set([id])
        return {
          selection: { ...s.selection, selectedIds: newSelected },
        }
      })
    },

    deselectSegment: (id) => {
      set((s) => {
        const newSelected = new Set(s.selection.selectedIds)
        newSelected.delete(id)
        return {
          selection: { ...s.selection, selectedIds: newSelected },
        }
      })
    },

    clearSelection: () => {
      set((s) => ({
        selection: { ...s.selection, selectedIds: new Set(), selectionRect: null },
      }))
    },

    selectAll: () => {
      const state = get()
      const allIds = state.getAllSegments().map(s => s.id)
      set((s) => ({
        selection: { ...s.selection, selectedIds: new Set(allIds) },
      }))
    },

    setHoveredSegment: (id) => {
      set((s) => ({
        selection: { ...s.selection, hoveredId: id },
      }))
    },

    setMultiSelectMode: (enabled) => {
      set((s) => ({
        selection: { ...s.selection, multiSelectMode: enabled },
      }))
    },

    setSelectionRect: (rect) => {
      set((s) => ({
        selection: { ...s.selection, selectionRect: rect },
      }))
    },

    getSelectedSegments: () => {
      const state = get()
      return state.getAllSegments().filter(s => state.selection.selectedIds.has(s.id))
    },

    // ============================================================================
    // Edit Actions
    // ============================================================================

    setEditMode: (mode) => {
      set({ editMode: mode })
    },

    setEditTarget: (target) => {
      set({ editTarget: target })
    },

    setActiveSegment: (id) => {
      set({ activeSegmentId: id })
    },

    setDirty: (dirty) => {
      set({ isDirty: dirty })
    },

    // ============================================================================
    // Clipboard Actions
    // ============================================================================

    copySelected: () => {
      const state = get()
      const selected = state.getSelectedSegments()
      if (selected.length === 0) return

      set({
        clipboard: {
          segments: cloneSegments(selected),
          copiedAt: Date.now(),
        },
      })
    },

    cutSelected: () => {
      const state = get()
      const selected = state.getSelectedSegments()
      if (selected.length === 0) return

      // Copy first
      state.copySelected()

      // Then delete
      state.deleteSegments(selected.map(s => s.id))
    },

    paste: (targetTime) => {
      const state = get()
      if (!state.clipboard || state.clipboard.segments.length === 0) return

      const segments = state.clipboard.segments

      // Calculate offset if target time provided
      const firstStart = Math.min(...segments.map(s => s.start))
      const timeOffset = targetTime !== undefined ? targetTime - firstStart : 0

      // Save to history
      state.saveToHistory('batch', `Paste ${segments.length} segments`)

      // Create new segments with new IDs and offset times
      const newSegments: SegmenterSegment[] = segments.map(s => ({
        ...s,
        id: generateSegmentId(),
        start: s.start + timeOffset,
        end: s.end + timeOffset,
        isModified: true,
        source: state.editTarget === 'predicted' ? 'predicted' : 'ground-truth',
      }))

      // Add to appropriate array based on edit target
      if (state.editTarget === 'predicted') {
        set((s) => ({
          predictedSegments: [...s.predictedSegments, ...newSegments],
          isDirty: true,
        }))
      } else {
        set((s) => ({
          groundTruthSegments: [...s.groundTruthSegments, ...newSegments],
          isDirty: true,
        }))
      }

      // Select the pasted segments
      state.clearSelection()
      newSegments.forEach((s, i) => state.selectSegment(s.id, i > 0))
    },

    // ============================================================================
    // Utility Actions
    // ============================================================================

    reset: () => {
      set({
        groundTruthSegments: [],
        predictedSegments: [],
        history: [],
        historyIndex: -1,
        viewState: { ...initialViewState },
        selection: { ...initialSelectionState },
        editMode: 'select',
        editTarget: 'ground-truth',
        isDirty: false,
        activeSegmentId: null,
        clipboard: null,
        hasRecoveredSession: false,
        sessionSourcePath: null,
      })
    },

    getSegmentById: (id) => {
      const state = get()
      return (
        state.groundTruthSegments.find(s => s.id === id) ||
        state.predictedSegments.find(s => s.id === id)
      )
    },

    getAllSegments: () => {
      const state = get()
      return [...state.groundTruthSegments, ...state.predictedSegments]
    },

    getSegmentsAtTime: (time) => {
      const state = get()
      return state.getAllSegments().filter(s => time >= s.start && time <= s.end)
    },

    // ============================================================================
    // Persistence and Recovery Actions
    // ============================================================================

    setSessionSourcePath: (path) => {
      set({ sessionSourcePath: path })
    },

    acceptRecoveredSession: () => {
      set({ hasRecoveredSession: false })
    },

    discardRecoveredSession: () => {
      // Clear all persisted state and start fresh
      set({
        groundTruthSegments: [],
        predictedSegments: [],
        history: [],
        historyIndex: -1,
        viewState: { ...initialViewState },
        selection: { ...initialSelectionState },
        editMode: 'select',
        editTarget: 'ground-truth',
        isDirty: false,
        activeSegmentId: null,
        clipboard: null,
        hasRecoveredSession: false,
        sessionSourcePath: null,
        lastAutoSaveTime: 0,
      })
    },

    saveToLocalStorage: () => {
      // This is handled automatically by the persist middleware
      // but we can force a save by triggering a state update
      set({ lastAutoSaveTime: Date.now() })
    },

    markAutoSaved: () => {
      set({ lastAutoSaveTime: Date.now() })
    },
  })),
    {
      name: STORAGE_KEY,
      partialize: (state) => ({
        // Persist segments data
        groundTruthSegments: state.groundTruthSegments,
        predictedSegments: state.predictedSegments,
        // Persist limited history (to save space)
        history: state.history.slice(-MAX_PERSISTED_HISTORY_SIZE),
        historyIndex: Math.min(state.historyIndex, MAX_PERSISTED_HISTORY_SIZE - 1),
        // Persist dirty flag and source path for recovery
        isDirty: state.isDirty,
        sessionSourcePath: state.sessionSourcePath,
        lastAutoSaveTime: state.lastAutoSaveTime,
        // Persist view settings (not transient selection state)
        viewState: {
          zoom: state.viewState.zoom,
          duration: state.viewState.duration,
          showLabels: state.viewState.showLabels,
          showConfidence: state.viewState.showConfidence,
          minConfidenceThreshold: state.viewState.minConfidenceThreshold,
          // Convert Set to Array for JSON serialization
          visibleTiers: Array.from(state.viewState.visibleTiers),
        },
        // Persist edit mode and target
        editMode: state.editMode,
        editTarget: state.editTarget,
      }),
      // Handle rehydration to detect recovered sessions
      onRehydrateStorage: () => (state) => {
        if (state) {
          // Convert visibleTiers back to Set after rehydration
          // The persisted viewState has visibleTiers as an array, need to convert back to Set
          const viewStateAny = state.viewState as unknown as { visibleTiers?: string[] }
          if (viewStateAny && Array.isArray(viewStateAny.visibleTiers)) {
            (state.viewState as ViewState).visibleTiers = new Set(viewStateAny.visibleTiers)
          }
          // If there's persisted data with unsaved changes, mark as recovered session
          if (state.isDirty && (state.groundTruthSegments.length > 0 || state.predictedSegments.length > 0)) {
            state.hasRecoveredSession = true
          }
        }
      },
    }
  )
)

// ============================================================================
// Selector Hooks (Optimized)
// ============================================================================

/**
 * Select only ground truth segments
 */
export const useGroundTruthSegments = () =>
  useSegmenterStore((state) => state.groundTruthSegments)

/**
 * Select only predicted segments
 */
export const usePredictedSegments = () =>
  useSegmenterStore((state) => state.predictedSegments)

/**
 * Select view state
 */
export const useSegmenterViewState = () =>
  useSegmenterStore((state) => state.viewState)

/**
 * Select selection state
 */
export const useSegmenterSelection = () =>
  useSegmenterStore((state) => state.selection)

/**
 * Select edit state
 */
export const useSegmenterEditState = () =>
  useSegmenterStore((state) => ({
    editMode: state.editMode,
    editTarget: state.editTarget,
    isDirty: state.isDirty,
    activeSegmentId: state.activeSegmentId,
  }))

/**
 * Select history state
 */
export const useSegmenterHistory = () =>
  useSegmenterStore((state) => ({
    canUndo: state.canUndo(),
    canRedo: state.canRedo(),
    historyLength: state.history.length,
    historyIndex: state.historyIndex,
  }))

/**
 * Select persistence state
 */
export const useSegmenterPersistence = () =>
  useSegmenterStore((state) => ({
    isDirty: state.isDirty,
    hasRecoveredSession: state.hasRecoveredSession,
    sessionSourcePath: state.sessionSourcePath,
    lastAutoSaveTime: state.lastAutoSaveTime,
    acceptRecoveredSession: state.acceptRecoveredSession,
    discardRecoveredSession: state.discardRecoveredSession,
  }))

// ============================================================================
// Hooks for Unsaved Changes Warning and Auto-save
// ============================================================================

/**
 * Hook to show browser warning when leaving page with unsaved changes.
 * Also sets up auto-save every 30 seconds.
 *
 * Usage:
 * ```tsx
 * function SegmenterPage() {
 *   useSegmenterUnsavedChangesWarning()
 *   // ...
 * }
 * ```
 */
export function useSegmenterUnsavedChangesWarning() {
  const isDirty = useSegmenterStore((state) => state.isDirty)
  const markAutoSaved = useSegmenterStore((state) => state.markAutoSaved)

  // Set up beforeunload warning
  if (typeof window !== 'undefined') {
    const handleBeforeUnload = (event: BeforeUnloadEvent) => {
      if (isDirty) {
        event.preventDefault()
        // Modern browsers ignore custom messages, but this is still required
        event.returnValue = 'You have unsaved changes. Are you sure you want to leave?'
        return event.returnValue
      }
    }

    // Add/remove event listener based on dirty state
    window.addEventListener('beforeunload', handleBeforeUnload)

    // Set up auto-save interval
    const autoSaveInterval = setInterval(() => {
      if (isDirty) {
        // The persist middleware automatically saves on state change,
        // but we mark the time for tracking purposes
        markAutoSaved()
      }
    }, AUTO_SAVE_INTERVAL)

    // Return cleanup function (for React useEffect usage)
    return () => {
      window.removeEventListener('beforeunload', handleBeforeUnload)
      clearInterval(autoSaveInterval)
    }
  }

  return () => {}
}

/**
 * React hook version for use in components
 */
export function useSegmenterAutoSave() {
  const isDirty = useSegmenterStore((state) => state.isDirty)
  const markAutoSaved = useSegmenterStore((state) => state.markAutoSaved)
  const groundTruthSegments = useSegmenterStore((state) => state.groundTruthSegments)
  const predictedSegments = useSegmenterStore((state) => state.predictedSegments)

  // This hook should be used with React's useEffect
  // Returns cleanup function
  return {
    isDirty,
    setupAutoSave: () => {
      // Set up beforeunload warning
      const handleBeforeUnload = (event: BeforeUnloadEvent) => {
        if (isDirty) {
          event.preventDefault()
          event.returnValue = 'You have unsaved changes. Are you sure you want to leave?'
          return event.returnValue
        }
      }

      window.addEventListener('beforeunload', handleBeforeUnload)

      // Set up auto-save interval (triggers persist middleware)
      const autoSaveInterval = setInterval(() => {
        const currentState = useSegmenterStore.getState()
        if (currentState.isDirty) {
          markAutoSaved()
        }
      }, AUTO_SAVE_INTERVAL)

      return () => {
        window.removeEventListener('beforeunload', handleBeforeUnload)
        clearInterval(autoSaveInterval)
      }
    },
    hasData: groundTruthSegments.length > 0 || predictedSegments.length > 0,
  }
}
