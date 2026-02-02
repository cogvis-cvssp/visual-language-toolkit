import { useCallback, useEffect, useRef } from 'react'
import { useSegmenterStore, type SegmenterSegment, type SegmenterEditMode } from '@/stores/useSegmenterStore'
import type { Segment } from '@/types'

// ============================================================================
// Hook: useSegmenterActions
// Provides convenient actions for the segmenter with memoized callbacks
// ============================================================================

export function useSegmenterActions() {
  const store = useSegmenterStore()

  // ============================================================================
  // Segment Operations
  // ============================================================================

  const addSegment = useCallback(
    (
      start: number,
      end: number,
      tier: string,
      options?: {
        label?: string
        confidence?: number
        source?: 'ground-truth' | 'predicted' | 'user'
      }
    ) => {
      return store.addSegment(
        {
          start,
          end,
          tier,
          label: options?.label,
          confidence: options?.confidence,
          source: options?.source || 'user',
        },
        options?.source || 'user'
      )
    },
    [store]
  )

  const updateSegmentBounds = useCallback(
    (id: string, start: number, end: number) => {
      store.updateSegment(id, { start, end })
    },
    [store]
  )

  const updateSegmentLabel = useCallback(
    (id: string, label: string) => {
      store.updateSegment(id, { label })
    },
    [store]
  )

  const updateSegmentTier = useCallback(
    (id: string, tier: string) => {
      store.updateSegment(id, { tier })
    },
    [store]
  )

  const deleteSelected = useCallback(() => {
    const selectedIds = Array.from(store.selection.selectedIds)
    if (selectedIds.length > 0) {
      store.deleteSegments(selectedIds)
    }
  }, [store])

  const mergeSelected = useCallback(() => {
    const selectedIds = Array.from(store.selection.selectedIds)
    if (selectedIds.length >= 2) {
      store.mergeSegments(selectedIds)
    }
  }, [store])

  const splitAtPlayhead = useCallback(() => {
    const selectedIds = Array.from(store.selection.selectedIds)
    const playheadTime = store.viewState.playheadTime

    if (selectedIds.length === 1) {
      store.splitSegment(selectedIds[0], playheadTime)
    }
  }, [store])

  // ============================================================================
  // Navigation
  // ============================================================================

  const goToSegment = useCallback(
    (id: string) => {
      const segment = store.getSegmentById(id)
      if (segment) {
        store.setPlayheadTime(segment.start)
        store.selectSegment(id)
      }
    },
    [store]
  )

  const goToNextSegment = useCallback(() => {
    const allSegments = store.getAllSegments().sort((a, b) => a.start - b.start)
    const currentTime = store.viewState.playheadTime

    const nextSegment = allSegments.find((s) => s.start > currentTime + 0.01)
    if (nextSegment) {
      store.setPlayheadTime(nextSegment.start)
      store.selectSegment(nextSegment.id)
    }
  }, [store])

  const goToPreviousSegment = useCallback(() => {
    const allSegments = store.getAllSegments().sort((a, b) => b.start - a.start)
    const currentTime = store.viewState.playheadTime

    const prevSegment = allSegments.find((s) => s.end < currentTime - 0.01)
    if (prevSegment) {
      store.setPlayheadTime(prevSegment.start)
      store.selectSegment(prevSegment.id)
    }
  }, [store])

  // ============================================================================
  // View Operations
  // ============================================================================

  const zoomIn = useCallback(() => {
    store.setZoom(store.viewState.zoom * 1.25)
  }, [store])

  const zoomOut = useCallback(() => {
    store.setZoom(store.viewState.zoom / 1.25)
  }, [store])

  const resetZoom = useCallback(() => {
    store.setZoom(1)
    store.setOffset(0)
  }, [store])

  const fitToView = useCallback(
    (containerWidth: number) => {
      const duration = store.viewState.duration
      if (duration > 0 && containerWidth > 0) {
        // Calculate zoom to fit entire duration
        const zoom = containerWidth / (duration * 100) // assuming 100px per second at zoom 1
        store.setZoom(Math.max(0.1, Math.min(10, zoom)))
        store.setOffset(0)
      }
    },
    [store]
  )

  // ============================================================================
  // Edit Mode
  // ============================================================================

  const setEditMode = useCallback(
    (mode: SegmenterEditMode) => {
      store.setEditMode(mode)
    },
    [store]
  )

  // ============================================================================
  // Return all actions
  // ============================================================================

  return {
    // Segment operations
    addSegment,
    updateSegmentBounds,
    updateSegmentLabel,
    updateSegmentTier,
    deleteSegment: store.deleteSegment,
    deleteSelected,
    mergeSelected,
    splitAtPlayhead,

    // Selection
    selectSegment: store.selectSegment,
    deselectSegment: store.deselectSegment,
    clearSelection: store.clearSelection,
    selectAll: store.selectAll,

    // History
    undo: store.undo,
    redo: store.redo,

    // Clipboard
    copy: store.copySelected,
    cut: store.cutSelected,
    paste: store.paste,

    // Navigation
    goToSegment,
    goToNextSegment,
    goToPreviousSegment,
    setPlayheadTime: store.setPlayheadTime,

    // View
    zoomIn,
    zoomOut,
    resetZoom,
    fitToView,
    setZoom: store.setZoom,
    setOffset: store.setOffset,

    // Edit mode
    setEditMode,
    setEditTarget: store.setEditTarget,

    // Data loading
    setGroundTruthSegments: store.setGroundTruthSegments,
    setPredictedSegments: store.setPredictedSegments,
    setDuration: store.setDuration,

    // Reset
    reset: store.reset,
  }
}

// ============================================================================
// Hook: useSegmenterKeyboardShortcuts
// Adds keyboard shortcut support for undo/redo and common operations
// ============================================================================

export interface KeyboardShortcutsConfig {
  /** Enable undo/redo shortcuts (Ctrl+Z, Ctrl+Shift+Z) */
  enableUndoRedo?: boolean
  /** Enable delete shortcut (Delete, Backspace) */
  enableDelete?: boolean
  /** Enable copy/paste (Ctrl+C, Ctrl+V, Ctrl+X) */
  enableClipboard?: boolean
  /** Enable select all (Ctrl+A) */
  enableSelectAll?: boolean
  /** Enable navigation (Arrow keys) */
  enableNavigation?: boolean
  /** Enable zoom (Ctrl+Plus, Ctrl+Minus) */
  enableZoom?: boolean
  /** Enable escape to clear selection */
  enableEscape?: boolean
  /** Custom key handler */
  onCustomKey?: (event: KeyboardEvent) => boolean
}

export function useSegmenterKeyboardShortcuts(
  config: KeyboardShortcutsConfig = {}
) {
  const {
    enableUndoRedo = true,
    enableDelete = true,
    enableClipboard = true,
    enableSelectAll = true,
    enableNavigation = true,
    enableZoom = true,
    enableEscape = true,
    onCustomKey,
  } = config

  const actions = useSegmenterActions()
  const store = useSegmenterStore()

  // Track if we're in an input field
  const isInputFocused = useRef(false)

  useEffect(() => {
    const handleKeyDown = (event: KeyboardEvent) => {
      // Don't handle shortcuts if typing in an input
      const target = event.target as HTMLElement
      if (
        target.tagName === 'INPUT' ||
        target.tagName === 'TEXTAREA' ||
        target.isContentEditable
      ) {
        isInputFocused.current = true
        return
      }
      isInputFocused.current = false

      // Let custom handler try first
      if (onCustomKey && onCustomKey(event)) {
        return
      }

      const isCtrlOrCmd = event.ctrlKey || event.metaKey
      const isShift = event.shiftKey

      // Undo/Redo: Ctrl+Z, Ctrl+Shift+Z (or Ctrl+Y)
      if (enableUndoRedo && isCtrlOrCmd) {
        if (event.key === 'z' && !isShift) {
          event.preventDefault()
          actions.undo()
          return
        }
        if ((event.key === 'z' && isShift) || event.key === 'y') {
          event.preventDefault()
          actions.redo()
          return
        }
      }

      // Delete: Delete, Backspace
      if (enableDelete && (event.key === 'Delete' || event.key === 'Backspace')) {
        event.preventDefault()
        actions.deleteSelected()
        return
      }

      // Clipboard: Ctrl+C, Ctrl+X, Ctrl+V
      if (enableClipboard && isCtrlOrCmd) {
        if (event.key === 'c') {
          event.preventDefault()
          actions.copy()
          return
        }
        if (event.key === 'x') {
          event.preventDefault()
          actions.cut()
          return
        }
        if (event.key === 'v') {
          event.preventDefault()
          actions.paste()
          return
        }
      }

      // Select All: Ctrl+A
      if (enableSelectAll && isCtrlOrCmd && event.key === 'a') {
        event.preventDefault()
        actions.selectAll()
        return
      }

      // Navigation: Arrow keys
      if (enableNavigation) {
        if (event.key === 'ArrowRight') {
          event.preventDefault()
          if (isCtrlOrCmd) {
            actions.goToNextSegment()
          } else {
            // Move playhead by small increment
            const increment = isShift ? 1 : 0.1
            actions.setPlayheadTime(store.viewState.playheadTime + increment)
          }
          return
        }
        if (event.key === 'ArrowLeft') {
          event.preventDefault()
          if (isCtrlOrCmd) {
            actions.goToPreviousSegment()
          } else {
            const increment = isShift ? 1 : 0.1
            actions.setPlayheadTime(store.viewState.playheadTime - increment)
          }
          return
        }
      }

      // Zoom: Ctrl+Plus, Ctrl+Minus, Ctrl+0
      if (enableZoom && isCtrlOrCmd) {
        if (event.key === '=' || event.key === '+') {
          event.preventDefault()
          actions.zoomIn()
          return
        }
        if (event.key === '-') {
          event.preventDefault()
          actions.zoomOut()
          return
        }
        if (event.key === '0') {
          event.preventDefault()
          actions.resetZoom()
          return
        }
      }

      // Escape: Clear selection
      if (enableEscape && event.key === 'Escape') {
        event.preventDefault()
        actions.clearSelection()
        return
      }

      // Split at playhead: S
      if (event.key === 's' && !isCtrlOrCmd) {
        event.preventDefault()
        actions.splitAtPlayhead()
        return
      }

      // Merge: M
      if (event.key === 'm' && !isCtrlOrCmd) {
        event.preventDefault()
        actions.mergeSelected()
        return
      }

      // Edit modes: 1-5
      if (!isCtrlOrCmd && !isShift) {
        switch (event.key) {
          case '1':
            event.preventDefault()
            actions.setEditMode('select')
            return
          case '2':
            event.preventDefault()
            actions.setEditMode('draw')
            return
          case '3':
            event.preventDefault()
            actions.setEditMode('resize')
            return
          case '4':
            event.preventDefault()
            actions.setEditMode('move')
            return
          case '5':
            event.preventDefault()
            actions.setEditMode('split')
            return
        }
      }
    }

    // Track multi-select mode (Shift key)
    const handleKeyDownForMultiSelect = (event: KeyboardEvent) => {
      if (event.key === 'Shift') {
        store.setMultiSelectMode(true)
      }
    }

    const handleKeyUpForMultiSelect = (event: KeyboardEvent) => {
      if (event.key === 'Shift') {
        store.setMultiSelectMode(false)
      }
    }

    window.addEventListener('keydown', handleKeyDown)
    window.addEventListener('keydown', handleKeyDownForMultiSelect)
    window.addEventListener('keyup', handleKeyUpForMultiSelect)

    return () => {
      window.removeEventListener('keydown', handleKeyDown)
      window.removeEventListener('keydown', handleKeyDownForMultiSelect)
      window.removeEventListener('keyup', handleKeyUpForMultiSelect)
    }
  }, [
    actions,
    store,
    enableUndoRedo,
    enableDelete,
    enableClipboard,
    enableSelectAll,
    enableNavigation,
    enableZoom,
    enableEscape,
    onCustomKey,
  ])
}

// ============================================================================
// Hook: useSegmentDrag
// Handles drag operations for segments (move/resize)
// ============================================================================

export interface DragState {
  isDragging: boolean
  segmentId: string | null
  dragType: 'move' | 'resize-start' | 'resize-end' | null
  startX: number
  startTime: number
  originalStart: number
  originalEnd: number
}

export function useSegmentDrag(
  pixelsPerSecond: number,
  onDragStart?: (segmentId: string, dragType: DragState['dragType']) => void,
  onDragEnd?: (segmentId: string, newStart: number, newEnd: number) => void
) {
  const actions = useSegmenterActions()
  const store = useSegmenterStore()
  const dragStateRef = useRef<DragState>({
    isDragging: false,
    segmentId: null,
    dragType: null,
    startX: 0,
    startTime: 0,
    originalStart: 0,
    originalEnd: 0,
  })

  const startDrag = useCallback(
    (
      event: React.MouseEvent,
      segmentId: string,
      dragType: 'move' | 'resize-start' | 'resize-end'
    ) => {
      const segment = store.getSegmentById(segmentId)
      if (!segment) return

      event.preventDefault()
      event.stopPropagation()

      dragStateRef.current = {
        isDragging: true,
        segmentId,
        dragType,
        startX: event.clientX,
        startTime: store.viewState.playheadTime,
        originalStart: segment.start,
        originalEnd: segment.end,
      }

      store.setActiveSegment(segmentId)
      onDragStart?.(segmentId, dragType)
    },
    [store, onDragStart]
  )

  const handleDrag = useCallback(
    (event: MouseEvent) => {
      const state = dragStateRef.current
      if (!state.isDragging || !state.segmentId) return

      const deltaX = event.clientX - state.startX
      const deltaTime = deltaX / pixelsPerSecond

      let newStart = state.originalStart
      let newEnd = state.originalEnd

      switch (state.dragType) {
        case 'move':
          newStart = Math.max(0, state.originalStart + deltaTime)
          newEnd = newStart + (state.originalEnd - state.originalStart)
          break
        case 'resize-start':
          newStart = Math.max(0, Math.min(state.originalStart + deltaTime, state.originalEnd - 0.1))
          break
        case 'resize-end':
          newEnd = Math.max(state.originalStart + 0.1, state.originalEnd + deltaTime)
          break
      }

      // Clamp to duration
      const duration = store.viewState.duration
      if (duration > 0) {
        newStart = Math.min(newStart, duration)
        newEnd = Math.min(newEnd, duration)
      }

      actions.updateSegmentBounds(state.segmentId, newStart, newEnd)
    },
    [pixelsPerSecond, store, actions]
  )

  const endDrag = useCallback(() => {
    const state = dragStateRef.current
    if (!state.isDragging || !state.segmentId) return

    const segment = store.getSegmentById(state.segmentId)
    if (segment) {
      onDragEnd?.(state.segmentId, segment.start, segment.end)
    }

    store.setActiveSegment(null)

    dragStateRef.current = {
      isDragging: false,
      segmentId: null,
      dragType: null,
      startX: 0,
      startTime: 0,
      originalStart: 0,
      originalEnd: 0,
    }
  }, [store, onDragEnd])

  useEffect(() => {
    const onMouseMove = (event: MouseEvent) => handleDrag(event)
    const onMouseUp = () => endDrag()

    window.addEventListener('mousemove', onMouseMove)
    window.addEventListener('mouseup', onMouseUp)

    return () => {
      window.removeEventListener('mousemove', onMouseMove)
      window.removeEventListener('mouseup', onMouseUp)
    }
  }, [handleDrag, endDrag])

  return {
    startDrag,
    isDragging: dragStateRef.current.isDragging,
    dragState: dragStateRef.current,
  }
}

// ============================================================================
// Hook: useSegmentCreation
// Handles creating new segments by drawing
// ============================================================================

export function useSegmentCreation(
  containerRef: React.RefObject<HTMLElement>,
  pixelsPerSecond: number,
  defaultTier: string = 'gloss'
) {
  const actions = useSegmenterActions()
  const store = useSegmenterStore()
  const creationRef = useRef<{
    isCreating: boolean
    startX: number
    startTime: number
  }>({
    isCreating: false,
    startX: 0,
    startTime: 0,
  })

  const startCreation = useCallback(
    (event: React.MouseEvent) => {
      if (store.editMode !== 'draw' || !containerRef.current) return

      const rect = containerRef.current.getBoundingClientRect()
      const x = event.clientX - rect.left + store.viewState.offset
      const time = x / pixelsPerSecond

      creationRef.current = {
        isCreating: true,
        startX: event.clientX,
        startTime: Math.max(0, time),
      }
    },
    [store, pixelsPerSecond, containerRef]
  )

  const finishCreation = useCallback(
    (event: MouseEvent) => {
      if (!creationRef.current.isCreating || !containerRef.current) return

      const rect = containerRef.current.getBoundingClientRect()
      const x = event.clientX - rect.left + store.viewState.offset
      const endTime = Math.max(0, x / pixelsPerSecond)

      const startTime = creationRef.current.startTime
      const actualStart = Math.min(startTime, endTime)
      const actualEnd = Math.max(startTime, endTime)

      // Only create if segment is at least 0.05 seconds
      if (actualEnd - actualStart >= 0.05) {
        actions.addSegment(actualStart, actualEnd, defaultTier)
      }

      creationRef.current = {
        isCreating: false,
        startX: 0,
        startTime: 0,
      }
    },
    [store, pixelsPerSecond, containerRef, actions, defaultTier]
  )

  useEffect(() => {
    const onMouseUp = (event: MouseEvent) => finishCreation(event)

    window.addEventListener('mouseup', onMouseUp)
    return () => window.removeEventListener('mouseup', onMouseUp)
  }, [finishCreation])

  return {
    startCreation,
    isCreating: creationRef.current.isCreating,
    creationStartTime: creationRef.current.startTime,
  }
}

// ============================================================================
// Hook: useSegmenterSync
// Syncs segmenter state with external data sources
// ============================================================================

export function useSegmenterSync(
  groundTruthSegments?: Segment[],
  predictedSegments?: Segment[],
  duration?: number
) {
  const actions = useSegmenterActions()
  const prevGTRef = useRef<Segment[]>()
  const prevPredRef = useRef<Segment[]>()

  // Sync ground truth segments
  useEffect(() => {
    if (
      groundTruthSegments &&
      groundTruthSegments !== prevGTRef.current
    ) {
      prevGTRef.current = groundTruthSegments
      actions.setGroundTruthSegments(groundTruthSegments)
    }
  }, [groundTruthSegments, actions])

  // Sync predicted segments
  useEffect(() => {
    if (
      predictedSegments &&
      predictedSegments !== prevPredRef.current
    ) {
      prevPredRef.current = predictedSegments
      actions.setPredictedSegments(predictedSegments)
    }
  }, [predictedSegments, actions])

  // Sync duration
  useEffect(() => {
    if (duration !== undefined && duration > 0) {
      actions.setDuration(duration)
    }
  }, [duration, actions])
}

// ============================================================================
// Hook: useVisibleSegments
// Returns only segments that are visible based on current filters
// ============================================================================

export function useVisibleSegments() {
  const groundTruth = useSegmenterStore((s) => s.groundTruthSegments)
  const predicted = useSegmenterStore((s) => s.predictedSegments)
  const viewState = useSegmenterStore((s) => s.viewState)

  // Filter by tier visibility and confidence
  const filter = (segments: SegmenterSegment[]) =>
    segments.filter((s) => {
      // Check tier visibility
      if (viewState.visibleTiers.size > 0 && !viewState.visibleTiers.has(s.tier)) {
        return false
      }
      // Check confidence threshold
      if (
        viewState.minConfidenceThreshold > 0 &&
        s.confidence !== undefined &&
        s.confidence < viewState.minConfidenceThreshold
      ) {
        return false
      }
      return true
    })

  return {
    groundTruth: filter(groundTruth),
    predicted: filter(predicted),
    all: [...filter(groundTruth), ...filter(predicted)],
  }
}
