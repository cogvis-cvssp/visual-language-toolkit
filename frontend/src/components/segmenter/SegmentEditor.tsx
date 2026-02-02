import React, { useCallback, useEffect, useRef, useMemo, useState } from 'react'
import { cn, formatTime } from '@/lib/utils'
import { Button } from '@/components/ui/Button'
import { Tooltip } from '@/components/ui/Tooltip'
import { EditableSegment } from './EditableSegment'
import { useSegmentEditor } from './useSegmentEditor'
import { useKeyboardShortcuts, SHORTCUT_HELP } from './hooks/useKeyboardShortcuts'
import type { EditableSegmentData, SegmentEditorProps, MergeValidationError } from './types'
import { getTierStyle } from './constants'
import { useAppStore } from '@/stores/appStore'

/**
 * Convert merge validation error to user-friendly message
 */
function getMergeErrorMessage(error: MergeValidationError): string {
  if (!error) return ''
  switch (error.type) {
    case 'not_adjacent':
      return 'Cannot merge: segments are not adjacent'
    case 'different_tiers':
      return `Cannot merge: segments are on different tiers (${error.tiers.join(', ')})`
    case 'insufficient_selection':
      return 'Cannot merge: select at least 2 segments'
    default:
      return 'Cannot merge segments'
  }
}
import {
  Trash2,
  Combine,
  Scissors,
  Undo2,
  Redo2,
  Layers,
  Plus,
  Eye,
  EyeOff,
  Keyboard,
  X,
} from 'lucide-react'

/**
 * SegmentEditor Component
 *
 * A full-featured segment editing interface with:
 * - Multi-tier timeline view
 * - Drag-to-resize segment boundaries
 * - Selection system (click, Shift+click, Ctrl+click)
 * - Edit operations (delete, merge, split)
 * - Undo/redo history
 * - Keyboard shortcuts
 */
export function SegmentEditor({
  segments: initialSegments,
  duration,
  currentTime,
  onSeek,
  onSegmentsChange,
  onSelectionChange,
  readOnly = false,
  showLabels = true,
  className,
  onPlayPause,
  isPlaying,
  seekStepSmall = 0.1,
  seekStepLarge = 5,
  showShortcutsHelp: showShortcutsHelpProp = true,
  tierColors,
  // These props are available for future features
  confirmDelete: _confirmDelete = false,
  isLoading: _isLoading = false,
}: SegmentEditorProps) {
  // Mark intentionally unused props to prevent TypeScript errors
  void _confirmDelete
  void _isLoading
  const containerRef = useRef<HTMLDivElement>(null)
  const tierMenuRef = useRef<HTMLDivElement>(null)
  const isDraggingPlayhead = useRef(false)
  const [hiddenTiers, setHiddenTiers] = useState<Set<string>>(new Set())
  const [showTierMenu, setShowTierMenu] = useState(false)
  const [tierMenuFocusIndex, setTierMenuFocusIndex] = useState(0)
  const [showShortcutsModal, setShowShortcutsModal] = useState(false)
  // Delete confirmation dialog state (for future confirmDelete prop)
  const [_showDeleteConfirm, _setShowDeleteConfirm] = useState(false)
  void _showDeleteConfirm
  void _setShowDeleteConfirm
  const boundaryDragRef = useRef<{ id: string; edge: 'start' | 'end'; initialValue: number } | null>(null)

  // Notification system for user feedback
  const addNotification = useAppStore((state) => state.addNotification)

  // Handle merge validation errors with toast notifications
  const handleMergeError = useCallback(
    (error: MergeValidationError) => {
      if (error) {
        const message = getMergeErrorMessage(error)
        addNotification('warning', message, {
          title: 'Merge Failed',
        })
      }
    },
    [addNotification]
  )

  // Resolved tier style function that uses custom colors if provided
  // Currently using getTierStyle directly; this callback is prepared for future customization
  const _resolveTierStyle = useCallback(
    (tier: string) => getTierStyle(tier, tierColors),
    [tierColors]
  )
  void _resolveTierStyle

  // Initialize segment editor with merge error callback
  const {
    segments,
    selectedIds,
    canUndo,
    canRedo,
    isDragging,
    mergeError,
    mergeErrorSegmentIds,
    // Global boundary constraints available for UI feedback
    activeBoundaryConstraints: _activeBoundaryConstraints,
    select,
    selectAll,
    deselectAll,
    updateBoundary,
    deleteSelected,
    mergeSelected,
    splitAt,
    addSegment,
    undo,
    redo,
    setDragging,
    clearMergeError,
    setSegments,
    getSelectedSegments,
    getBoundaryConstraintsForSegment,
  } = useSegmentEditor({
    initialSegments,
    onChange: onSegmentsChange,
    onSelectionChange,
    onMergeError: handleMergeError,
    duration,
  })
  void _activeBoundaryConstraints // Available for future global UI feedback

  // Clear merge error after a short delay to allow animation
  useEffect(() => {
    if (mergeError) {
      const timer = setTimeout(() => {
        clearMergeError()
      }, 2000)
      return () => clearTimeout(timer)
    }
  }, [mergeError, clearMergeError])

  // Sync external segments changes
  useEffect(() => {
    setSegments(initialSegments)
  }, [initialSegments, setSegments])

  // Group segments by tier
  const segmentsByTier = useMemo(() => {
    const grouped: Record<string, EditableSegmentData[]> = {}
    const tierOrder = ['subtitle', 'translation', 'gloss', 'gloss-rh', 'gloss-lh', 'mouthing', 'sign-boundary']

    // Initialize known tiers in order
    tierOrder.forEach((tier) => {
      grouped[tier] = []
    })

    // Add segments to their tiers
    segments.forEach((seg) => {
      if (hiddenTiers.has(seg.tier)) return
      if (!grouped[seg.tier]) {
        grouped[seg.tier] = []
      }
      grouped[seg.tier].push(seg)
    })

    // Remove empty tiers and sort segments within each
    const result: Record<string, EditableSegmentData[]> = {}
    Object.entries(grouped).forEach(([tier, segs]) => {
      if (segs.length > 0) {
        result[tier] = segs.sort((a, b) => a.start - b.start)
      }
    })

    return result
  }, [segments, hiddenTiers])

  // Get all unique tiers
  const allTiers = useMemo(() => {
    const tiers = new Set(segments.map((s) => s.tier))
    return Array.from(tiers)
  }, [segments])

  // Toggle tier visibility
  const toggleTier = useCallback((tier: string) => {
    setHiddenTiers((prev) => {
      const next = new Set(prev)
      if (next.has(tier)) {
        next.delete(tier)
      } else {
        next.add(tier)
      }
      return next
    })
  }, [])

  // Handle playhead seeking
  const handleSeek = useCallback(
    (e: React.MouseEvent) => {
      if (!containerRef.current || readOnly) return
      const rect = containerRef.current.getBoundingClientRect()
      const x = e.clientX - rect.left
      const percentage = Math.max(0, Math.min(1, x / rect.width))
      onSeek(percentage * duration)
    },
    [duration, onSeek, readOnly]
  )

  const handleMouseDown = useCallback(
    (e: React.MouseEvent) => {
      // Only handle playhead drag if not clicking on a segment
      if ((e.target as HTMLElement).closest('[data-segment]')) return
      isDraggingPlayhead.current = true
      handleSeek(e)
    },
    [handleSeek]
  )

  const handleMouseMove = useCallback(
    (e: React.MouseEvent) => {
      if (isDraggingPlayhead.current) {
        handleSeek(e)
      }
    },
    [handleSeek]
  )

  const handleMouseUp = useCallback(() => {
    isDraggingPlayhead.current = false
  }, [])

  // Handle click on empty area to deselect
  const handleContainerClick = useCallback(
    (e: React.MouseEvent) => {
      // Only deselect if clicking directly on the container (not a segment)
      if (e.target === e.currentTarget || (e.target as HTMLElement).dataset.tier) {
        deselectAll()
      }
    },
    [deselectAll]
  )

  // Boundary change handlers
  const handleBoundaryChangeStart = useCallback(
    (id: string, edge: 'start' | 'end') => {
      const segment = segments.find((s) => s.id === id)
      if (segment) {
        boundaryDragRef.current = { id, edge, initialValue: segment[edge] }
        setDragging(true)
      }
    },
    [segments, setDragging]
  )

  const handleBoundaryChange = useCallback(
    (id: string, edge: 'start' | 'end', value: number) => {
      updateBoundary(id, edge, value, false)
    },
    [updateBoundary]
  )

  const handleBoundaryChangeEnd = useCallback(() => {
    if (boundaryDragRef.current) {
      const { id, edge } = boundaryDragRef.current
      const segment = segments.find((s) => s.id === id)
      if (segment) {
        // Commit the change to history
        updateBoundary(id, edge, segment[edge], true)
      }
      boundaryDragRef.current = null
    }
    setDragging(false)
  }, [segments, updateBoundary, setDragging])

  // Split at current playhead position
  const handleSplit = useCallback(() => {
    if (readOnly) return
    const selectedSegmentsList = getSelectedSegments()
    if (selectedSegmentsList.length !== 1) {
      addNotification('warning', 'Split requires exactly one selected segment', {
        title: 'Split Failed',
      })
      return
    }

    const segment = selectedSegmentsList[0]
    if (currentTime > segment.start && currentTime < segment.end) {
      splitAt(segment.id, currentTime)
    } else {
      addNotification('warning', 'Playhead must be within the selected segment to split', {
        title: 'Split Failed',
      })
    }
  }, [readOnly, getSelectedSegments, currentTime, splitAt, addNotification])

  // Add new segment at playhead
  const handleAddSegment = useCallback(() => {
    if (readOnly) return

    // Find a gap at the current time or create a small segment
    const defaultDuration = 0.5 // 500ms
    const start = Math.max(0, currentTime - defaultDuration / 2)
    const end = Math.min(duration, currentTime + defaultDuration / 2)

    addSegment({
      start,
      end,
      tier: 'gloss', // Default tier
      label: '',
    })
  }, [readOnly, currentTime, duration, addSegment])

  // Navigate to previous/next segment
  const handlePrevSegment = useCallback(() => {
    const sortedSegments = [...segments].sort((a, b) => a.start - b.start)
    // Find the segment before current time
    for (let i = sortedSegments.length - 1; i >= 0; i--) {
      if (sortedSegments[i].start < currentTime - 0.01) {
        onSeek(sortedSegments[i].start)
        return
      }
    }
    // If none found, go to start
    onSeek(0)
  }, [segments, currentTime, onSeek])

  const handleNextSegment = useCallback(() => {
    const sortedSegments = [...segments].sort((a, b) => a.start - b.start)
    // Find the segment after current time
    for (const seg of sortedSegments) {
      if (seg.start > currentTime + 0.01) {
        onSeek(seg.start)
        return
      }
    }
    // If none found, go to end
    onSeek(duration)
  }, [segments, currentTime, duration, onSeek])

  // Use the comprehensive keyboard shortcuts hook
  useKeyboardShortcuts({
    enabled: !readOnly,
    actions: {
      onDelete: deleteSelected,
      onMerge: mergeSelected,
      onSplit: handleSplit,
      onSelectAll: selectAll,
      onUndo: undo,
      onRedo: redo,
      onDeselect: deselectAll,
      onPlayPause: onPlayPause,
      onSeekBackward: () => onSeek(Math.max(0, currentTime - seekStepSmall)),
      onSeekForward: () => onSeek(Math.min(duration, currentTime + seekStepSmall)),
      onSeekBackwardLarge: () => onSeek(Math.max(0, currentTime - seekStepLarge)),
      onSeekForwardLarge: () => onSeek(Math.min(duration, currentTime + seekStepLarge)),
      onGoToStart: () => onSeek(0),
      onGoToEnd: () => onSeek(duration),
      onPrevSegment: handlePrevSegment,
      onNextSegment: handleNextSegment,
    },
  })

  // Global mouseup to end playhead dragging
  useEffect(() => {
    const handleGlobalMouseUp = () => {
      isDraggingPlayhead.current = false
    }
    window.addEventListener('mouseup', handleGlobalMouseUp)
    return () => window.removeEventListener('mouseup', handleGlobalMouseUp)
  }, [])

  // MIN-011: Focus tier menu when opened and reset focus index
  useEffect(() => {
    if (showTierMenu && tierMenuRef.current) {
      // Reset focus index when menu opens
      setTierMenuFocusIndex(0)
      // Focus the first menu item after a short delay for DOM update
      const firstButton = tierMenuRef.current.querySelector('button')
      if (firstButton) {
        setTimeout(() => firstButton.focus(), 10)
      }
    }
  }, [showTierMenu])

  // Close tier menu when clicking outside
  useEffect(() => {
    if (!showTierMenu) return

    const handleClickOutside = (e: MouseEvent) => {
      if (tierMenuRef.current && !tierMenuRef.current.contains(e.target as Node)) {
        setShowTierMenu(false)
      }
    }

    document.addEventListener('mousedown', handleClickOutside)
    return () => document.removeEventListener('mousedown', handleClickOutside)
  }, [showTierMenu])

  const playheadPosition = duration > 0 ? (currentTime / duration) * 100 : 0
  const tierCount = Object.keys(segmentsByTier).length
  const selectedCount = selectedIds.size
  const hasSelection = selectedCount > 0
  const canMerge = selectedCount >= 2
  const canSplit = selectedCount === 1 && (() => {
    const selected = getSelectedSegments()[0]
    return selected && currentTime > selected.start && currentTime < selected.end
  })()

  return (
    <div className={cn('select-none', className)}>
      {/* Toolbar */}
      <div className="flex items-center justify-between mb-2 px-1">
        <div className="flex items-center gap-2">
          {/* Time display */}
          <span className="font-mono text-xs text-muted-foreground">
            {formatTime(currentTime)} / {formatTime(duration)}
          </span>

          {/* Selection info */}
          {hasSelection && (
            <span className="text-xs text-muted-foreground">
              {selectedCount} selected
            </span>
          )}
        </div>

        <div className="flex items-center gap-1">
          {/* Edit actions */}
          {!readOnly && (
            <>
              <Tooltip content="Add segment (at playhead)">
                <Button
                  variant="ghost"
                  size="icon-sm"
                  onClick={handleAddSegment}
                  aria-label="Add segment"
                >
                  <Plus className="w-3.5 h-3.5" />
                </Button>
              </Tooltip>

              <Tooltip content="Delete selected (Del)">
                <Button
                  variant="ghost"
                  size="icon-sm"
                  onClick={deleteSelected}
                  disabled={!hasSelection}
                  aria-label="Delete selected segments"
                >
                  <Trash2 className="w-3.5 h-3.5" />
                </Button>
              </Tooltip>

              <Tooltip content="Merge selected (M)">
                <Button
                  variant="ghost"
                  size="icon-sm"
                  onClick={mergeSelected}
                  disabled={!canMerge}
                  aria-label="Merge selected segments"
                >
                  <Combine className="w-3.5 h-3.5" />
                </Button>
              </Tooltip>

              <Tooltip content="Split at playhead (S)">
                <Button
                  variant="ghost"
                  size="icon-sm"
                  onClick={handleSplit}
                  disabled={!canSplit}
                  aria-label="Split segment at playhead"
                >
                  <Scissors className="w-3.5 h-3.5" />
                </Button>
              </Tooltip>

              <div className="w-px h-4 bg-border mx-1" />

              <Tooltip content="Undo (Ctrl+Z)">
                <Button
                  variant="ghost"
                  size="icon-sm"
                  onClick={undo}
                  disabled={!canUndo}
                  aria-label="Undo"
                >
                  <Undo2 className="w-3.5 h-3.5" />
                </Button>
              </Tooltip>

              <Tooltip content="Redo (Ctrl+Y)">
                <Button
                  variant="ghost"
                  size="icon-sm"
                  onClick={redo}
                  disabled={!canRedo}
                  aria-label="Redo"
                >
                  <Redo2 className="w-3.5 h-3.5" />
                </Button>
              </Tooltip>
            </>
          )}

          <div className="w-px h-4 bg-border mx-1" />

          {/* Tier filter */}
          <div className="relative">
            <Tooltip content="Show/hide tiers">
              <Button
                variant="ghost"
                size="icon-sm"
                onClick={() => setShowTierMenu(!showTierMenu)}
                aria-label="Tier visibility"
              >
                <Layers className="w-3.5 h-3.5" />
              </Button>
            </Tooltip>

            {showTierMenu && (
              <div
                ref={tierMenuRef}
                className="absolute right-0 top-full mt-1 z-50 bg-card border rounded shadow-lg p-2 min-w-[160px]"
                role="menu"
                aria-label="Tier visibility menu"
                onKeyDown={(e) => {
                  // MIN-011: Keyboard navigation for filter menu
                  if (e.key === 'Escape') {
                    e.preventDefault()
                    setShowTierMenu(false)
                  } else if (e.key === 'ArrowDown') {
                    e.preventDefault()
                    setTierMenuFocusIndex((prev) => (prev + 1) % allTiers.length)
                  } else if (e.key === 'ArrowUp') {
                    e.preventDefault()
                    setTierMenuFocusIndex((prev) => (prev - 1 + allTiers.length) % allTiers.length)
                  } else if (e.key === 'Enter' || e.key === ' ') {
                    e.preventDefault()
                    if (allTiers[tierMenuFocusIndex]) {
                      toggleTier(allTiers[tierMenuFocusIndex])
                    }
                  } else if (e.key === 'Tab') {
                    // Close menu on Tab to allow natural focus flow
                    setShowTierMenu(false)
                  }
                }}
              >
                <div className="text-[10px] text-muted-foreground mb-1 font-medium">
                  SHOW/HIDE TIERS
                </div>
                {allTiers.map((tier, index) => {
                  const style = getTierStyle(tier)
                  const isHidden = hiddenTiers.has(tier)
                  const count = segments.filter((s) => s.tier === tier).length
                  const isFocused = index === tierMenuFocusIndex
                  return (
                    <button
                      key={tier}
                      className={cn(
                        'w-full flex items-center gap-2 px-2 py-1 text-xs rounded hover:bg-muted transition-colors',
                        'focus:outline-none focus:ring-2 focus:ring-primary focus:ring-offset-1',
                        isHidden && 'opacity-50',
                        isFocused && 'bg-muted'
                      )}
                      onClick={() => toggleTier(tier)}
                      onFocus={() => setTierMenuFocusIndex(index)}
                      role="menuitemcheckbox"
                      aria-checked={!isHidden}
                      tabIndex={isFocused ? 0 : -1}
                    >
                      {isHidden ? (
                        <EyeOff className="w-3 h-3 text-muted-foreground" />
                      ) : (
                        <Eye className="w-3 h-3" />
                      )}
                      <span className={cn('w-2 h-2 rounded-sm', style.bg)} aria-hidden="true" />
                      <span className="flex-1 text-left">{style.label}</span>
                      <span className="font-mono text-muted-foreground" aria-label={`${count} segments`}>{count}</span>
                    </button>
                  )
                })}
              </div>
            )}
          </div>

          {/* Keyboard shortcuts help */}
          {showShortcutsHelpProp && (
            <Tooltip content="Keyboard shortcuts (?)">
              <Button
                variant="ghost"
                size="icon-sm"
                onClick={() => setShowShortcutsModal(!showShortcutsModal)}
                aria-label="Keyboard shortcuts"
              >
                <Keyboard className="w-3.5 h-3.5" />
              </Button>
            </Tooltip>
          )}
        </div>
      </div>

      {/* Keyboard Shortcuts Modal */}
      {showShortcutsModal && (
        <div
          className="fixed inset-0 bg-black/50 flex items-center justify-center z-50"
          onClick={() => setShowShortcutsModal(false)}
        >
          <div
            className="bg-card border rounded-lg shadow-lg w-80 max-h-[80vh] overflow-hidden"
            onClick={(e) => e.stopPropagation()}
          >
            <div className="flex items-center justify-between p-3 border-b">
              <div className="flex items-center gap-2">
                <Keyboard className="w-4 h-4" />
                <span className="font-mono text-sm font-medium">SHORTCUTS</span>
              </div>
              <Button variant="ghost" size="icon-sm" onClick={() => setShowShortcutsModal(false)}>
                <X className="w-4 h-4" />
              </Button>
            </div>
            <div className="p-3 space-y-1.5 max-h-96 overflow-auto">
              {SHORTCUT_HELP.map(({ action, keys }) => (
                <div key={action} className="flex justify-between items-center text-xs">
                  <span className="text-muted-foreground">{action}</span>
                  <kbd className="px-1.5 py-0.5 bg-muted font-mono text-[10px] rounded">
                    {keys}
                  </kbd>
                </div>
              ))}
            </div>
          </div>
        </div>
      )}

      {/* Timeline tracks */}
      {/* Timeline tracks container - WCAG 4.1.2: listbox pattern for segment selection */}
      <div
        ref={containerRef}
        className={cn(
          'relative cursor-crosshair',
          readOnly && 'cursor-pointer'
        )}
        onMouseDown={handleMouseDown}
        onMouseMove={handleMouseMove}
        onMouseUp={handleMouseUp}
        onMouseLeave={handleMouseUp}
        onClick={handleContainerClick}
        role="listbox"
        aria-label="Timeline segments"
        aria-orientation="horizontal"
        aria-multiselectable={true}
        onKeyDown={(e) => {
          // Arrow key navigation between segments (WCAG 2.1.1)
          if (['ArrowLeft', 'ArrowRight', 'ArrowUp', 'ArrowDown', 'Home', 'End'].includes(e.key)) {
            const focusedElement = document.activeElement
            const allSegmentElements = containerRef.current?.querySelectorAll('[data-segment]')
            if (!allSegmentElements || allSegmentElements.length === 0) return
            const segmentsArray = Array.from(allSegmentElements) as HTMLElement[]
            const currentIndex = segmentsArray.findIndex((el) => el === focusedElement)
            let nextIndex = -1
            switch (e.key) {
              case 'ArrowRight':
              case 'ArrowDown':
                e.preventDefault()
                nextIndex = currentIndex < segmentsArray.length - 1 ? currentIndex + 1 : 0
                break
              case 'ArrowLeft':
              case 'ArrowUp':
                e.preventDefault()
                nextIndex = currentIndex > 0 ? currentIndex - 1 : segmentsArray.length - 1
                break
              case 'Home':
                e.preventDefault()
                nextIndex = 0
                break
              case 'End':
                e.preventDefault()
                nextIndex = segmentsArray.length - 1
                break
            }
            if (nextIndex >= 0 && segmentsArray[nextIndex]) {
              segmentsArray[nextIndex].focus()
            }
          }
        }}
      >
        {/* Background track */}
        <div className="absolute inset-x-0 h-2 bg-muted/50 rounded top-0" aria-hidden="true" />

        {/* Tier tracks */}
        {Object.entries(segmentsByTier).map(([tier, tierSegments]) => {
          const style = getTierStyle(tier)
          return (
            <div
              key={tier}
              className="relative h-7 mt-1 group"
              data-tier={tier}
              role="group"
              aria-label={`${style.label} tier with ${tierSegments.length} segments`}
            >
              {/* Tier label */}
              {showLabels && (
                <div className="absolute left-0 -translate-x-full pr-2 flex items-center gap-1 h-full" aria-hidden="true">
                  <span className={cn('w-2 h-2 rounded-sm', style.bg)} />
                  <span className="text-[10px] text-muted-foreground font-medium truncate max-w-[80px]">
                    {style.label}
                  </span>
                  <span className="text-[9px] text-muted-foreground/60 font-mono">
                    ({tierSegments.length})
                  </span>
                </div>
              )}

              {/* Tier track background */}
              <div className="absolute inset-0 bg-muted/30 rounded border border-transparent group-hover:border-muted-foreground/20 transition-colors" aria-hidden="true" />

              {/* Segments */}
              {tierSegments.map((segment) => {
                const hasMergeError = mergeErrorSegmentIds.has(segment.id)
                // Get boundary constraints for the segment being dragged
                const boundaryConstraints =
                  boundaryDragRef.current?.id === segment.id
                    ? getBoundaryConstraintsForSegment(segment.id, boundaryDragRef.current.edge)
                    : undefined

                return (
                  <EditableSegment
                    key={segment.id}
                    segment={segment}
                    duration={duration}
                    isSelected={selectedIds.has(segment.id)}
                    isMultiSelected={selectedIds.size > 1 && selectedIds.has(segment.id)}
                    tierColor={style.bg}
                    onSelect={select}
                    onBoundaryChange={handleBoundaryChange}
                    onBoundaryChangeStart={handleBoundaryChangeStart}
                    onBoundaryChangeEnd={handleBoundaryChangeEnd}
                    showLabel={showLabels}
                    hasMergeError={hasMergeError}
                    boundaryConstraints={boundaryConstraints ?? undefined}
                  />
                )
              })}
            </div>
          )
        })}

        {/* Empty state */}
        {tierCount === 0 && (
          <div className="h-16 flex items-center justify-center text-xs text-muted-foreground">
            <Layers className="w-4 h-4 mr-2 opacity-50" />
            No segments to display
          </div>
        )}

        {/* Playhead */}
        <div
          className={cn(
            'absolute top-0 w-0.5 bg-red-500 pointer-events-none z-20',
            isDragging && 'opacity-50'
          )}
          style={{
            left: `${playheadPosition}%`,
            height: `${Math.max(32, tierCount * 32 + 8)}px`,
          }}
        >
          <div className="absolute -top-1 left-1/2 -translate-x-1/2 w-3 h-3 bg-red-500 rounded-full" />
        </div>
      </div>

      {/* Tier legend (compact) */}
      {tierCount > 0 && (
        <div className="flex flex-wrap gap-2 mt-3 pt-2 border-t">
          {Object.keys(segmentsByTier).map((tier) => {
            const style = getTierStyle(tier)
            const count = segmentsByTier[tier].length
            const dirtyCount = segmentsByTier[tier].filter((s) => s.isDirty).length
            return (
              <div key={tier} className="flex items-center gap-1 text-[10px]">
                <span className={cn('w-2 h-2 rounded-sm', style.bg)} />
                <span className="text-muted-foreground">{style.label}</span>
                <span className="font-mono text-muted-foreground/60">
                  ({count})
                  {dirtyCount > 0 && (
                    <span className="text-yellow-500 ml-0.5">*{dirtyCount}</span>
                  )}
                </span>
              </div>
            )
          })}
        </div>
      )}

      {/* Keyboard shortcuts hint */}
      {!readOnly && (
        <div className="mt-2 text-[10px] text-muted-foreground">
          {hasSelection ? (
            <>
              <span className="font-mono">Del</span> delete
              {canMerge && (
                <> | <span className="font-mono">M</span> merge</>
              )}
              {canSplit && (
                <> | <span className="font-mono">S</span> split</>
              )}
              {' '}| <span className="font-mono">Ctrl+Z</span> undo
              {' '}| <span className="font-mono">Esc</span> deselect
            </>
          ) : (
            <>
              {onPlayPause && (
                <><span className="font-mono">Space</span> {isPlaying ? 'pause' : 'play'} | </>
              )}
              <span className="font-mono">{'\u2190'}/{'\u2192'}</span> seek
              {' '}| <span className="font-mono">{'\u2191'}/{'\u2193'}</span> prev/next segment
              {' '}| <span className="font-mono">?</span> shortcuts
            </>
          )}
        </div>
      )}
    </div>
  )
}

export default SegmentEditor
