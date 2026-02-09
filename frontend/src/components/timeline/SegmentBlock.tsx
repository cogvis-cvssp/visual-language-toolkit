import React, { useCallback, useRef, useEffect, useState } from 'react'
import { cn, formatTime } from '@/lib/utils'
import { useAnnotationStore, type AnnotationSegment } from '@/stores/useAnnotationStore'

// ============================================================================
// Constants
// ============================================================================

const SNAP_THRESHOLD = 0.05 // seconds
const LABEL_STYLES = 'text-white font-semibold drop-shadow-[0_1px_2px_rgba(0,0,0,0.8)] [text-shadow:0_1px_3px_rgba(0,0,0,0.9)]'

// ============================================================================
// Types
// ============================================================================

export interface SegmentBlockProps {
  segment: AnnotationSegment
  /** Tier color (hex) */
  color: string
  /** Visible time window start */
  viewStart: number
  /** Visible time window end */
  viewEnd: number
  /** Total timeline duration */
  duration: number
  /** Whether this segment is selected */
  isSelected: boolean
  /** Whether this segment is hovered */
  isHovered: boolean
  /** Right-click context menu callback */
  onContextMenu?: (segment: AnnotationSegment, x: number, y: number) => void
}

// ============================================================================
// Component
// ============================================================================

export const SegmentBlock = React.memo(function SegmentBlock({
  segment,
  color,
  viewStart,
  viewEnd,
  duration,
  isSelected,
  isHovered,
  onContextMenu: onContextMenuProp,
}: SegmentBlockProps) {
  const store = useAnnotationStore
  const [isDragging, setIsDragging] = useState<'start' | 'end' | null>(null)
  const dragRef = useRef<{ edge: 'start' | 'end'; initialValue: number; initialX: number } | null>(null)
  const containerRef = useRef<HTMLDivElement>(null)

  const visibleDuration = viewEnd - viewStart
  const leftPct = ((segment.start - viewStart) / visibleDuration) * 100
  const widthPct = ((segment.end - segment.start) / visibleDuration) * 100

  // Clamp to viewport
  const clampedLeft = Math.max(0, leftPct)
  const clampedWidth = Math.min(100 - clampedLeft, widthPct + Math.min(0, leftPct))

  if (clampedWidth <= 0) return null

  // Determine visual state
  const isAiSource = segment.source === 'ai'
  const showHandles = isSelected || isHovered

  // Click handler with multi-select support
  const handleClick = useCallback(
    (e: React.MouseEvent) => {
      e.stopPropagation()
      const addToSelection = e.ctrlKey || e.metaKey
      store.getState().selectSegment(segment.id, addToSelection)
    },
    [segment.id]
  )

  // Keyboard handler
  const handleKeyDown = useCallback(
    (e: React.KeyboardEvent) => {
      if (e.key === 'Enter' || e.key === ' ') {
        e.preventDefault()
        e.stopPropagation()
        store.getState().selectSegment(segment.id, e.ctrlKey || e.metaKey)
      }
    },
    [segment.id]
  )

  // Hover handlers
  const handleMouseEnter = useCallback(() => {
    store.getState().setHoveredId(segment.id)
  }, [segment.id])

  const handleMouseLeave = useCallback(() => {
    store.getState().setHoveredId(null)
  }, [segment.id])

  // Context menu handler
  const handleContextMenu = useCallback(
    (e: React.MouseEvent) => {
      if (onContextMenuProp) {
        e.preventDefault()
        e.stopPropagation()
        onContextMenuProp(segment, e.clientX, e.clientY)
      }
    },
    [segment, onContextMenuProp]
  )

  // Drag-to-resize handlers
  const handleDragStart = useCallback(
    (e: React.MouseEvent, edge: 'start' | 'end') => {
      e.preventDefault()
      e.stopPropagation()
      setIsDragging(edge)
      dragRef.current = {
        edge,
        initialValue: segment[edge],
        initialX: e.clientX,
      }
    },
    [segment]
  )

  useEffect(() => {
    if (!isDragging) return

    const handleMouseMove = (e: MouseEvent) => {
      if (!dragRef.current || !containerRef.current?.parentElement) return

      const { edge, initialValue, initialX } = dragRef.current
      const parentRect = containerRef.current.parentElement.getBoundingClientRect()
      const deltaX = e.clientX - initialX
      const deltaTime = (deltaX / parentRect.width) * visibleDuration

      let newValue = initialValue + deltaTime

      // Clamp: start can't pass end, end can't pass start
      if (edge === 'start') {
        newValue = Math.max(0, Math.min(segment.end - 0.01, newValue))
      } else {
        newValue = Math.max(segment.start + 0.01, Math.min(duration, newValue))
      }

      // Snap to nearby boundaries
      const allSegments = store.getState().segments
      for (const other of allSegments) {
        if (other.id === segment.id) continue
        if (Math.abs(newValue - other.start) < SNAP_THRESHOLD) {
          newValue = other.start
          break
        }
        if (Math.abs(newValue - other.end) < SNAP_THRESHOLD) {
          newValue = other.end
          break
        }
      }

      store.getState().updateSegment(segment.id, { [edge]: newValue })
    }

    const handleMouseUp = () => {
      setIsDragging(null)
      dragRef.current = null
    }

    window.addEventListener('mousemove', handleMouseMove)
    window.addEventListener('mouseup', handleMouseUp)
    return () => {
      window.removeEventListener('mousemove', handleMouseMove)
      window.removeEventListener('mouseup', handleMouseUp)
    }
  }, [isDragging, segment.id, segment.start, segment.end, duration, visibleDuration])

  // Build accessible label
  const accessibleLabel = [
    `Segment: ${segment.label || 'unlabeled'}`,
    `from ${formatTime(segment.start)} to ${formatTime(segment.end)}`,
    `tier ${segment.tier}`,
    segment.confidence !== undefined ? `confidence ${Math.round(segment.confidence * 100)}%` : null,
    segment.source !== 'user' ? segment.source : null,
  ].filter(Boolean).join(', ')

  return (
    <div
      ref={containerRef}
      className={cn(
        'absolute top-1 bottom-1 rounded-sm cursor-pointer transition-[filter,box-shadow] duration-100',
        'hover:brightness-125 hover:z-10',
        'outline-none',
        'focus-visible:ring-2 focus-visible:ring-blue-500 focus-visible:ring-offset-1 focus-visible:ring-offset-background',
        isSelected && 'ring-2 ring-white ring-offset-1 ring-offset-background z-10',
        isHovered && !isSelected && 'ring-1 ring-white/50',
        isAiSource && 'border border-dashed border-white/40',
        isDragging && 'opacity-80'
      )}
      style={{
        left: `${clampedLeft}%`,
        width: `${clampedWidth}%`,
        backgroundColor: color,
        opacity: segment.confidence !== undefined ? 0.5 + segment.confidence * 0.5 : 0.85,
        minWidth: '2px',
      }}
      onClick={handleClick}
      onKeyDown={handleKeyDown}
      onMouseEnter={handleMouseEnter}
      onMouseLeave={handleMouseLeave}
      onContextMenu={handleContextMenu}
      tabIndex={0}
      role="option"
      aria-selected={isSelected}
      aria-label={accessibleLabel}
      data-segment
      data-segment-id={segment.id}
      title={`${segment.label || '(no label)'}\n${formatTime(segment.start)} - ${formatTime(segment.end)}`}
    >
      {/* Left resize handle */}
      <div
        className={cn(
          'absolute left-0 top-0 bottom-0 w-2 cursor-ew-resize',
          'flex items-center justify-center',
          'transition-opacity duration-150',
          showHandles ? 'opacity-100' : 'opacity-0',
          isDragging === 'start' && 'bg-white/30'
        )}
        onMouseDown={(e) => handleDragStart(e, 'start')}
        aria-label="Drag to adjust start time"
      >
        <div
          className={cn(
            'w-1 h-4 bg-white/70 rounded-full transition-transform duration-100',
            isDragging === 'start' && 'scale-y-125 bg-white'
          )}
        />
      </div>

      {/* Right resize handle */}
      <div
        className={cn(
          'absolute right-0 top-0 bottom-0 w-2 cursor-ew-resize',
          'flex items-center justify-center',
          'transition-opacity duration-150',
          showHandles ? 'opacity-100' : 'opacity-0',
          isDragging === 'end' && 'bg-white/30'
        )}
        onMouseDown={(e) => handleDragStart(e, 'end')}
        aria-label="Drag to adjust end time"
      >
        <div
          className={cn(
            'w-1 h-4 bg-white/70 rounded-full transition-transform duration-100',
            isDragging === 'end' && 'scale-y-125 bg-white'
          )}
        />
      </div>

      {/* Label */}
      {clampedWidth > 3 && (
        <span
          className={cn(
            'absolute inset-0 flex items-center justify-center',
            'text-[10px] truncate px-3 pointer-events-none select-none',
            LABEL_STYLES
          )}
          aria-hidden="true"
        >
          {segment.label}
        </span>
      )}

      {/* Selection indicator */}
      {isSelected && (
        <div className="absolute -top-1 left-1/2 -translate-x-1/2">
          <div className="w-1.5 h-1.5 bg-white rounded-full shadow" />
        </div>
      )}
    </div>
  )
})

export default SegmentBlock
