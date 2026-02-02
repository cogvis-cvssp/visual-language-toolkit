import React, { useCallback, useRef, useEffect, useState, forwardRef } from 'react'
import { cn, formatTime } from '@/lib/utils'
import type { EditableSegmentProps } from './types'

// Contrast-safe colors for segment labels with dark backgrounds
// These ensure WCAG 1.4.3 contrast ratio of at least 4.5:1
const LABEL_STYLES = {
  light: 'text-white drop-shadow-[0_1px_2px_rgba(0,0,0,0.8)]',
  dark: 'text-white drop-shadow-[0_1px_2px_rgba(0,0,0,0.8)] [text-shadow:0_1px_3px_rgba(0,0,0,0.9)]',
}

/**
 * EditableSegment Component
 *
 * Renders a single segment with drag handles for boundary editing.
 * Supports:
 * - Drag handles on left/right edges for resizing
 * - Click to select
 * - Visual feedback for selection state
 * - Full keyboard accessibility (WCAG 2.1.1, 2.4.7, 4.1.2)
 * - Proper ARIA attributes for screen readers
 */
export const EditableSegment = forwardRef<HTMLDivElement, EditableSegmentProps>(function EditableSegment({
  segment,
  duration,
  isSelected,
  isMultiSelected,
  tierColor,
  onSelect,
  onBoundaryChange,
  onBoundaryChangeStart,
  onBoundaryChangeEnd,
  showLabel = true,
  minSegmentWidth = 4,
  hasMergeError = false,
  boundaryConstraints,
}, forwardedRef) {
  const internalRef = useRef<HTMLDivElement>(null)
  // Support both internal and forwarded refs
  const containerRef = (forwardedRef as React.RefObject<HTMLDivElement>) || internalRef
  const [isDragging, setIsDragging] = useState<'start' | 'end' | null>(null)
  const [isHovered, setIsHovered] = useState(false)
  const dragStartRef = useRef<{ edge: 'start' | 'end'; initialValue: number; initialX: number } | null>(null)

  // Calculate position and width
  const left = (segment.start / duration) * 100
  const width = Math.max(((segment.end - segment.start) / duration) * 100, 0.5)
  const widthPx = containerRef.current?.parentElement?.offsetWidth
    ? (width / 100) * containerRef.current.parentElement.offsetWidth
    : 100

  // Handle drag start on edge
  const handleDragStart = useCallback(
    (e: React.MouseEvent, edge: 'start' | 'end') => {
      e.preventDefault()
      e.stopPropagation()

      setIsDragging(edge)
      dragStartRef.current = {
        edge,
        initialValue: segment[edge],
        initialX: e.clientX,
      }
      onBoundaryChangeStart(segment.id, edge)
    },
    [segment, onBoundaryChangeStart]
  )

  // Handle drag move
  useEffect(() => {
    if (!isDragging) return

    const handleMouseMove = (e: MouseEvent) => {
      if (!dragStartRef.current || !containerRef.current?.parentElement) return

      const { edge, initialValue, initialX } = dragStartRef.current
      const parentRect = containerRef.current.parentElement.getBoundingClientRect()
      const deltaX = e.clientX - initialX
      const deltaTime = (deltaX / parentRect.width) * duration

      const newValue = Math.max(0, Math.min(duration, initialValue + deltaTime))
      onBoundaryChange(segment.id, edge, newValue)
    }

    const handleMouseUp = () => {
      setIsDragging(null)
      dragStartRef.current = null
      onBoundaryChangeEnd()
    }

    window.addEventListener('mousemove', handleMouseMove)
    window.addEventListener('mouseup', handleMouseUp)

    return () => {
      window.removeEventListener('mousemove', handleMouseMove)
      window.removeEventListener('mouseup', handleMouseUp)
    }
  }, [isDragging, segment.id, duration, onBoundaryChange, onBoundaryChangeEnd])

  // Handle click selection
  const handleClick = useCallback(
    (e: React.MouseEvent) => {
      e.stopPropagation()
      const addToSelection = e.ctrlKey || e.metaKey
      const rangeSelect = e.shiftKey
      onSelect(segment.id, addToSelection, rangeSelect)
    },
    [segment.id, onSelect]
  )

  // Handle keyboard navigation (WCAG 2.1.1 - Keyboard accessible)
  const handleKeyDown = useCallback(
    (e: React.KeyboardEvent) => {
      switch (e.key) {
        case 'Enter':
        case ' ':
          // Select/activate the segment
          e.preventDefault()
          onSelect(segment.id, e.ctrlKey || e.metaKey, e.shiftKey)
          break
        case 'ArrowRight':
        case 'ArrowDown':
          // Navigate to next segment (handled by parent)
          e.preventDefault()
          // Dispatch custom event for parent to handle navigation
          containerRef.current?.dispatchEvent(
            new CustomEvent('segment-navigate', {
              bubbles: true,
              detail: { direction: 'next', segmentId: segment.id }
            })
          )
          break
        case 'ArrowLeft':
        case 'ArrowUp':
          // Navigate to previous segment (handled by parent)
          e.preventDefault()
          containerRef.current?.dispatchEvent(
            new CustomEvent('segment-navigate', {
              bubbles: true,
              detail: { direction: 'prev', segmentId: segment.id }
            })
          )
          break
        case 'Home':
          // Navigate to first segment
          e.preventDefault()
          containerRef.current?.dispatchEvent(
            new CustomEvent('segment-navigate', {
              bubbles: true,
              detail: { direction: 'first', segmentId: segment.id }
            })
          )
          break
        case 'End':
          // Navigate to last segment
          e.preventDefault()
          containerRef.current?.dispatchEvent(
            new CustomEvent('segment-navigate', {
              bubbles: true,
              detail: { direction: 'last', segmentId: segment.id }
            })
          )
          break
      }
    },
    [segment.id, onSelect, containerRef]
  )

  // Determine handle visibility
  const showHandles = isSelected || isHovered

  // Tooltip content
  const tooltipText = [
    segment.label || '(no label)',
    `${formatTime(segment.start)} - ${formatTime(segment.end)}`,
    segment.confidence !== undefined
      ? `Confidence: ${Math.round(segment.confidence * 100)}%`
      : null,
  ]
    .filter(Boolean)
    .join('\n')

  return (
    <div
      ref={containerRef}
      className={cn(
        'absolute top-0.5 bottom-0.5 cursor-pointer transition-all',
        // Focus styles (WCAG 2.4.7 - Focus Visible)
        // High contrast focus ring visible in both light and dark modes
        'group/segment outline-none',
        'focus-visible:ring-2 focus-visible:ring-blue-500 focus-visible:ring-offset-2 focus-visible:ring-offset-background',
        'focus:ring-2 focus:ring-blue-500 focus:ring-offset-2 focus:ring-offset-background',
        tierColor,
        // Selection states
        isSelected && 'ring-2 ring-white ring-offset-1 ring-offset-background z-10',
        isMultiSelected && 'ring-2 ring-white/70',
        // Hover state
        isHovered && !isSelected && 'ring-1 ring-white/50',
        // Drag state
        isDragging && 'opacity-80',
        // Dirty state indicator
        segment.isDirty && 'border-t-2 border-t-yellow-400',
        // Merge error highlight - red outline when merge validation fails
        hasMergeError && 'ring-2 ring-red-500 ring-offset-1 ring-offset-background animate-pulse',
        // Boundary constraint warning - red border when at limit
        boundaryConstraints?.atLimit && isDragging && 'border-2 border-red-500'
      )}
      style={{
        left: `${left}%`,
        width: `${width}%`,
        opacity: segment.confidence !== undefined ? 0.4 + segment.confidence * 0.6 : 0.85,
      }}
      onClick={handleClick}
      onKeyDown={handleKeyDown}
      onMouseEnter={() => setIsHovered(true)}
      onMouseLeave={() => setIsHovered(false)}
      tabIndex={0}
      // WCAG 4.1.2 - Name, Role, Value
      // Using role="option" for listbox pattern
      role="option"
      aria-selected={isSelected}
      aria-label={`Segment: ${segment.label || 'unlabeled'}, from ${formatTime(segment.start)} to ${formatTime(segment.end)}${segment.confidence !== undefined ? `, confidence ${Math.round(segment.confidence * 100)}%` : ''}${segment.isDirty ? ', unsaved changes' : ''}`}
      data-segment
      data-segment-id={segment.id}
      title={tooltipText}
    >
      {/* Left edge handle */}
      <div
        className={cn(
          'absolute left-0 top-0 bottom-0 w-2 cursor-ew-resize',
          'flex items-center justify-center',
          'transition-opacity duration-150',
          showHandles ? 'opacity-100' : 'opacity-0',
          isDragging === 'start' && 'bg-white/30',
          // Red highlight when at boundary limit
          isDragging === 'start' && boundaryConstraints?.atLimit && 'bg-red-500/40'
        )}
        onMouseDown={(e) => handleDragStart(e, 'start')}
        aria-label="Drag to adjust start time"
      >
        <div
          className={cn(
            'w-1 h-4 bg-white/70 rounded-full',
            'transition-transform duration-100',
            isDragging === 'start' && 'scale-y-125 bg-white',
            // Red handle when at boundary limit
            isDragging === 'start' && boundaryConstraints?.atLimit && 'bg-red-400'
          )}
        />
      </div>

      {/* Right edge handle */}
      <div
        className={cn(
          'absolute right-0 top-0 bottom-0 w-2 cursor-ew-resize',
          'flex items-center justify-center',
          'transition-opacity duration-150',
          showHandles ? 'opacity-100' : 'opacity-0',
          isDragging === 'end' && 'bg-white/30',
          // Red highlight when at boundary limit
          isDragging === 'end' && boundaryConstraints?.atLimit && 'bg-red-500/40'
        )}
        onMouseDown={(e) => handleDragStart(e, 'end')}
        aria-label="Drag to adjust end time"
      >
        <div
          className={cn(
            'w-1 h-4 bg-white/70 rounded-full',
            'transition-transform duration-100',
            isDragging === 'end' && 'scale-y-125 bg-white',
            // Red handle when at boundary limit
            isDragging === 'end' && boundaryConstraints?.atLimit && 'bg-red-400'
          )}
        />
      </div>

      {/* Label - WCAG 1.4.3 Contrast: enhanced contrast with text shadow */}
      {showLabel && widthPx > minSegmentWidth * 10 && (
        <span
          className={cn(
            'absolute inset-0 flex items-center justify-center',
            'text-[10px] truncate px-3 font-semibold',
            'pointer-events-none select-none',
            // High contrast text styling for accessibility
            LABEL_STYLES.dark
          )}
          // Prevent label from being read by screen readers (info is in aria-label)
          aria-hidden="true"
        >
          {segment.label}
        </span>
      )}

      {/* Selection indicator dots */}
      {isSelected && (
        <div className="absolute -top-1 left-1/2 -translate-x-1/2">
          <div className="w-1.5 h-1.5 bg-white rounded-full shadow" />
        </div>
      )}
    </div>
  )
})

EditableSegment.displayName = 'EditableSegment'

export default EditableSegment
