import React, { useRef, useCallback, useEffect, useMemo } from 'react'
import { cn } from '@/lib/utils'
import type { AnnotationSegment, TierConfig } from '@/stores/useAnnotationStore'

// ============================================================================
// Constants
// ============================================================================

export const MINIMAP_HEIGHT = 32

// ============================================================================
// Types
// ============================================================================

export interface MinimapProps {
  /** Total timeline duration */
  duration: number
  /** Visible window start */
  viewStart: number
  /** Visible window end */
  viewEnd: number
  /** All segments */
  segments: AnnotationSegment[]
  /** Tier configs for color lookup */
  tiers: TierConfig[]
  /** Current playhead time */
  currentTime: number
  /** Callback when viewport is dragged to new range */
  onRangeChange: (start: number, end: number) => void
  /** Additional CSS class */
  className?: string
}

// ============================================================================
// Component
// ============================================================================

export function Minimap({
  duration,
  viewStart,
  viewEnd,
  segments,
  tiers,
  currentTime,
  onRangeChange,
  className,
}: MinimapProps) {
  const containerRef = useRef<HTMLDivElement>(null)
  const isDragging = useRef(false)
  const dragStartX = useRef(0)
  const dragStartRange = useRef({ start: 0, end: 0 })

  // Build tier color map
  const tierColorMap = useMemo(() => {
    const map: Record<string, string> = {}
    for (const tier of tiers) {
      map[tier.name] = tier.color
    }
    return map
  }, [tiers])

  const viewportLeft = duration > 0 ? (viewStart / duration) * 100 : 0
  const viewportWidth = duration > 0 ? ((viewEnd - viewStart) / duration) * 100 : 100
  const playheadPosition = duration > 0 ? (currentTime / duration) * 100 : 0

  // Viewport drag
  const handleViewportMouseDown = useCallback(
    (e: React.MouseEvent) => {
      isDragging.current = true
      dragStartX.current = e.clientX
      dragStartRange.current = { start: viewStart, end: viewEnd }
      e.preventDefault()
      e.stopPropagation()
    },
    [viewStart, viewEnd]
  )

  useEffect(() => {
    const handleMouseMove = (e: MouseEvent) => {
      if (!isDragging.current || !containerRef.current) return

      const rect = containerRef.current.getBoundingClientRect()
      const deltaX = e.clientX - dragStartX.current
      const deltaPct = deltaX / rect.width
      const deltaTime = deltaPct * duration

      const rangeDuration = dragStartRange.current.end - dragStartRange.current.start
      let newStart = dragStartRange.current.start + deltaTime
      let newEnd = dragStartRange.current.end + deltaTime

      if (newStart < 0) {
        newStart = 0
        newEnd = rangeDuration
      }
      if (newEnd > duration) {
        newEnd = duration
        newStart = duration - rangeDuration
      }

      onRangeChange(newStart, newEnd)
    }

    const handleMouseUp = () => {
      isDragging.current = false
    }

    window.addEventListener('mousemove', handleMouseMove)
    window.addEventListener('mouseup', handleMouseUp)
    return () => {
      window.removeEventListener('mousemove', handleMouseMove)
      window.removeEventListener('mouseup', handleMouseUp)
    }
  }, [duration, onRangeChange])

  // Click to center viewport
  const handleClick = useCallback(
    (e: React.MouseEvent) => {
      if (!containerRef.current) return
      const rect = containerRef.current.getBoundingClientRect()
      const x = e.clientX - rect.left
      const pct = x / rect.width
      const clickTime = pct * duration

      const rangeDuration = viewEnd - viewStart
      let newStart = clickTime - rangeDuration / 2
      let newEnd = clickTime + rangeDuration / 2

      if (newStart < 0) {
        newStart = 0
        newEnd = rangeDuration
      }
      if (newEnd > duration) {
        newEnd = duration
        newStart = Math.max(0, duration - rangeDuration)
      }

      onRangeChange(newStart, newEnd)
    },
    [duration, viewStart, viewEnd, onRangeChange]
  )

  return (
    <div
      ref={containerRef}
      className={cn(
        'relative bg-background/70 rounded border border-border/50 cursor-pointer',
        className
      )}
      style={{ height: MINIMAP_HEIGHT }}
      onClick={handleClick}
    >
      {/* Segment bars */}
      {segments.map((seg, idx) => {
        const left = (seg.start / duration) * 100
        const width = ((seg.end - seg.start) / duration) * 100
        const color = tierColorMap[seg.tier] || '#666'
        return (
          <div
            key={`${seg.id}-${idx}`}
            className="absolute top-1 bottom-1 rounded-sm"
            style={{
              left: `${left}%`,
              width: `${Math.max(width, 0.3)}%`,
              backgroundColor: color,
              opacity: 0.6,
            }}
          />
        )
      })}

      {/* Viewport indicator */}
      <div
        className="absolute top-0 bottom-0 bg-white/10 border border-white/30 rounded cursor-move"
        style={{ left: `${viewportLeft}%`, width: `${viewportWidth}%` }}
        onMouseDown={handleViewportMouseDown}
      />

      {/* Playhead */}
      <div
        className="absolute top-0 bottom-0 w-px bg-red-500 pointer-events-none"
        style={{ left: `${playheadPosition}%` }}
      />
    </div>
  )
}

export default Minimap
