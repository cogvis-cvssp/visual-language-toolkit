import React, { useState, useCallback, useEffect, useRef } from 'react'
import { useAnnotationStore } from '@/stores/useAnnotationStore'

// ============================================================================
// Constants
// ============================================================================

const SNAP_THRESHOLD = 0.05 // seconds
const MIN_SEGMENT_DURATION = 0.05 // 50ms minimum

// ============================================================================
// Types
// ============================================================================

export interface DrawOverlayProps {
  /** Tier name to create segments on */
  tierName: string
  /** Tier color (hex) */
  tierColor: string
  /** Visible time window start */
  viewStart: number
  /** Visible time window end */
  viewEnd: number
  /** Total timeline duration */
  duration: number
}

interface DragState {
  startTime: number
  currentTime: number
}

// ============================================================================
// Component
// ============================================================================

export function DrawOverlay({
  tierName,
  tierColor,
  viewStart,
  viewEnd,
  duration,
}: DrawOverlayProps) {
  const [drag, setDrag] = useState<DragState | null>(null)
  const overlayRef = useRef<HTMLDivElement>(null)

  const visibleDuration = viewEnd - viewStart

  /** Convert clientX to time within the view. */
  const clientXToTime = useCallback(
    (clientX: number): number => {
      if (!overlayRef.current) return 0
      const rect = overlayRef.current.getBoundingClientRect()
      const pct = Math.max(0, Math.min(1, (clientX - rect.left) / rect.width))
      return viewStart + pct * visibleDuration
    },
    [viewStart, visibleDuration]
  )

  /** Snap a time value to nearby segment boundaries. */
  const snapToNearby = useCallback(
    (time: number): number => {
      const segments = useAnnotationStore.getState().segments
      let snapped = time
      let minDist = SNAP_THRESHOLD
      for (const seg of segments) {
        const dStart = Math.abs(time - seg.start)
        if (dStart < minDist) {
          minDist = dStart
          snapped = seg.start
        }
        const dEnd = Math.abs(time - seg.end)
        if (dEnd < minDist) {
          minDist = dEnd
          snapped = seg.end
        }
      }
      return Math.max(0, Math.min(duration, snapped))
    },
    [duration]
  )

  const handleMouseDown = useCallback(
    (e: React.MouseEvent) => {
      // Only left-click, not on existing segments
      if (e.button !== 0) return
      if ((e.target as HTMLElement).closest('[data-segment]')) return

      e.preventDefault()
      e.stopPropagation()

      const time = snapToNearby(clientXToTime(e.clientX))
      setDrag({ startTime: time, currentTime: time })
    },
    [clientXToTime, snapToNearby]
  )

  // Global mousemove/mouseup while dragging
  useEffect(() => {
    if (!drag) return

    const handleMouseMove = (e: MouseEvent) => {
      const time = snapToNearby(clientXToTime(e.clientX))
      setDrag(prev => prev ? { ...prev, currentTime: time } : null)
    }

    const handleMouseUp = (e: MouseEvent) => {
      if (!drag) return

      const endTime = snapToNearby(clientXToTime(e.clientX))
      const start = Math.min(drag.startTime, endTime)
      const end = Math.max(drag.startTime, endTime)

      if (end - start >= MIN_SEGMENT_DURATION) {
        const store = useAnnotationStore.getState()
        const newId = store.addSegment({
          start,
          end,
          label: '',
          tier: tierName,
          source: 'user',
        })
        // Auto-select the new segment
        store.selectSegment(newId)
        // Dispatch focus-label event so the properties panel focuses the label input
        window.dispatchEvent(new CustomEvent('focus-label'))
      }

      setDrag(null)
    }

    const handleKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        setDrag(null)
      }
    }

    window.addEventListener('mousemove', handleMouseMove)
    window.addEventListener('mouseup', handleMouseUp)
    window.addEventListener('keydown', handleKeyDown)
    return () => {
      window.removeEventListener('mousemove', handleMouseMove)
      window.removeEventListener('mouseup', handleMouseUp)
      window.removeEventListener('keydown', handleKeyDown)
    }
  }, [drag, clientXToTime, snapToNearby, tierName])

  // Compute ghost preview position
  let ghostStyle: React.CSSProperties | null = null
  if (drag) {
    const left = Math.min(drag.startTime, drag.currentTime)
    const right = Math.max(drag.startTime, drag.currentTime)
    const leftPct = ((left - viewStart) / visibleDuration) * 100
    const widthPct = ((right - left) / visibleDuration) * 100
    ghostStyle = {
      left: `${Math.max(0, leftPct)}%`,
      width: `${Math.min(100 - Math.max(0, leftPct), widthPct)}%`,
      backgroundColor: tierColor,
      opacity: 0.3,
    }
  }

  return (
    <div
      ref={overlayRef}
      className="absolute inset-0 z-10"
      onMouseDown={handleMouseDown}
    >
      {ghostStyle && (
        <div
          className="absolute top-1 bottom-1 rounded-sm border border-dashed border-white/60 pointer-events-none"
          style={ghostStyle}
        />
      )}
    </div>
  )
}

export default DrawOverlay
