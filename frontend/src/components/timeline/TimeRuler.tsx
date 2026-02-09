import React, { useMemo, useCallback } from 'react'
import { cn, formatTime } from '@/lib/utils'

// ============================================================================
// Types
// ============================================================================

interface RulerMark {
  time: number
  label: string
  major: boolean
}

export interface TimeRulerProps {
  /** Visible time window start */
  viewStart: number
  /** Visible time window end */
  viewEnd: number
  /** Container width in pixels */
  containerWidth: number
  /** Click on ruler to seek */
  onSeek?: (time: number) => void
  /** A-B loop in-point (seconds) */
  loopInPoint?: number | null
  /** A-B loop out-point (seconds) */
  loopOutPoint?: number | null
  /** Additional CSS class */
  className?: string
}

// ============================================================================
// Constants
// ============================================================================

export const RULER_HEIGHT = 24

// ============================================================================
// Helpers
// ============================================================================

function generateRulerMarks(
  viewStart: number,
  viewEnd: number,
  containerWidth: number
): RulerMark[] {
  const duration = viewEnd - viewStart
  if (duration <= 0 || containerWidth <= 0) return []

  const pixelsPerSecond = containerWidth / duration

  let interval: number
  if (pixelsPerSecond > 200) {
    interval = 0.05
  } else if (pixelsPerSecond > 100) {
    interval = 0.1
  } else if (pixelsPerSecond > 50) {
    interval = 0.5
  } else if (pixelsPerSecond > 20) {
    interval = 1
  } else if (pixelsPerSecond > 10) {
    interval = 2
  } else if (pixelsPerSecond > 5) {
    interval = 5
  } else if (pixelsPerSecond > 2) {
    interval = 10
  } else {
    interval = 30
  }

  const majorInterval = interval * 5
  const marks: RulerMark[] = []
  const startTime = Math.floor(viewStart / interval) * interval

  for (let time = startTime; time <= viewEnd; time += interval) {
    if (time >= viewStart) {
      const major = Math.abs(time % majorInterval) < 0.001 || time === 0
      marks.push({
        time,
        label: formatTime(time),
        major,
      })
    }
  }

  return marks
}

// ============================================================================
// Component
// ============================================================================

export function TimeRuler({
  viewStart,
  viewEnd,
  containerWidth,
  onSeek,
  loopInPoint,
  loopOutPoint,
  className,
}: TimeRulerProps) {
  const marks = useMemo(
    () => generateRulerMarks(viewStart, viewEnd, containerWidth),
    [viewStart, viewEnd, containerWidth]
  )

  const duration = viewEnd - viewStart

  const handleClick = useCallback(
    (e: React.MouseEvent<HTMLDivElement>) => {
      if (!onSeek) return
      const rect = e.currentTarget.getBoundingClientRect()
      const x = e.clientX - rect.left
      const pct = x / rect.width
      const time = viewStart + pct * duration
      onSeek(Math.max(0, time))
    },
    [onSeek, viewStart, duration]
  )

  return (
    <div
      className={cn(
        'relative bg-background/50 border-b border-border/50 select-none',
        onSeek && 'cursor-pointer',
        className
      )}
      style={{ height: RULER_HEIGHT }}
      onClick={handleClick}
    >
      {/* A-B loop region band */}
      {loopInPoint != null && loopOutPoint != null && duration > 0 && (() => {
        const regionStart = Math.max(loopInPoint, viewStart)
        const regionEnd = Math.min(loopOutPoint, viewEnd)
        if (regionStart >= regionEnd) return null
        const leftPct = ((regionStart - viewStart) / duration) * 100
        const widthPct = ((regionEnd - regionStart) / duration) * 100
        return (
          <div
            className="absolute top-0 bottom-0 pointer-events-none"
            style={{
              left: `${leftPct}%`,
              width: `${widthPct}%`,
              background: 'rgba(34, 197, 94, 0.15)',
              borderLeft: '2px solid rgba(34, 197, 94, 0.6)',
              borderRight: '2px solid rgba(239, 68, 68, 0.6)',
            }}
          />
        )
      })()}
      {marks.map(({ time, label, major }) => {
        const position = ((time - viewStart) / duration) * 100
        return (
          <div
            key={time}
            className="absolute top-0 flex flex-col items-center"
            style={{ left: `${position}%` }}
          >
            <div
              className={cn(
                'w-px',
                major ? 'h-4 bg-muted-foreground' : 'h-2 bg-border'
              )}
            />
            {major && (
              <span className="text-[9px] text-muted-foreground mt-0.5 font-mono">
                {label}
              </span>
            )}
          </div>
        )
      })}
    </div>
  )
}

export default TimeRuler
