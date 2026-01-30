import React, { useRef, useCallback, useEffect } from 'react'
import { cn, formatTime, getSegmentColor } from '@/lib/utils'
import type { Segment } from '@/types'

interface TimelineProps {
  duration: number
  currentTime: number
  segments?: Segment[]
  onSeek: (time: number) => void
  onSegmentClick?: (segment: Segment) => void
  selectedSegment?: Segment
  zoom?: number
  showLabels?: boolean
  tiers?: string[]
  className?: string
}

export function Timeline({
  duration,
  currentTime,
  segments = [],
  onSeek,
  onSegmentClick,
  selectedSegment,
  zoom = 1,
  showLabels = true,
  tiers,
  className,
}: TimelineProps) {
  const containerRef = useRef<HTMLDivElement>(null)
  const isDragging = useRef(false)

  // Group segments by tier
  const segmentsByTier = React.useMemo(() => {
    const grouped: Record<string, Segment[]> = {}
    const displayTiers = tiers || [...new Set(segments.map(s => s.tier))]

    displayTiers.forEach(tier => {
      grouped[tier] = segments.filter(s => s.tier === tier)
    })

    return grouped
  }, [segments, tiers])

  const handleMouseDown = useCallback((e: React.MouseEvent) => {
    isDragging.current = true
    handleSeek(e)
  }, [])

  const handleMouseMove = useCallback((e: React.MouseEvent) => {
    if (isDragging.current) {
      handleSeek(e)
    }
  }, [])

  const handleMouseUp = useCallback(() => {
    isDragging.current = false
  }, [])

  const handleSeek = useCallback((e: React.MouseEvent) => {
    if (!containerRef.current) return

    const rect = containerRef.current.getBoundingClientRect()
    const x = e.clientX - rect.left
    const percentage = Math.max(0, Math.min(1, x / rect.width))
    const time = percentage * duration
    onSeek(time)
  }, [duration, onSeek])

  useEffect(() => {
    const handleGlobalMouseUp = () => {
      isDragging.current = false
    }
    window.addEventListener('mouseup', handleGlobalMouseUp)
    return () => window.removeEventListener('mouseup', handleGlobalMouseUp)
  }, [])

  const playheadPosition = duration > 0 ? (currentTime / duration) * 100 : 0

  return (
    <div className={cn('select-none', className)}>
      {/* Time display */}
      <div className="flex justify-between text-sm text-muted-foreground mb-2">
        <span>{formatTime(currentTime)}</span>
        <span>{formatTime(duration)}</span>
      </div>

      {/* Main timeline container */}
      <div
        ref={containerRef}
        className="relative cursor-pointer"
        onMouseDown={handleMouseDown}
        onMouseMove={handleMouseMove}
        onMouseUp={handleMouseUp}
        onMouseLeave={handleMouseUp}
      >
        {/* Background track */}
        <div className="absolute inset-x-0 h-2 bg-muted rounded top-0" />

        {/* Tier tracks */}
        {Object.entries(segmentsByTier).map(([tier, tierSegments], tierIndex) => (
          <div key={tier} className="relative h-8 mt-1">
            {/* Tier label */}
            {showLabels && (
              <div className="absolute -left-2 -translate-x-full text-xs text-muted-foreground truncate max-w-[100px] pr-2">
                {tier}
              </div>
            )}

            {/* Tier track background */}
            <div className="absolute inset-0 bg-muted/50 rounded" />

            {/* Segments */}
            {tierSegments.map((segment, idx) => {
              const left = (segment.start / duration) * 100
              const width = ((segment.end - segment.start) / duration) * 100
              const isSelected = selectedSegment?.start === segment.start &&
                                 selectedSegment?.end === segment.end

              return (
                <div
                  key={`${segment.start}-${segment.end}-${idx}`}
                  className={cn(
                    'timeline-segment',
                    getSegmentColor(tier, tierIndex),
                    isSelected && 'ring-2 ring-white ring-offset-1 ring-offset-background'
                  )}
                  style={{
                    left: `${left}%`,
                    width: `${width}%`,
                  }}
                  onClick={(e) => {
                    e.stopPropagation()
                    onSegmentClick?.(segment)
                  }}
                  title={`${segment.label || 'No label'}\n${formatTime(segment.start)} - ${formatTime(segment.end)}`}
                >
                  {showLabels && width > 5 && (
                    <span className="absolute inset-0 flex items-center justify-center text-xs text-white truncate px-1">
                      {segment.label}
                    </span>
                  )}
                </div>
              )
            })}
          </div>
        ))}

        {/* Playhead */}
        <div
          className="timeline-playhead absolute top-0 bottom-0 w-0.5 bg-red-500 pointer-events-none z-20"
          style={{ left: `${playheadPosition}%` }}
        >
          <div className="absolute -top-1 left-1/2 -translate-x-1/2 w-3 h-3 bg-red-500 rounded-full" />
        </div>
      </div>

      {/* Zoom control */}
      {zoom !== 1 && (
        <div className="mt-2 text-xs text-muted-foreground">
          Zoom: {zoom.toFixed(1)}x
        </div>
      )}
    </div>
  )
}
