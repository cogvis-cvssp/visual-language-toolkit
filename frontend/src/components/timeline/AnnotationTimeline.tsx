import React, {
  useRef,
  useCallback,
  useEffect,
  useMemo,
  useState,
  forwardRef,
  useImperativeHandle,
} from 'react'
import { cn } from '@/lib/utils'
import { useAnnotationStore } from '@/stores/useAnnotationStore'
import { TimeRuler } from './TimeRuler'
import { TierTrack, TRACK_HEIGHT } from './TierTrack'
import { Minimap } from './Minimap'
import { Playhead } from './Playhead'
import { WaveformTrack, WAVEFORM_HEIGHT } from './WaveformTrack'

// ============================================================================
// Types
// ============================================================================

export interface AnnotationTimelineProps {
  /** Total media duration in seconds */
  duration: number
  /** Current playback time in seconds */
  currentTime: number
  /** Callback when user seeks to a time */
  onSeek: (time: number) => void
  /** Waveform peaks for audio display ([min, max] pairs) */
  waveformPeaks?: [number, number][]
  /** Whether to show the waveform track */
  showWaveform?: boolean
  /** A-B loop in point (seconds) */
  loopInPoint?: number | null
  /** A-B loop out point (seconds) */
  loopOutPoint?: number | null
  /** Additional CSS class */
  className?: string
}

export interface AnnotationTimelineHandle {
  zoomIn: () => void
  zoomOut: () => void
  resetZoom: () => void
  fitToView: () => void
  scrollToTime: (time: number) => void
}

// ============================================================================
// Constants
// ============================================================================

const MIN_ZOOM = 0.1
const MAX_ZOOM = 50
const ZOOM_STEP = 1.2
const TIER_LABEL_WIDTH = 100

// ============================================================================
// Viewport Culling (binary search)
// ============================================================================

function binarySearchStart<T extends { start: number }>(arr: T[], target: number): number {
  let lo = 0
  let hi = arr.length
  while (lo < hi) {
    const mid = (lo + hi) >>> 1
    if (arr[mid].start < target) lo = mid + 1
    else hi = mid
  }
  return lo
}

// ============================================================================
// Component
// ============================================================================

export const AnnotationTimeline = forwardRef<AnnotationTimelineHandle, AnnotationTimelineProps>(
  ({ duration, currentTime, onSeek, waveformPeaks, showWaveform, loopInPoint, loopOutPoint, className }, ref) => {
    // ========================================================================
    // Store state
    // ========================================================================
    const segments = useAnnotationStore(s => s.segments)
    const tiers = useAnnotationStore(s => s.tiers)
    const zoom = useAnnotationStore(s => s.zoom)
    const offset = useAnnotationStore(s => s.offset)
    const selectedIds = useAnnotationStore(s => s.selectedIds)
    const hoveredId = useAnnotationStore(s => s.hoveredId)
    const setZoom = useAnnotationStore(s => s.setZoom)
    const setOffset = useAnnotationStore(s => s.setOffset)
    const deselectAll = useAnnotationStore(s => s.deselectAll)

    // ========================================================================
    // Local state
    // ========================================================================
    const containerRef = useRef<HTMLDivElement>(null)
    const timelineRef = useRef<HTMLDivElement>(null)
    const [containerWidth, setContainerWidth] = useState(0)
    const [isPanning, setIsPanning] = useState(false)
    const panStartRef = useRef({ x: 0, offset: 0 })

    // ========================================================================
    // Computed: visible range
    // ========================================================================
    const visibleDuration = duration / Math.max(zoom, MIN_ZOOM)
    const viewStart = Math.max(0, Math.min(offset, duration - visibleDuration))
    const viewEnd = Math.min(duration, viewStart + visibleDuration)

    // ========================================================================
    // Visible tiers (sorted by order, filtered to visible)
    // ========================================================================
    const visibleTiers = useMemo(
      () => tiers.filter(t => t.visible).sort((a, b) => a.order - b.order),
      [tiers]
    )

    // ========================================================================
    // Viewport culling: group segments by tier, binary-search cull
    // ========================================================================
    const sortedSegmentsByTier = useMemo(() => {
      const map: Record<string, typeof segments> = {}
      for (const tier of visibleTiers) {
        map[tier.name] = []
      }
      for (const seg of segments) {
        if (map[seg.tier]) {
          map[seg.tier].push(seg)
        }
      }
      // Sort each tier's segments by start time
      for (const key of Object.keys(map)) {
        map[key].sort((a, b) => a.start - b.start)
      }
      return map
    }, [segments, visibleTiers])

    const visibleSegmentsByTier = useMemo(() => {
      const result: Record<string, typeof segments> = {}
      const buffer = visibleDuration * 0.05 // 5% buffer
      const rangeStart = viewStart - buffer
      const rangeEnd = viewEnd + buffer

      for (const [tierName, tierSegments] of Object.entries(sortedSegmentsByTier)) {
        if (tierSegments.length === 0) {
          result[tierName] = []
          continue
        }

        // Binary search for first segment that could be visible
        // We want segments where seg.end > rangeStart, so find first seg where start >= rangeStart
        // then back up to catch segments that started before but end within
        let startIdx = binarySearchStart(tierSegments, rangeStart)
        // Back up: segments before startIdx may have end > rangeStart
        while (startIdx > 0 && tierSegments[startIdx - 1].end > rangeStart) {
          startIdx--
        }

        const visible: typeof segments = []
        for (let i = startIdx; i < tierSegments.length; i++) {
          const seg = tierSegments[i]
          if (seg.start > rangeEnd) break
          if (seg.end > rangeStart) {
            visible.push(seg)
          }
        }
        result[tierName] = visible
      }
      return result
    }, [sortedSegmentsByTier, viewStart, viewEnd, visibleDuration])

    // ========================================================================
    // Layout
    // ========================================================================
    const waveformVisible = showWaveform && waveformPeaks && waveformPeaks.length > 0
    const tracksHeight = visibleTiers.length * TRACK_HEIGHT + (waveformVisible ? WAVEFORM_HEIGHT : 0)

    // ========================================================================
    // ResizeObserver
    // ========================================================================
    useEffect(() => {
      if (!containerRef.current) return
      const observer = new ResizeObserver((entries) => {
        for (const entry of entries) {
          setContainerWidth(entry.contentRect.width)
        }
      })
      observer.observe(containerRef.current)
      return () => observer.disconnect()
    }, [])

    // ========================================================================
    // Zoom/Pan handlers
    // ========================================================================
    const handleWheel = useCallback(
      (e: React.WheelEvent) => {
        e.preventDefault()

        if (e.shiftKey || e.deltaX !== 0) {
          // Pan horizontally
          const panAmount = (e.deltaX || e.deltaY) * visibleDuration * 0.001
          setOffset(Math.max(0, Math.min(duration - visibleDuration, offset + panAmount)))
        } else {
          // Zoom centered on cursor
          const zoomFactor = e.deltaY > 0 ? 1 / ZOOM_STEP : ZOOM_STEP
          const newZoom = Math.max(MIN_ZOOM, Math.min(MAX_ZOOM, zoom * zoomFactor))

          // Zoom toward cursor position
          if (timelineRef.current) {
            const rect = timelineRef.current.getBoundingClientRect()
            const x = e.clientX - rect.left - TIER_LABEL_WIDTH
            const pct = Math.max(0, x / (rect.width - TIER_LABEL_WIDTH))
            const cursorTime = viewStart + pct * visibleDuration

            const newVisibleDuration = duration / newZoom
            const newOffset = cursorTime - pct * newVisibleDuration
            setZoom(newZoom)
            setOffset(Math.max(0, Math.min(duration - newVisibleDuration, newOffset)))
          } else {
            setZoom(newZoom)
          }
        }
      },
      [zoom, offset, duration, visibleDuration, viewStart, setZoom, setOffset]
    )

    const handleMouseDown = useCallback(
      (e: React.MouseEvent) => {
        if (e.button === 1 || (e.button === 0 && e.altKey)) {
          setIsPanning(true)
          panStartRef.current = { x: e.clientX, offset }
          e.preventDefault()
        }
      },
      [offset]
    )

    const handleMouseMove = useCallback(
      (e: React.MouseEvent) => {
        if (!isPanning || !timelineRef.current) return
        const deltaX = e.clientX - panStartRef.current.x
        const trackWidth = timelineRef.current.getBoundingClientRect().width - TIER_LABEL_WIDTH
        const deltaTime = -(deltaX / trackWidth) * visibleDuration
        const newOffset = panStartRef.current.offset + deltaTime
        setOffset(Math.max(0, Math.min(duration - visibleDuration, newOffset)))
      },
      [isPanning, visibleDuration, duration, setOffset]
    )

    const handleMouseUp = useCallback(() => {
      setIsPanning(false)
    }, [])

    // Click on empty area -> seek + deselect
    const handleBackgroundClick = useCallback(
      (e: React.MouseEvent) => {
        // Only on the background, not on segments or tier labels
        if ((e.target as HTMLElement).closest('[data-segment]')) return
        if ((e.target as HTMLElement).closest('[data-tier-label]')) return
        deselectAll()
      },
      [deselectAll]
    )

    // ========================================================================
    // Minimap range change
    // ========================================================================
    const handleMinimapRangeChange = useCallback(
      (start: number, end: number) => {
        const newZoom = duration / (end - start)
        setZoom(Math.max(MIN_ZOOM, Math.min(MAX_ZOOM, newZoom)))
        setOffset(Math.max(0, start))
      },
      [duration, setZoom, setOffset]
    )

    // ========================================================================
    // Imperative handle
    // ========================================================================
    useImperativeHandle(
      ref,
      () => ({
        zoomIn: () => setZoom(Math.min(MAX_ZOOM, zoom * ZOOM_STEP)),
        zoomOut: () => setZoom(Math.max(MIN_ZOOM, zoom / ZOOM_STEP)),
        resetZoom: () => {
          setZoom(1)
          setOffset(0)
        },
        fitToView: () => {
          if (segments.length === 0) {
            setZoom(1)
            setOffset(0)
            return
          }
          const minTime = Math.min(...segments.map(s => s.start))
          const maxTime = Math.max(...segments.map(s => s.end))
          const padding = (maxTime - minTime) * 0.05
          const fitStart = Math.max(0, minTime - padding)
          const fitEnd = Math.min(duration, maxTime + padding)
          const fitZoom = duration / (fitEnd - fitStart)
          setZoom(Math.max(MIN_ZOOM, Math.min(MAX_ZOOM, fitZoom)))
          setOffset(fitStart)
        },
        scrollToTime: (time: number) => {
          const newOffset = time - visibleDuration / 2
          setOffset(Math.max(0, Math.min(duration - visibleDuration, newOffset)))
        },
      }),
      [zoom, duration, segments, visibleDuration, setZoom, setOffset]
    )

    // ========================================================================
    // Render
    // ========================================================================
    return (
      <div
        ref={containerRef}
        className={cn('flex flex-col select-none', className)}
        onMouseUp={handleMouseUp}
        onMouseLeave={handleMouseUp}
      >
        {/* Main timeline area */}
        <div
          ref={timelineRef}
          className={cn(
            'relative',
            isPanning ? 'cursor-grabbing' : 'cursor-default'
          )}
          onWheel={handleWheel}
          onMouseDown={handleMouseDown}
          onMouseMove={handleMouseMove}
          onClick={handleBackgroundClick}
        >
          {/* Time ruler */}
          <div style={{ paddingLeft: TIER_LABEL_WIDTH }}>
            <TimeRuler
              viewStart={viewStart}
              viewEnd={viewEnd}
              containerWidth={Math.max(0, containerWidth - TIER_LABEL_WIDTH)}
              onSeek={onSeek}
              loopInPoint={loopInPoint}
              loopOutPoint={loopOutPoint}
            />
          </div>

          {/* Waveform track (above tier tracks) */}
          {waveformVisible && (
            <div style={{ paddingLeft: TIER_LABEL_WIDTH }}>
              <WaveformTrack
                peaks={waveformPeaks!}
                duration={duration}
                viewStart={viewStart}
                viewEnd={viewEnd}
              />
            </div>
          )}

          {/* Tier tracks */}
          <div className="relative">
            {visibleTiers.map((tier, index) => (
              <TierTrack
                key={tier.id}
                tier={tier}
                segments={visibleSegmentsByTier[tier.name] || []}
                viewStart={viewStart}
                viewEnd={viewEnd}
                duration={duration}
                selectedIds={selectedIds}
                hoveredId={hoveredId}
                isActive={tier.active}
                onSeek={onSeek}
                index={index}
              />
            ))}

            {/* Playhead overlaid on tracks */}
            <div
              className="absolute top-0 pointer-events-none"
              style={{
                left: TIER_LABEL_WIDTH,
                right: 0,
                height: tracksHeight,
              }}
            >
              <Playhead
                currentTime={currentTime}
                viewStart={viewStart}
                viewEnd={viewEnd}
                height={tracksHeight}
              />
            </div>
          </div>

          {/* Empty state */}
          {visibleTiers.length === 0 && (
            <div className="flex items-center justify-center h-24 text-xs text-muted-foreground font-mono">
              No visible tiers
            </div>
          )}
        </div>

        {/* Minimap */}
        <div className="mt-2 px-1">
          <Minimap
            duration={duration}
            viewStart={viewStart}
            viewEnd={viewEnd}
            segments={segments}
            tiers={tiers}
            currentTime={currentTime}
            onRangeChange={handleMinimapRangeChange}
          />
        </div>
      </div>
    )
  }
)

AnnotationTimeline.displayName = 'AnnotationTimeline'

export default AnnotationTimeline
