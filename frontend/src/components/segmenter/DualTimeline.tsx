import React, {
  useRef,
  useCallback,
  useEffect,
  useMemo,
  useState,
  forwardRef,
  useImperativeHandle,
} from 'react'
import { cn, formatTime } from '@/lib/utils'
import { Tooltip } from '@/components/ui/Tooltip'
import {
  ZoomIn,
  ZoomOut,
  Maximize2,
  ChevronLeft,
  ChevronRight,
  GripVertical,
  Lock,
  Unlock,
} from 'lucide-react'
import { Button } from '@/components/ui/Button'
import type { Segment } from '@/types'
import { useVisibleSegments, useDebouncedView } from './hooks'
import { sortSegmentsByTime } from './utils/performance'

// ============================================================================
// Types & Interfaces
// ============================================================================

/** Segment source indicator for dual timeline */
export type SegmentSource = 'ground_truth' | 'prediction'

/** Extended segment with source tracking */
export interface DualTimelineSegment extends Segment {
  source: SegmentSource
  id?: string
}

/** Tier configuration for customization */
export interface TierConfig {
  name: string
  label: string
  color: string
  textColor?: string
  visible?: boolean
}

/** Time range for viewport */
export interface TimeRange {
  start: number
  end: number
}

/** Alignment marker for comparing segments */
export interface AlignmentMarker {
  groundTruthTime: number
  predictionTime: number
  type: 'match' | 'insertion' | 'deletion' | 'substitution'
}

/** Props for the DualTimeline component */
export interface DualTimelineProps {
  /** Total video duration in seconds */
  duration: number
  /** Current playhead time in seconds */
  currentTime: number
  /** Ground truth segments (top timeline) */
  groundTruthSegments: Segment[]
  /** AI prediction segments (bottom timeline) */
  predictionSegments: Segment[]
  /** Callback when user seeks to a time */
  onSeek: (time: number) => void
  /** Callback when a segment is clicked */
  onSegmentClick?: (segment: DualTimelineSegment) => void
  /** Callback when a segment is hovered */
  onSegmentHover?: (segment: DualTimelineSegment | null) => void
  /** Currently selected segment */
  selectedSegment?: DualTimelineSegment | null
  /** Whether to show segment labels */
  showLabels?: boolean
  /** Whether to show confidence indicators (for predictions) */
  showConfidence?: boolean
  /** Minimum confidence threshold for displaying predictions */
  minConfidence?: number
  /** Tier configurations for customization */
  tierConfigs?: TierConfig[]
  /** Alignment markers connecting related segments */
  alignmentMarkers?: AlignmentMarker[]
  /** Whether timelines are synchronized (default: true) */
  synchronized?: boolean
  /** Callback when synchronization changes */
  onSynchronizedChange?: (synchronized: boolean) => void
  /** External zoom level (1 = no zoom) */
  zoom?: number
  /** Callback when zoom changes */
  onZoomChange?: (zoom: number) => void
  /** External visible time range */
  visibleRange?: TimeRange
  /** Callback when visible range changes */
  onVisibleRangeChange?: (range: TimeRange) => void
  /** Additional class name */
  className?: string
  /** Height of each timeline track in pixels */
  trackHeight?: number
  /** Whether to show time ruler */
  showRuler?: boolean
  /** Whether to show minimap overview */
  showMinimap?: boolean
  /** Ground truth label */
  groundTruthLabel?: string
  /** Prediction label */
  predictionLabel?: string
}

/** Imperative handle for external control */
export interface DualTimelineHandle {
  zoomIn: () => void
  zoomOut: () => void
  resetZoom: () => void
  fitToView: () => void
  scrollToTime: (time: number) => void
  getVisibleRange: () => TimeRange
}

// ============================================================================
// Constants
// ============================================================================

const MIN_ZOOM = 1
const MAX_ZOOM = 50
const ZOOM_STEP = 1.2
const RULER_HEIGHT = 24
const TRACK_DEFAULT_HEIGHT = 48
const MINIMAP_HEIGHT = 32

/** Default tier colors */
const DEFAULT_TIER_COLORS: Record<string, { bg: string; text: string }> = {
  'gloss': { bg: 'bg-blue-500', text: 'text-blue-100' },
  'gloss-rh': { bg: 'bg-blue-400', text: 'text-blue-100' },
  'gloss-lh': { bg: 'bg-cyan-400', text: 'text-cyan-100' },
  'mouthing': { bg: 'bg-purple-500', text: 'text-purple-100' },
  'subtitle': { bg: 'bg-green-500', text: 'text-green-100' },
  'translation': { bg: 'bg-emerald-500', text: 'text-emerald-100' },
  'sign-boundary': { bg: 'bg-orange-500', text: 'text-orange-100' },
  'caption': { bg: 'bg-yellow-500', text: 'text-yellow-100' },
  'default': { bg: 'bg-muted-foreground', text: 'text-foreground' },
}

/** Source-specific styling */
const SOURCE_STYLES = {
  ground_truth: {
    trackBg: 'bg-emerald-950/30',
    trackBorder: 'border-emerald-800/50',
    segmentRing: 'ring-emerald-400',
    label: 'Ground Truth',
    labelColor: 'text-emerald-400',
  },
  prediction: {
    trackBg: 'bg-amber-950/30',
    trackBorder: 'border-amber-800/50',
    segmentRing: 'ring-amber-400',
    label: 'Predictions',
    labelColor: 'text-amber-400',
  },
}

// ============================================================================
// Helper Functions
// ============================================================================

function getTierColor(tier: string): { bg: string; text: string } {
  return DEFAULT_TIER_COLORS[tier] || DEFAULT_TIER_COLORS['default']
}

function generateRulerMarks(
  visibleRange: TimeRange,
  containerWidth: number
): { time: number; label: string; major: boolean }[] {
  const duration = visibleRange.end - visibleRange.start
  const pixelsPerSecond = containerWidth / duration

  // Determine appropriate interval based on zoom
  let interval: number
  if (pixelsPerSecond > 100) {
    interval = 0.1 // 100ms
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
  const marks: { time: number; label: string; major: boolean }[] = []
  const startTime = Math.floor(visibleRange.start / interval) * interval

  for (let time = startTime; time <= visibleRange.end; time += interval) {
    if (time >= visibleRange.start) {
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
// Sub-components
// ============================================================================

/** Time ruler component */
function TimeRuler({
  visibleRange,
  containerWidth,
}: {
  visibleRange: TimeRange
  containerWidth: number
}) {
  const marks = useMemo(
    () => generateRulerMarks(visibleRange, containerWidth),
    [visibleRange, containerWidth]
  )

  const duration = visibleRange.end - visibleRange.start

  return (
    <div
      className="relative h-6 bg-background/50 border-b border-border/50 select-none"
      style={{ height: RULER_HEIGHT }}
    >
      {marks.map(({ time, label, major }) => {
        const position = ((time - visibleRange.start) / duration) * 100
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

// Contrast-safe label styles for WCAG 1.4.3 compliance
const SEGMENT_LABEL_STYLES = 'text-white font-semibold drop-shadow-[0_1px_2px_rgba(0,0,0,0.8)] [text-shadow:0_1px_3px_rgba(0,0,0,0.9)]'

/** Single segment renderer with full accessibility support (WCAG 2.1.1, 2.4.7, 4.1.2) */
function SegmentBlock({
  segment,
  source,
  visibleRange,
  isSelected,
  isHovered,
  showLabel,
  showConfidence,
  onClick,
  onMouseEnter,
  onMouseLeave,
  onKeyDown,
  segmentIndex,
  totalSegments,
}: {
  segment: Segment
  source: SegmentSource
  visibleRange: TimeRange
  isSelected: boolean
  isHovered: boolean
  showLabel: boolean
  showConfidence: boolean
  onClick: () => void
  onMouseEnter: () => void
  onMouseLeave: () => void
  onKeyDown?: (e: React.KeyboardEvent) => void
  segmentIndex?: number
  totalSegments?: number
}) {
  const duration = visibleRange.end - visibleRange.start
  const left = ((segment.start - visibleRange.start) / duration) * 100
  const width = ((segment.end - segment.start) / duration) * 100
  const tierColor = getTierColor(segment.tier)
  const sourceStyle = SOURCE_STYLES[source]

  // Don't render if completely outside visible range
  if (segment.end < visibleRange.start || segment.start > visibleRange.end) {
    return null
  }

  // Clamp to visible range for rendering
  const clampedLeft = Math.max(0, left)
  const clampedWidth = Math.min(100 - clampedLeft, width + Math.min(0, left))

  if (clampedWidth <= 0) return null

  const tooltipContent = (
    <div className="space-y-1">
      <div className="font-medium">{segment.label || '(no label)'}</div>
      <div className="text-[10px] text-foreground">
        {formatTime(segment.start)} - {formatTime(segment.end)}
      </div>
      <div className="text-[10px] text-muted-foreground">Tier: {segment.tier}</div>
      {segment.confidence !== undefined && (
        <div className="text-[10px] text-muted-foreground">
          Confidence: {Math.round(segment.confidence * 100)}%
        </div>
      )}
    </div>
  )

  // Build accessible label (WCAG 4.1.2 - Name, Role, Value)
  const accessibleLabel = [
    `Segment: ${segment.label || 'unlabeled'}`,
    `from ${formatTime(segment.start)} to ${formatTime(segment.end)}`,
    `tier ${segment.tier}`,
    segment.confidence !== undefined ? `confidence ${Math.round(segment.confidence * 100)}%` : null,
    source === 'ground_truth' ? 'ground truth' : 'prediction',
    segmentIndex !== undefined && totalSegments !== undefined
      ? `${segmentIndex + 1} of ${totalSegments}`
      : null,
  ].filter(Boolean).join(', ')

  // Handle keyboard events for accessibility (WCAG 2.1.1 - Keyboard)
  const handleKeyDown = (e: React.KeyboardEvent) => {
    if (e.key === 'Enter' || e.key === ' ') {
      e.preventDefault()
      e.stopPropagation()
      onClick()
    }
    // Pass other keys to parent handler for navigation
    onKeyDown?.(e)
  }

  return (
    <Tooltip content={tooltipContent} side="top">
      <div
        className={cn(
          'absolute top-1 bottom-1 rounded cursor-pointer transition-all duration-100',
          tierColor.bg,
          'hover:brightness-110',
          // Focus styles for WCAG 2.4.7 - Focus Visible
          // High contrast focus ring visible in both light and dark modes
          'outline-none focus-visible:ring-2 focus-visible:ring-blue-500 focus-visible:ring-offset-2 focus-visible:ring-offset-background',
          'focus:ring-2 focus:ring-blue-500 focus:ring-offset-2 focus:ring-offset-background',
          isSelected && `ring-2 ${sourceStyle.segmentRing} ring-offset-1 ring-offset-background`,
          isHovered && 'brightness-125 scale-y-110'
        )}
        style={{
          left: `${clampedLeft}%`,
          width: `${clampedWidth}%`,
          opacity:
            showConfidence && segment.confidence !== undefined
              ? 0.5 + segment.confidence * 0.5
              : 0.9,
          minWidth: '2px',
        }}
        onClick={(e) => {
          e.stopPropagation()
          onClick()
        }}
        onKeyDown={handleKeyDown}
        onMouseEnter={onMouseEnter}
        onMouseLeave={onMouseLeave}
        // WCAG 2.1.1 - Keyboard: Make focusable
        tabIndex={0}
        // WCAG 4.1.2 - Name, Role, Value
        role="option"
        aria-selected={isSelected}
        aria-label={accessibleLabel}
        data-segment
        data-segment-id={`${source}-${segment.start}-${segment.end}`}
      >
        {/* Label with WCAG 1.4.3 contrast-safe styling */}
        {showLabel && clampedWidth > 3 && (
          <span
            className={cn(
              'absolute inset-0 flex items-center justify-center',
              'text-[10px] truncate px-1',
              SEGMENT_LABEL_STYLES
            )}
            // Hide from screen readers (info is in aria-label)
            aria-hidden="true"
          >
            {segment.label}
          </span>
        )}
      </div>
    </Tooltip>
  )
}

/** Timeline track for a single source (ground truth or prediction) with accessibility */
function TimelineTrack({
  source,
  segmentsByTier,
  visibleRange,
  selectedSegment,
  hoveredSegment,
  showLabels,
  showConfidence,
  trackHeight,
  label,
  onSegmentClick,
  onSegmentHover,
  onTrackClick,
}: {
  source: SegmentSource
  segmentsByTier: Record<string, Segment[]>
  visibleRange: TimeRange
  selectedSegment: DualTimelineSegment | null
  hoveredSegment: DualTimelineSegment | null
  showLabels: boolean
  showConfidence: boolean
  trackHeight: number
  label: string
  onSegmentClick: (segment: Segment) => void
  onSegmentHover: (segment: Segment | null) => void
  onTrackClick: (e: React.MouseEvent) => void
}) {
  const sourceStyle = SOURCE_STYLES[source]
  const tierNames = Object.keys(segmentsByTier)
  const trackRef = useRef<HTMLDivElement>(null)

  // Flatten all segments for keyboard navigation
  const allSegments = useMemo(() => {
    const segments: Segment[] = []
    tierNames.forEach((tier) => {
      segments.push(...segmentsByTier[tier])
    })
    return segments.sort((a, b) => a.start - b.start)
  }, [tierNames, segmentsByTier])

  // Handle arrow key navigation between segments (WCAG 2.1.1)
  const handleKeyNavigation = useCallback((e: React.KeyboardEvent) => {
    if (!trackRef.current) return

    const focusedElement = document.activeElement
    const segments = trackRef.current.querySelectorAll('[data-segment]')
    const segmentsArray = Array.from(segments) as HTMLElement[]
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
  }, [])

  return (
    <div className="relative">
      {/* Track label */}
      <div
        className={cn(
          'absolute -left-2 -translate-x-full flex items-center gap-1 h-full pr-2',
          'text-[10px] font-medium',
          sourceStyle.labelColor
        )}
        style={{ top: 0, height: tierNames.length * trackHeight + 4 }}
      >
        <GripVertical className="w-3 h-3 opacity-50" />
        <span className="writing-mode-vertical transform -rotate-180" style={{ writingMode: 'vertical-rl' }}>
          {label}
        </span>
      </div>

      {/* Tier tracks - WCAG 4.1.2: listbox role for segment container */}
      <div
        ref={trackRef}
        className={cn(
          'relative rounded-sm border overflow-hidden',
          sourceStyle.trackBg,
          sourceStyle.trackBorder
        )}
        onClick={onTrackClick}
        // WCAG 4.1.2 - Name, Role, Value: listbox container
        role="listbox"
        aria-label={`${label} segments timeline`}
        aria-orientation="horizontal"
        aria-multiselectable={false}
      >
        {tierNames.length === 0 ? (
          <div
            className="flex items-center justify-center text-xs text-muted-foreground"
            style={{ height: trackHeight }}
            role="status"
            aria-live="polite"
          >
            No segments
          </div>
        ) : (
          tierNames.map((tier) => {
            const tierSegments = segmentsByTier[tier]
            const tierColor = getTierColor(tier)
            // Calculate segment index offset for this tier
            let segmentIndexOffset = 0
            for (const t of tierNames) {
              if (t === tier) break
              segmentIndexOffset += segmentsByTier[t].length
            }
            return (
              <div
                key={tier}
                className="relative border-b border-border/30 last:border-b-0"
                style={{ height: trackHeight }}
                role="group"
                aria-label={`${tier} tier`}
              >
                {/* Tier label */}
                <div className="absolute left-1 top-0.5 z-10 flex items-center gap-1" aria-hidden="true">
                  <span
                    className={cn('w-2 h-2 rounded-sm', tierColor.bg)}
                  />
                  <span className="text-[9px] text-muted-foreground font-medium">
                    {tier}
                  </span>
                </div>

                {/* Segments */}
                {tierSegments.map((segment, idx) => (
                  <SegmentBlock
                    key={`${segment.start}-${segment.end}-${idx}`}
                    segment={segment}
                    source={source}
                    visibleRange={visibleRange}
                    isSelected={
                      selectedSegment?.source === source &&
                      selectedSegment?.start === segment.start &&
                      selectedSegment?.end === segment.end &&
                      selectedSegment?.tier === segment.tier
                    }
                    isHovered={
                      hoveredSegment?.source === source &&
                      hoveredSegment?.start === segment.start &&
                      hoveredSegment?.end === segment.end
                    }
                    showLabel={showLabels}
                    showConfidence={showConfidence}
                    onClick={() => onSegmentClick(segment)}
                    onMouseEnter={() => onSegmentHover(segment)}
                    onMouseLeave={() => onSegmentHover(null)}
                    onKeyDown={handleKeyNavigation}
                    segmentIndex={segmentIndexOffset + idx}
                    totalSegments={allSegments.length}
                  />
                ))}
              </div>
            )
          })
        )}
      </div>
    </div>
  )
}

/** Minimap overview component */
function Minimap({
  duration,
  visibleRange,
  groundTruthSegments,
  predictionSegments,
  currentTime,
  onRangeChange,
}: {
  duration: number
  visibleRange: TimeRange
  groundTruthSegments: Segment[]
  predictionSegments: Segment[]
  currentTime: number
  onRangeChange: (range: TimeRange) => void
}) {
  const containerRef = useRef<HTMLDivElement>(null)
  const isDragging = useRef(false)
  const dragStartX = useRef(0)
  const dragStartRange = useRef<TimeRange>({ start: 0, end: 0 })

  const viewportLeft = (visibleRange.start / duration) * 100
  const viewportWidth = ((visibleRange.end - visibleRange.start) / duration) * 100
  const playheadPosition = (currentTime / duration) * 100

  const handleMouseDown = useCallback(
    (e: React.MouseEvent) => {
      if (!containerRef.current) return
      isDragging.current = true
      dragStartX.current = e.clientX
      dragStartRange.current = { ...visibleRange }
      e.preventDefault()
    },
    [visibleRange]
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

      // Clamp to bounds
      if (newStart < 0) {
        newStart = 0
        newEnd = rangeDuration
      }
      if (newEnd > duration) {
        newEnd = duration
        newStart = duration - rangeDuration
      }

      onRangeChange({ start: newStart, end: newEnd })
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

  const handleClick = useCallback(
    (e: React.MouseEvent) => {
      if (!containerRef.current) return
      const rect = containerRef.current.getBoundingClientRect()
      const x = e.clientX - rect.left
      const pct = x / rect.width
      const clickTime = pct * duration

      const rangeDuration = visibleRange.end - visibleRange.start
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

      onRangeChange({ start: newStart, end: newEnd })
    },
    [duration, visibleRange, onRangeChange]
  )

  // Render simplified segment bars
  const renderSegmentBars = (segments: Segment[], yOffset: number, height: number) =>
    segments.map((seg, idx) => {
      const left = (seg.start / duration) * 100
      const width = ((seg.end - seg.start) / duration) * 100
      const tierColor = getTierColor(seg.tier)
      return (
        <div
          key={`${seg.start}-${idx}`}
          className={cn('absolute rounded-sm', tierColor.bg)}
          style={{
            left: `${left}%`,
            width: `${Math.max(width, 0.5)}%`,
            top: yOffset,
            height,
            opacity: 0.7,
          }}
        />
      )
    })

  return (
    <div
      ref={containerRef}
      className="relative bg-background/70 rounded border border-border/50 cursor-pointer"
      style={{ height: MINIMAP_HEIGHT }}
      onClick={handleClick}
    >
      {/* Ground truth segments (top half) */}
      {renderSegmentBars(groundTruthSegments, 2, MINIMAP_HEIGHT / 2 - 3)}

      {/* Prediction segments (bottom half) */}
      {renderSegmentBars(predictionSegments, MINIMAP_HEIGHT / 2 + 1, MINIMAP_HEIGHT / 2 - 3)}

      {/* Divider line */}
      <div
        className="absolute left-0 right-0 h-px bg-border"
        style={{ top: MINIMAP_HEIGHT / 2 }}
      />

      {/* Viewport indicator */}
      <div
        className="absolute top-0 bottom-0 bg-white/10 border border-white/30 rounded cursor-move"
        style={{ left: `${viewportLeft}%`, width: `${viewportWidth}%` }}
        onMouseDown={handleMouseDown}
      />

      {/* Playhead */}
      <div
        className="absolute top-0 bottom-0 w-px bg-red-500 pointer-events-none"
        style={{ left: `${playheadPosition}%` }}
      />
    </div>
  )
}

/** Playhead component */
function Playhead({
  currentTime,
  visibleRange,
  height,
}: {
  currentTime: number
  visibleRange: TimeRange
  height: number
}) {
  const duration = visibleRange.end - visibleRange.start
  const position = ((currentTime - visibleRange.start) / duration) * 100

  // Don't render if outside visible range
  if (currentTime < visibleRange.start || currentTime > visibleRange.end) {
    return null
  }

  return (
    <div
      className="absolute top-0 w-0.5 bg-red-500 pointer-events-none z-30"
      style={{ left: `${position}%`, height }}
    >
      {/* Playhead marker */}
      <div className="absolute -top-1 left-1/2 -translate-x-1/2 w-3 h-3 bg-red-500 rounded-full shadow-lg" />
      {/* Time label */}
      <div className="absolute -top-5 left-1/2 -translate-x-1/2 bg-red-500 text-white text-[9px] px-1 rounded font-mono whitespace-nowrap">
        {formatTime(currentTime)}
      </div>
    </div>
  )
}

// ============================================================================
// Main Component
// ============================================================================

export const DualTimeline = forwardRef<DualTimelineHandle, DualTimelineProps>(
  (
    {
      duration,
      currentTime,
      groundTruthSegments,
      predictionSegments,
      onSeek,
      onSegmentClick,
      onSegmentHover,
      selectedSegment = null,
      showLabels = true,
      showConfidence = true,
      minConfidence = 0,
      tierConfigs: _tierConfigs,
      alignmentMarkers,
      synchronized = true,
      onSynchronizedChange,
      zoom: externalZoom,
      onZoomChange,
      visibleRange: externalVisibleRange,
      onVisibleRangeChange,
      className,
      trackHeight = TRACK_DEFAULT_HEIGHT,
      showRuler = true,
      showMinimap = true,
      groundTruthLabel = 'Ground Truth',
      predictionLabel = 'Predictions',
    },
    ref
  ) => {
    // Reserved for future tier customization
    void _tierConfigs

    // ========================================================================
    // State
    // ========================================================================
    const containerRef = useRef<HTMLDivElement>(null)
    const timelineRef = useRef<HTMLDivElement>(null)
    const [containerWidth, setContainerWidth] = useState(0)
    const [internalZoom, setInternalZoom] = useState(1)
    const [internalVisibleRange, setInternalVisibleRange] = useState<TimeRange>({
      start: 0,
      end: duration || 1,
    })
    const [hoveredSegment, setHoveredSegment] = useState<DualTimelineSegment | null>(null)
    const [isPanning, setIsPanning] = useState(false)
    const panStartRef = useRef({ x: 0, range: { start: 0, end: 0 } })

    // Use external or internal state
    const zoom = externalZoom ?? internalZoom
    const visibleRange = externalVisibleRange ?? internalVisibleRange

    const setZoom = useCallback(
      (newZoom: number) => {
        const clampedZoom = Math.max(MIN_ZOOM, Math.min(MAX_ZOOM, newZoom))
        if (onZoomChange) {
          onZoomChange(clampedZoom)
        } else {
          setInternalZoom(clampedZoom)
        }
      },
      [onZoomChange]
    )

    const setVisibleRange = useCallback(
      (range: TimeRange) => {
        const clampedRange = {
          start: Math.max(0, range.start),
          end: Math.min(duration, range.end),
        }
        if (onVisibleRangeChange) {
          onVisibleRangeChange(clampedRange)
        } else {
          setInternalVisibleRange(clampedRange)
        }
      },
      [duration, onVisibleRangeChange]
    )

    // ========================================================================
    // Effects
    // ========================================================================

    // Update visible range when zoom changes
    useEffect(() => {
      const rangeDuration = duration / zoom
      const center = (visibleRange.start + visibleRange.end) / 2
      let newStart = center - rangeDuration / 2
      let newEnd = center + rangeDuration / 2

      if (newStart < 0) {
        newStart = 0
        newEnd = rangeDuration
      }
      if (newEnd > duration) {
        newEnd = duration
        newStart = Math.max(0, duration - rangeDuration)
      }

      setVisibleRange({ start: newStart, end: newEnd })
    }, [zoom, duration])

    // Update internal range when duration changes
    useEffect(() => {
      if (!externalVisibleRange) {
        setInternalVisibleRange({ start: 0, end: duration || 1 })
      }
    }, [duration, externalVisibleRange])

    // Observe container size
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
    // Computed Values
    // ========================================================================

    // Filter predictions by confidence
    const filteredPredictions = useMemo(() => {
      if (minConfidence <= 0) return predictionSegments
      return predictionSegments.filter(
        (seg) => seg.confidence === undefined || seg.confidence >= minConfidence
      )
    }, [predictionSegments, minConfidence])

    // Sort segments for efficient binary search during viewport culling
    const sortedGroundTruth = useMemo(
      () => sortSegmentsByTime(groundTruthSegments),
      [groundTruthSegments]
    )
    const sortedPredictions = useMemo(
      () => sortSegmentsByTime(filteredPredictions),
      [filteredPredictions]
    )

    // Use viewport culling to only render visible segments (performance optimization)
    const { visibleSegments: visibleGroundTruth } = useVisibleSegments({
      segments: sortedGroundTruth,
      duration,
      viewStartTime: visibleRange.start,
      viewEndTime: visibleRange.end,
      containerWidth: containerWidth || 800,
      minPixelWidth: 2,
      presorted: true,
    })

    const { visibleSegments: visiblePredictions } = useVisibleSegments({
      segments: sortedPredictions,
      duration,
      viewStartTime: visibleRange.start,
      viewEndTime: visibleRange.end,
      containerWidth: containerWidth || 800,
      minPixelWidth: 2,
      presorted: true,
    })

    // Group visible segments by tier (only visible ones, not all)
    const groundTruthByTier = useMemo(() => {
      const grouped: Record<string, Segment[]> = {}
      visibleGroundTruth.forEach((seg) => {
        if (!grouped[seg.tier]) grouped[seg.tier] = []
        grouped[seg.tier].push(seg)
      })
      // Already sorted by useVisibleSegments, but ensure order
      Object.values(grouped).forEach((segs) => segs.sort((a, b) => a.start - b.start))
      return grouped
    }, [visibleGroundTruth])

    const predictionsByTier = useMemo(() => {
      const grouped: Record<string, Segment[]> = {}
      visiblePredictions.forEach((seg) => {
        if (!grouped[seg.tier]) grouped[seg.tier] = []
        grouped[seg.tier].push(seg)
      })
      Object.values(grouped).forEach((segs) => segs.sort((a, b) => a.start - b.start))
      return grouped
    }, [visiblePredictions])

    // Get all tiers (from ALL segments, not just visible, to keep tier order stable)
    const allGroundTruthTiers = useMemo(() => {
      const tiers = new Set<string>()
      groundTruthSegments.forEach((seg) => tiers.add(seg.tier))
      return Array.from(tiers)
    }, [groundTruthSegments])

    const allPredictionTiers = useMemo(() => {
      const tiers = new Set<string>()
      filteredPredictions.forEach((seg) => tiers.add(seg.tier))
      return Array.from(tiers)
    }, [filteredPredictions])

    // Calculate total height using ALL tiers (not just visible) for layout stability
    const groundTruthTierCount = Math.max(1, allGroundTruthTiers.length)
    const predictionTierCount = Math.max(1, allPredictionTiers.length)
    const groundTruthHeight = groundTruthTierCount * trackHeight + 4
    const predictionHeight = predictionTierCount * trackHeight + 4
    const totalTracksHeight = groundTruthHeight + predictionHeight + 16 // 16 for gap

    // ========================================================================
    // Debounced View State for Performance
    // ========================================================================

    // Use debounced view for expensive operations
    // The hook provides debounced values that can be used for heavy computations
    // Currently the viewport culling uses immediate values for responsiveness
    // but heavy operations (like data fetching) could use debounced values
    useDebouncedView({
      initialViewStart: visibleRange.start,
      initialViewEnd: visibleRange.end,
      initialZoom: zoom,
      zoomDebounce: 50, // 50ms debounce for smooth UI
    })

    // ========================================================================
    // Event Handlers
    // ========================================================================

    const handleWheel = useCallback(
      (e: React.WheelEvent) => {
        e.preventDefault()

        if (e.ctrlKey || e.metaKey) {
          // Zoom
          const zoomFactor = e.deltaY > 0 ? 1 / ZOOM_STEP : ZOOM_STEP
          const newZoom = zoom * zoomFactor
          setZoom(newZoom)
        } else {
          // Pan horizontally
          const rangeDuration = visibleRange.end - visibleRange.start
          const panAmount = (e.deltaX + e.deltaY) * rangeDuration * 0.001
          const newStart = Math.max(0, Math.min(duration - rangeDuration, visibleRange.start + panAmount))
          setVisibleRange({
            start: newStart,
            end: newStart + rangeDuration,
          })
        }
      },
      [zoom, visibleRange, duration, setZoom, setVisibleRange]
    )

    const handleMouseDown = useCallback(
      (e: React.MouseEvent) => {
        if (e.button === 1 || (e.button === 0 && e.altKey)) {
          // Middle click or Alt+click for panning
          setIsPanning(true)
          panStartRef.current = {
            x: e.clientX,
            range: { ...visibleRange },
          }
          e.preventDefault()
        }
      },
      [visibleRange]
    )

    const handleMouseMove = useCallback(
      (e: React.MouseEvent) => {
        if (!isPanning || !containerRef.current) return

        const deltaX = e.clientX - panStartRef.current.x
        const rangeDuration = visibleRange.end - visibleRange.start
        const pxPerSecond = containerWidth / rangeDuration
        const deltaTime = -deltaX / pxPerSecond

        let newStart = panStartRef.current.range.start + deltaTime
        let newEnd = panStartRef.current.range.end + deltaTime

        if (newStart < 0) {
          newStart = 0
          newEnd = rangeDuration
        }
        if (newEnd > duration) {
          newEnd = duration
          newStart = Math.max(0, duration - rangeDuration)
        }

        setVisibleRange({ start: newStart, end: newEnd })
      },
      [isPanning, containerWidth, visibleRange, duration, setVisibleRange]
    )

    const handleMouseUp = useCallback(() => {
      setIsPanning(false)
    }, [])

    const handleTrackClick = useCallback(
      (e: React.MouseEvent) => {
        if (!timelineRef.current || isPanning) return

        const rect = timelineRef.current.getBoundingClientRect()
        const x = e.clientX - rect.left
        const pct = x / rect.width
        const time = visibleRange.start + pct * (visibleRange.end - visibleRange.start)
        onSeek(Math.max(0, Math.min(duration, time)))
      },
      [visibleRange, duration, onSeek, isPanning]
    )

    const handleSegmentClick = useCallback(
      (segment: Segment, source: SegmentSource) => {
        onSegmentClick?.({ ...segment, source })
      },
      [onSegmentClick]
    )

    const handleSegmentHover = useCallback(
      (segment: Segment | null, source: SegmentSource) => {
        if (segment) {
          const dualSegment: DualTimelineSegment = { ...segment, source }
          setHoveredSegment(dualSegment)
          onSegmentHover?.(dualSegment)
        } else {
          setHoveredSegment(null)
          onSegmentHover?.(null)
        }
      },
      [onSegmentHover]
    )

    // ========================================================================
    // Imperative Handle
    // ========================================================================

    useImperativeHandle(
      ref,
      () => ({
        zoomIn: () => setZoom(zoom * ZOOM_STEP),
        zoomOut: () => setZoom(zoom / ZOOM_STEP),
        resetZoom: () => {
          setZoom(1)
          setVisibleRange({ start: 0, end: duration })
        },
        fitToView: () => {
          // Find the extent of all segments
          const allSegments = [...groundTruthSegments, ...predictionSegments]
          if (allSegments.length === 0) {
            setZoom(1)
            setVisibleRange({ start: 0, end: duration })
            return
          }

          const minTime = Math.min(...allSegments.map((s) => s.start))
          const maxTime = Math.max(...allSegments.map((s) => s.end))
          const padding = (maxTime - minTime) * 0.05

          setVisibleRange({
            start: Math.max(0, minTime - padding),
            end: Math.min(duration, maxTime + padding),
          })
        },
        scrollToTime: (time: number) => {
          const rangeDuration = visibleRange.end - visibleRange.start
          let newStart = time - rangeDuration / 2
          let newEnd = time + rangeDuration / 2

          if (newStart < 0) {
            newStart = 0
            newEnd = rangeDuration
          }
          if (newEnd > duration) {
            newEnd = duration
            newStart = Math.max(0, duration - rangeDuration)
          }

          setVisibleRange({ start: newStart, end: newEnd })
        },
        getVisibleRange: () => visibleRange,
      }),
      [zoom, duration, visibleRange, groundTruthSegments, predictionSegments, setZoom, setVisibleRange]
    )

    // ========================================================================
    // Render
    // ========================================================================

    return (
      <div
        ref={containerRef}
        className={cn('flex flex-col gap-2 select-none', className)}
        onMouseUp={handleMouseUp}
        onMouseLeave={handleMouseUp}
      >
        {/* Toolbar */}
        <div className="flex items-center justify-between px-2">
          <div className="flex items-center gap-2">
            {/* Zoom controls */}
            <div className="flex items-center gap-1 bg-muted rounded px-1">
              <Button
                variant="ghost"
                size="icon"
                className="h-6 w-6"
                onClick={() => setZoom(zoom / ZOOM_STEP)}
                disabled={zoom <= MIN_ZOOM}
              >
                <ZoomOut className="w-3 h-3" />
              </Button>
              <span className="text-[10px] font-mono text-muted-foreground min-w-[40px] text-center">
                {zoom.toFixed(1)}x
              </span>
              <Button
                variant="ghost"
                size="icon"
                className="h-6 w-6"
                onClick={() => setZoom(zoom * ZOOM_STEP)}
                disabled={zoom >= MAX_ZOOM}
              >
                <ZoomIn className="w-3 h-3" />
              </Button>
              <Button
                variant="ghost"
                size="icon"
                className="h-6 w-6"
                onClick={() => {
                  setZoom(1)
                  setVisibleRange({ start: 0, end: duration })
                }}
              >
                <Maximize2 className="w-3 h-3" />
              </Button>
            </div>

            {/* Sync toggle */}
            {onSynchronizedChange && (
              <Button
                variant="ghost"
                size="sm"
                className={cn(
                  'h-6 px-2 text-[10px]',
                  synchronized ? 'text-emerald-400' : 'text-muted-foreground'
                )}
                onClick={() => onSynchronizedChange(!synchronized)}
              >
                {synchronized ? (
                  <Lock className="w-3 h-3 mr-1" />
                ) : (
                  <Unlock className="w-3 h-3 mr-1" />
                )}
                {synchronized ? 'Synced' : 'Independent'}
              </Button>
            )}
          </div>

          {/* Navigation */}
          <div className="flex items-center gap-1">
            <Button
              variant="ghost"
              size="icon"
              className="h-6 w-6"
              onClick={() => {
                const rangeDuration = visibleRange.end - visibleRange.start
                const step = rangeDuration * 0.25
                setVisibleRange({
                  start: Math.max(0, visibleRange.start - step),
                  end: Math.max(rangeDuration, visibleRange.end - step),
                })
              }}
            >
              <ChevronLeft className="w-4 h-4" />
            </Button>
            <span className="text-[10px] font-mono text-muted-foreground px-2">
              {formatTime(visibleRange.start)} - {formatTime(visibleRange.end)}
            </span>
            <Button
              variant="ghost"
              size="icon"
              className="h-6 w-6"
              onClick={() => {
                const rangeDuration = visibleRange.end - visibleRange.start
                const step = rangeDuration * 0.25
                setVisibleRange({
                  start: Math.min(duration - rangeDuration, visibleRange.start + step),
                  end: Math.min(duration, visibleRange.end + step),
                })
              }}
            >
              <ChevronRight className="w-4 h-4" />
            </Button>
          </div>

          {/* Stats - shows visible/total for performance insight */}
          <div className="flex items-center gap-4 text-[10px] text-muted-foreground">
            <span>
              <span className={SOURCE_STYLES.ground_truth.labelColor}>GT:</span>{' '}
              {visibleGroundTruth.length}/{groundTruthSegments.length}
            </span>
            <span>
              <span className={SOURCE_STYLES.prediction.labelColor}>Pred:</span>{' '}
              {visiblePredictions.length}/{filteredPredictions.length}
              {minConfidence > 0 && ` (>${Math.round(minConfidence * 100)}%)`}
            </span>
          </div>
        </div>

        {/* Time Ruler */}
        {showRuler && (
          <TimeRuler visibleRange={visibleRange} containerWidth={containerWidth} />
        )}

        {/* Main Timeline Area */}
        <div
          ref={timelineRef}
          className={cn(
            'relative pl-20',
            isPanning ? 'cursor-grabbing' : 'cursor-crosshair'
          )}
          onWheel={handleWheel}
          onMouseDown={handleMouseDown}
          onMouseMove={handleMouseMove}
        >
          {/* Ground Truth Track */}
          <TimelineTrack
            source="ground_truth"
            segmentsByTier={groundTruthByTier}
            visibleRange={visibleRange}
            selectedSegment={selectedSegment}
            hoveredSegment={hoveredSegment}
            showLabels={showLabels}
            showConfidence={false}
            trackHeight={trackHeight}
            label={groundTruthLabel}
            onSegmentClick={(seg) => handleSegmentClick(seg, 'ground_truth')}
            onSegmentHover={(seg) => handleSegmentHover(seg, 'ground_truth')}
            onTrackClick={handleTrackClick}
          />

          {/* Alignment Markers */}
          {alignmentMarkers && alignmentMarkers.length > 0 && (
            <svg
              className="absolute left-20 pointer-events-none"
              style={{
                top: groundTruthHeight,
                width: containerWidth - 80,
                height: 16,
              }}
            >
              {alignmentMarkers.map((marker, idx) => {
                const rangeDuration = visibleRange.end - visibleRange.start
                const gtX =
                  ((marker.groundTruthTime - visibleRange.start) / rangeDuration) *
                  (containerWidth - 80)
                const predX =
                  ((marker.predictionTime - visibleRange.start) / rangeDuration) *
                  (containerWidth - 80)

                const color =
                  marker.type === 'match'
                    ? '#22c55e'
                    : marker.type === 'substitution'
                    ? '#f59e0b'
                    : marker.type === 'insertion'
                    ? '#3b82f6'
                    : '#ef4444'

                return (
                  <line
                    key={idx}
                    x1={gtX}
                    y1={0}
                    x2={predX}
                    y2={16}
                    stroke={color}
                    strokeWidth={1}
                    strokeDasharray={marker.type === 'match' ? 'none' : '2,2'}
                    opacity={0.6}
                  />
                )
              })}
            </svg>
          )}

          {/* Gap between tracks */}
          <div className="h-4" />

          {/* Prediction Track */}
          <TimelineTrack
            source="prediction"
            segmentsByTier={predictionsByTier}
            visibleRange={visibleRange}
            selectedSegment={selectedSegment}
            hoveredSegment={hoveredSegment}
            showLabels={showLabels}
            showConfidence={showConfidence}
            trackHeight={trackHeight}
            label={predictionLabel}
            onSegmentClick={(seg) => handleSegmentClick(seg, 'prediction')}
            onSegmentHover={(seg) => handleSegmentHover(seg, 'prediction')}
            onTrackClick={handleTrackClick}
          />

          {/* Playhead (spans both tracks) */}
          <Playhead
            currentTime={currentTime}
            visibleRange={visibleRange}
            height={totalTracksHeight + (showRuler ? RULER_HEIGHT : 0)}
          />
        </div>

        {/* Minimap */}
        {showMinimap && (
          <div className="px-2 mt-2">
            <Minimap
              duration={duration}
              visibleRange={visibleRange}
              groundTruthSegments={groundTruthSegments}
              predictionSegments={filteredPredictions}
              currentTime={currentTime}
              onRangeChange={setVisibleRange}
            />
          </div>
        )}
      </div>
    )
  }
)

DualTimeline.displayName = 'DualTimeline'

export default DualTimeline
