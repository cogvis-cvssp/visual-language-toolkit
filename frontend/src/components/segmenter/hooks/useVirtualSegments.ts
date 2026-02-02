/**
 * React hook for virtual segment rendering
 *
 * Provides an easy-to-use interface for viewport culling and
 * virtual scrolling with large segment datasets.
 */

import { useMemo, useState, useCallback, useRef, useEffect } from 'react'
import type { Segment } from '@/types'
import {
  getVisibleSegments,
  sortSegmentsByTime,
  aggregateSegments,
  calculateVirtualScroll,
  rafThrottle,
  debounce,
  PerformanceMeasurer,
  type VirtualScrollResult,
  type AggregatedSegment,
} from '../utils/performance'

// ============================================================================
// VIEWPORT CULLING HOOK
// ============================================================================

export interface UseVisibleSegmentsOptions {
  /** All segments (will be sorted internally if not already) */
  segments: Segment[]
  /** Total timeline duration in seconds */
  duration: number
  /** Current view start time in seconds */
  viewStartTime: number
  /** Current view end time in seconds */
  viewEndTime: number
  /** Container width in pixels */
  containerWidth: number
  /** Minimum pixel width for a segment to be rendered (default: 1) */
  minPixelWidth?: number
  /** Whether segments are already sorted by start time */
  presorted?: boolean
}

export interface UseVisibleSegmentsResult {
  /** Segments visible in the current viewport */
  visibleSegments: Segment[]
  /** Number of visible segments */
  visibleCount: number
  /** Total segment count */
  totalCount: number
  /** Percentage of segments rendered */
  renderPercentage: number
}

/**
 * Hook for viewport-based segment culling
 *
 * @example
 * ```tsx
 * function Timeline({ segments, zoom, scrollOffset }) {
 *   const duration = 1800 // 30 minutes
 *   const containerWidth = 800
 *
 *   // Calculate visible time range based on zoom/scroll
 *   const viewStartTime = scrollOffset / zoom
 *   const viewEndTime = viewStartTime + (containerWidth / (zoom * pixelsPerSecond))
 *
 *   const { visibleSegments, visibleCount, totalCount } = useVisibleSegments({
 *     segments,
 *     duration,
 *     viewStartTime,
 *     viewEndTime,
 *     containerWidth
 *   })
 *
 *   return (
 *     <div>
 *       <div className="stats">Rendering {visibleCount}/{totalCount}</div>
 *       {visibleSegments.map(seg => <SegmentBlock key={seg.id} segment={seg} />)}
 *     </div>
 *   )
 * }
 * ```
 */
export function useVisibleSegments(
  options: UseVisibleSegmentsOptions
): UseVisibleSegmentsResult {
  const {
    segments,
    duration,
    viewStartTime,
    viewEndTime,
    containerWidth,
    minPixelWidth = 1,
    presorted = false,
  } = options

  // Sort segments once if needed
  const sortedSegments = useMemo(() => {
    if (presorted) return segments
    return sortSegmentsByTime(segments)
  }, [segments, presorted])

  // Calculate visible segments
  const visibleSegments = useMemo(() => {
    return getVisibleSegments(sortedSegments, {
      viewStartTime,
      viewEndTime,
      duration,
      containerWidth,
      minPixelWidth,
    })
  }, [sortedSegments, viewStartTime, viewEndTime, duration, containerWidth, minPixelWidth])

  return {
    visibleSegments,
    visibleCount: visibleSegments.length,
    totalCount: segments.length,
    renderPercentage: segments.length > 0
      ? (visibleSegments.length / segments.length) * 100
      : 100,
  }
}

// ============================================================================
// VIRTUAL SCROLL HOOK
// ============================================================================

export interface UseVirtualScrollOptions {
  /** Total number of items */
  totalItems: number
  /** Height of each item in pixels */
  itemHeight: number
  /** Height of the container viewport */
  containerHeight: number
  /** Number of extra items to render above/below viewport */
  overscan?: number
}

export interface UseVirtualScrollResult extends VirtualScrollResult {
  /** Current scroll position */
  scrollTop: number
  /** Scroll event handler for the container */
  onScroll: (e: React.UIEvent<HTMLElement>) => void
  /** Ref to attach to the scrollable container */
  containerRef: React.RefObject<HTMLDivElement>
}

/**
 * Hook for virtual scrolling in segment lists
 *
 * @example
 * ```tsx
 * function SegmentList({ segments }) {
 *   const {
 *     startIndex,
 *     endIndex,
 *     offsetY,
 *     totalHeight,
 *     onScroll,
 *     containerRef
 *   } = useVirtualScroll({
 *     totalItems: segments.length,
 *     itemHeight: 32,
 *     containerHeight: 400,
 *     overscan: 5
 *   })
 *
 *   const visibleItems = segments.slice(startIndex, endIndex + 1)
 *
 *   return (
 *     <div ref={containerRef} onScroll={onScroll} style={{ height: 400, overflow: 'auto' }}>
 *       <div style={{ height: totalHeight, position: 'relative' }}>
 *         <div style={{ transform: `translateY(${offsetY}px)` }}>
 *           {visibleItems.map((seg, i) => (
 *             <SegmentRow key={startIndex + i} segment={seg} />
 *           ))}
 *         </div>
 *       </div>
 *     </div>
 *   )
 * }
 * ```
 */
export function useVirtualScroll(
  options: UseVirtualScrollOptions
): UseVirtualScrollResult {
  const { totalItems, itemHeight, containerHeight, overscan = 3 } = options

  const [scrollTop, setScrollTop] = useState(0)
  const containerRef = useRef<HTMLDivElement>(null)

  // Throttle scroll updates for performance
  const handleScroll = useMemo(
    () => rafThrottle((newScrollTop: number) => {
      setScrollTop(newScrollTop)
    }),
    []
  )

  const onScroll = useCallback((e: React.UIEvent<HTMLElement>) => {
    handleScroll(e.currentTarget.scrollTop)
  }, [handleScroll])

  const virtualScrollResult = useMemo(
    () => calculateVirtualScroll(
      { totalItems, itemHeight, containerHeight, overscan },
      scrollTop
    ),
    [totalItems, itemHeight, containerHeight, overscan, scrollTop]
  )

  return {
    ...virtualScrollResult,
    scrollTop,
    onScroll,
    containerRef,
  }
}

// ============================================================================
// SEGMENT AGGREGATION HOOK
// ============================================================================

export interface UseAggregatedSegmentsOptions {
  /** All segments */
  segments: Segment[]
  /** Total duration in seconds */
  duration: number
  /** Current zoom level (1 = 100%) */
  zoom: number
  /** Zoom threshold below which to aggregate (default: 0.5) */
  aggregationThreshold?: number
  /** Number of buckets for aggregation (default: 100) */
  bucketCount?: number
}

export interface UseAggregatedSegmentsResult {
  /** Segments to render (individual or aggregated) */
  displaySegments: Segment[] | AggregatedSegment[]
  /** Whether segments are currently aggregated */
  isAggregated: boolean
  /** Number of display items */
  displayCount: number
}

/**
 * Hook for segment aggregation at low zoom levels
 *
 * @example
 * ```tsx
 * function TimelineOverview({ segments, zoom }) {
 *   const { displaySegments, isAggregated } = useAggregatedSegments({
 *     segments,
 *     duration: 1800,
 *     zoom,
 *     aggregationThreshold: 0.5
 *   })
 *
 *   return (
 *     <div>
 *       {isAggregated && <span className="badge">Aggregated view</span>}
 *       {displaySegments.map(seg => (
 *         <SegmentBlock key={`${seg.tier}-${seg.start}`} segment={seg} />
 *       ))}
 *     </div>
 *   )
 * }
 * ```
 */
export function useAggregatedSegments(
  options: UseAggregatedSegmentsOptions
): UseAggregatedSegmentsResult {
  const {
    segments,
    duration,
    zoom,
    aggregationThreshold = 0.5,
    bucketCount = 100,
  } = options

  const isAggregated = zoom < aggregationThreshold

  const displaySegments = useMemo(() => {
    if (!isAggregated) return segments
    return aggregateSegments(segments, duration, bucketCount)
  }, [segments, duration, bucketCount, isAggregated])

  return {
    displaySegments,
    isAggregated,
    displayCount: displaySegments.length,
  }
}

// ============================================================================
// DEBOUNCED ZOOM/PAN HOOK
// ============================================================================

export interface UseDebouncedViewOptions {
  /** Initial view start time */
  initialViewStart?: number
  /** Initial view end time */
  initialViewEnd?: number
  /** Initial zoom level */
  initialZoom?: number
  /** Debounce delay for zoom (ms) */
  zoomDebounce?: number
  /** Throttle interval for pan (ms) */
  panThrottle?: number
  /** Callback when view changes (debounced) */
  onViewChange?: (viewStart: number, viewEnd: number, zoom: number) => void
}

export interface UseDebouncedViewResult {
  /** Current view start time (immediate) */
  viewStart: number
  /** Current view end time (immediate) */
  viewEnd: number
  /** Current zoom level (immediate) */
  zoom: number
  /** Debounced view start (for expensive operations) */
  debouncedViewStart: number
  /** Debounced view end (for expensive operations) */
  debouncedViewEnd: number
  /** Debounced zoom (for expensive operations) */
  debouncedZoom: number
  /** Set zoom level */
  setZoom: (zoom: number) => void
  /** Pan the view */
  pan: (delta: number) => void
  /** Set view range directly */
  setViewRange: (start: number, end: number) => void
}

/**
 * Hook for debounced zoom/pan state management
 *
 * Provides both immediate values (for UI feedback) and debounced values
 * (for expensive operations like data fetching or heavy computation).
 *
 * @example
 * ```tsx
 * function ZoomableTimeline({ segments, duration }) {
 *   const {
 *     viewStart,
 *     viewEnd,
 *     zoom,
 *     debouncedViewStart,
 *     debouncedViewEnd,
 *     setZoom,
 *     pan
 *   } = useDebouncedView({
 *     initialZoom: 1,
 *     zoomDebounce: 150,
 *     onViewChange: (start, end, z) => {
 *       // Fetch data or perform heavy computation
 *     }
 *   })
 *
 *   // Use immediate values for visual feedback
 *   const transformStyle = { transform: `scaleX(${zoom})` }
 *
 *   // Use debounced values for filtering/rendering
 *   const { visibleSegments } = useVisibleSegments({
 *     segments,
 *     viewStartTime: debouncedViewStart,
 *     viewEndTime: debouncedViewEnd,
 *     ...
 *   })
 * }
 * ```
 */
export function useDebouncedView(
  options: UseDebouncedViewOptions = {}
): UseDebouncedViewResult {
  const {
    initialViewStart = 0,
    initialViewEnd = 100,
    initialZoom = 1,
    zoomDebounce = 100,
    // panThrottle for future use
    onViewChange,
  } = options

  // Immediate state (for UI)
  const [viewStart, setViewStart] = useState(initialViewStart)
  const [viewEnd, setViewEnd] = useState(initialViewEnd)
  const [zoom, setZoomState] = useState(initialZoom)

  // Debounced state (for expensive operations)
  const [debouncedViewStart, setDebouncedViewStart] = useState(initialViewStart)
  const [debouncedViewEnd, setDebouncedViewEnd] = useState(initialViewEnd)
  const [debouncedZoom, setDebouncedZoom] = useState(initialZoom)

  // Debounced update function
  const debouncedUpdate = useMemo(
    () => debounce((start: number, end: number, z: number) => {
      setDebouncedViewStart(start)
      setDebouncedViewEnd(end)
      setDebouncedZoom(z)
      onViewChange?.(start, end, z)
    }, zoomDebounce),
    [zoomDebounce, onViewChange]
  )

  // Throttled pan
  const throttledPan = useMemo(
    () => rafThrottle((delta: number) => {
      setViewStart(prev => prev + delta)
      setViewEnd(prev => prev + delta)
    }),
    []
  )

  const setZoom = useCallback((newZoom: number) => {
    setZoomState(newZoom)
    debouncedUpdate(viewStart, viewEnd, newZoom)
  }, [viewStart, viewEnd, debouncedUpdate])

  const pan = useCallback((delta: number) => {
    throttledPan(delta)
    debouncedUpdate(viewStart + delta, viewEnd + delta, zoom)
  }, [viewStart, viewEnd, zoom, throttledPan, debouncedUpdate])

  const setViewRange = useCallback((start: number, end: number) => {
    setViewStart(start)
    setViewEnd(end)
    debouncedUpdate(start, end, zoom)
  }, [zoom, debouncedUpdate])

  return {
    viewStart,
    viewEnd,
    zoom,
    debouncedViewStart,
    debouncedViewEnd,
    debouncedZoom,
    setZoom,
    pan,
    setViewRange,
  }
}

// ============================================================================
// PERFORMANCE MONITORING HOOK
// ============================================================================

export interface UsePerformanceMonitorResult {
  /** Current FPS */
  fps: number
  /** Average render time in ms */
  avgRenderTime: number
  /** Memory usage in MB (if available) */
  memoryMB: number | null
  /** Start a render measurement */
  startMeasure: () => () => void
  /** Reset all metrics */
  reset: () => void
}

/**
 * Hook for monitoring timeline performance
 *
 * @example
 * ```tsx
 * function Timeline({ segments }) {
 *   const { fps, avgRenderTime, startMeasure } = usePerformanceMonitor()
 *
 *   useEffect(() => {
 *     const endMeasure = startMeasure()
 *     // ... render segments
 *     endMeasure()
 *   }, [segments])
 *
 *   return (
 *     <div>
 *       <div className="debug">FPS: {fps} | Render: {avgRenderTime.toFixed(2)}ms</div>
 *       {/* timeline content *\/}
 *     </div>
 *   )
 * }
 * ```
 */
export function usePerformanceMonitor(): UsePerformanceMonitorResult {
  const measurerRef = useRef<PerformanceMeasurer | null>(null)
  const [fps, setFps] = useState(0)
  const [avgRenderTime, setAvgRenderTime] = useState(0)
  const [memoryMB, setMemoryMB] = useState<number | null>(null)

  // Initialize measurer
  useEffect(() => {
    measurerRef.current = new PerformanceMeasurer()
    return () => {
      measurerRef.current = null
    }
  }, [])

  // FPS counter
  useEffect(() => {
    let frameCount = 0
    let lastTime = performance.now()
    let rafId: number

    const measureFPS = () => {
      frameCount++
      const now = performance.now()

      if (now - lastTime >= 1000) {
        setFps(frameCount)
        frameCount = 0
        lastTime = now
      }

      rafId = requestAnimationFrame(measureFPS)
    }

    rafId = requestAnimationFrame(measureFPS)
    return () => cancelAnimationFrame(rafId)
  }, [])

  const startMeasure = useCallback(() => {
    if (!measurerRef.current) {
      return () => { /* no-op */ }
    }

    const endMeasure = measurerRef.current.start()

    return () => {
      const metrics = endMeasure()
      setAvgRenderTime(measurerRef.current?.getAverageRenderTime() ?? 0)
      if (metrics.memoryMB !== undefined) {
        setMemoryMB(metrics.memoryMB)
      }
    }
  }, [])

  const reset = useCallback(() => {
    measurerRef.current?.reset()
    setFps(0)
    setAvgRenderTime(0)
    setMemoryMB(null)
  }, [])

  return {
    fps,
    avgRenderTime,
    memoryMB,
    startMeasure,
    reset,
  }
}
