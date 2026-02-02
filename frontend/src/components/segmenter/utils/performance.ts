/**
 * Performance utilities for the Segmentation Tool
 *
 * This module provides utilities for optimizing timeline rendering
 * with large annotation datasets (1000-10000+ segments).
 */

import type { Segment } from '@/types'

// ============================================================================
// VIRTUALIZATION UTILITIES
// ============================================================================

/**
 * Configuration for virtual scrolling
 */
export interface VirtualScrollConfig {
  /** Total number of items */
  totalItems: number
  /** Height of each item in pixels */
  itemHeight: number
  /** Height of the container viewport */
  containerHeight: number
  /** Number of extra items to render above/below viewport (buffer) */
  overscan?: number
}

/**
 * Result from virtual scroll calculation
 */
export interface VirtualScrollResult {
  /** Index of first visible item */
  startIndex: number
  /** Index of last visible item */
  endIndex: number
  /** Items to render (slice of original array) */
  visibleCount: number
  /** Offset for positioning visible items */
  offsetY: number
  /** Total height of all items */
  totalHeight: number
}

/**
 * Calculate which items should be rendered based on scroll position
 *
 * @example
 * ```tsx
 * const { startIndex, endIndex, offsetY, totalHeight } = calculateVirtualScroll({
 *   totalItems: segments.length,
 *   itemHeight: 32,
 *   containerHeight: 400,
 *   overscan: 5
 * }, scrollTop)
 *
 * const visibleSegments = segments.slice(startIndex, endIndex + 1)
 * ```
 */
export function calculateVirtualScroll(
  config: VirtualScrollConfig,
  scrollTop: number
): VirtualScrollResult {
  const { totalItems, itemHeight, containerHeight, overscan = 3 } = config

  const totalHeight = totalItems * itemHeight

  // Calculate visible range
  const visibleStart = Math.floor(scrollTop / itemHeight)
  const visibleEnd = Math.min(
    totalItems - 1,
    Math.ceil((scrollTop + containerHeight) / itemHeight)
  )

  // Add overscan for smoother scrolling
  const startIndex = Math.max(0, visibleStart - overscan)
  const endIndex = Math.min(totalItems - 1, visibleEnd + overscan)

  // Calculate offset for absolute positioning
  const offsetY = startIndex * itemHeight

  return {
    startIndex,
    endIndex,
    visibleCount: endIndex - startIndex + 1,
    offsetY,
    totalHeight,
  }
}

// ============================================================================
// TIMELINE SEGMENT VISIBILITY
// ============================================================================

/**
 * Configuration for segment visibility calculation
 */
export interface SegmentVisibilityConfig {
  /** Visible time range start */
  viewStartTime: number
  /** Visible time range end */
  viewEndTime: number
  /** Total duration of the timeline */
  duration: number
  /** Minimum pixel width for a segment to be rendered */
  minPixelWidth?: number
  /** Container width in pixels */
  containerWidth: number
}

/**
 * Filter segments to only those visible in the current viewport
 *
 * This is critical for performance when dealing with thousands of segments.
 * Uses binary search for O(log n) performance instead of O(n) filtering.
 *
 * @example
 * ```tsx
 * const visibleSegments = getVisibleSegments(allSegments, {
 *   viewStartTime: 10,
 *   viewEndTime: 30,
 *   duration: 120,
 *   containerWidth: 800
 * })
 * ```
 */
export function getVisibleSegments(
  segments: Segment[],
  config: SegmentVisibilityConfig
): Segment[] {
  const { viewStartTime, viewEndTime, minPixelWidth = 1, containerWidth, duration } = config

  if (segments.length === 0 || duration <= 0) return []

  // Assume segments are sorted by start time
  // Use binary search to find the first potentially visible segment
  const startIdx = binarySearchStart(segments, viewStartTime)
  const endIdx = binarySearchEnd(segments, viewEndTime, startIdx)

  // Filter for actual visibility and minimum render size
  const pixelsPerSecond = containerWidth / duration
  const minDuration = minPixelWidth / pixelsPerSecond

  const visible: Segment[] = []
  for (let i = startIdx; i <= endIdx && i < segments.length; i++) {
    const seg = segments[i]
    // Check if segment overlaps with view and has minimum size
    if (seg.end > viewStartTime && seg.start < viewEndTime) {
      const segDuration = seg.end - seg.start
      if (segDuration >= minDuration) {
        visible.push(seg)
      }
    }
  }

  return visible
}

/**
 * Binary search to find first segment that might be visible
 * (segment.end >= viewStartTime)
 */
function binarySearchStart(segments: Segment[], viewStartTime: number): number {
  let low = 0
  let high = segments.length - 1
  let result = 0

  while (low <= high) {
    const mid = Math.floor((low + high) / 2)
    if (segments[mid].end >= viewStartTime) {
      result = mid
      high = mid - 1
    } else {
      low = mid + 1
    }
  }

  return result
}

/**
 * Binary search to find last segment that might be visible
 * (segment.start <= viewEndTime)
 */
function binarySearchEnd(
  segments: Segment[],
  viewEndTime: number,
  startFrom: number
): number {
  let low = startFrom
  let high = segments.length - 1
  let result = startFrom

  while (low <= high) {
    const mid = Math.floor((low + high) / 2)
    if (segments[mid].start <= viewEndTime) {
      result = mid
      low = mid + 1
    } else {
      high = mid - 1
    }
  }

  return result
}

/**
 * Sort segments by start time (required for binary search optimization)
 */
export function sortSegmentsByTime(segments: Segment[]): Segment[] {
  return [...segments].sort((a, b) => a.start - b.start)
}

// ============================================================================
// SEGMENT AGGREGATION FOR OVERVIEW
// ============================================================================

/**
 * Aggregated segment for overview rendering
 */
export interface AggregatedSegment {
  start: number
  end: number
  count: number
  tier: string
  /** Representative label or count indicator */
  label: string
}

/**
 * Aggregate segments into larger buckets for overview/minimap rendering
 *
 * When zoomed out with thousands of segments, rendering each one is wasteful.
 * This function groups nearby segments into aggregated blocks.
 *
 * @example
 * ```tsx
 * // When zoomed out, aggregate segments
 * const aggregated = aggregateSegments(segments, duration, 100) // 100 buckets
 * ```
 */
export function aggregateSegments(
  segments: Segment[],
  duration: number,
  bucketCount: number = 100
): AggregatedSegment[] {
  if (segments.length === 0 || duration <= 0) return []

  const bucketSize = duration / bucketCount
  const buckets = new Map<string, AggregatedSegment>()

  for (const seg of segments) {
    // Determine which bucket(s) this segment falls into
    const startBucket = Math.floor(seg.start / bucketSize)
    const endBucket = Math.floor(seg.end / bucketSize)

    // Create entries for each bucket the segment spans
    for (let b = startBucket; b <= endBucket && b < bucketCount; b++) {
      const key = `${seg.tier}-${b}`
      const existing = buckets.get(key)

      if (existing) {
        existing.count++
        existing.start = Math.min(existing.start, seg.start)
        existing.end = Math.max(existing.end, seg.end)
      } else {
        buckets.set(key, {
          start: Math.max(b * bucketSize, seg.start),
          end: Math.min((b + 1) * bucketSize, seg.end),
          count: 1,
          tier: seg.tier,
          label: seg.label || '',
        })
      }
    }
  }

  return Array.from(buckets.values())
}

// ============================================================================
// DEBOUNCE AND THROTTLE FOR EVENTS
// ============================================================================

/**
 * Debounce function with TypeScript support
 * Use for zoom/pan operations that should only execute after user stops
 */
// eslint-disable-next-line @typescript-eslint/no-explicit-any
export function debounce<T extends (...args: any[]) => void>(
  func: T,
  wait: number
): (...args: Parameters<T>) => void {
  let timeout: ReturnType<typeof setTimeout> | null = null

  return function debounced(...args: Parameters<T>) {
    if (timeout) {
      clearTimeout(timeout)
    }
    timeout = setTimeout(() => {
      func(...args)
    }, wait)
  }
}

/**
 * Throttle function with TypeScript support
 * Use for scroll/resize events that should execute at most once per interval
 */
// eslint-disable-next-line @typescript-eslint/no-explicit-any
export function throttle<T extends (...args: any[]) => void>(
  func: T,
  limit: number
): (...args: Parameters<T>) => void {
  let inThrottle = false
  let lastArgs: Parameters<T> | null = null

  return function throttled(...args: Parameters<T>) {
    if (!inThrottle) {
      func(...args)
      inThrottle = true
      setTimeout(() => {
        inThrottle = false
        if (lastArgs) {
          func(...lastArgs)
          lastArgs = null
        }
      }, limit)
    } else {
      lastArgs = args
    }
  }
}

/**
 * Request animation frame throttle
 * Best for smooth visual updates during continuous operations
 */
// eslint-disable-next-line @typescript-eslint/no-explicit-any
export function rafThrottle<T extends (...args: any[]) => void>(
  func: T
): (...args: Parameters<T>) => void {
  let rafId: number | null = null
  let lastArgs: Parameters<T> | null = null

  return function rafThrottled(...args: Parameters<T>) {
    lastArgs = args

    if (rafId === null) {
      rafId = requestAnimationFrame(() => {
        if (lastArgs) {
          func(...lastArgs)
        }
        rafId = null
      })
    }
  }
}

// ============================================================================
// PERFORMANCE MEASUREMENT
// ============================================================================

/**
 * Performance metrics for timeline rendering
 */
export interface PerformanceMetrics {
  /** Time to render in milliseconds */
  renderTime: number
  /** Number of segments rendered */
  segmentCount: number
  /** Frames per second (if available) */
  fps?: number
  /** Memory usage in MB (if available) */
  memoryMB?: number
}

/**
 * Performance measurement utility
 */
export class PerformanceMeasurer {
  private frameCount = 0
  private lastFrameTime = 0
  private fps = 0
  private measurements: number[] = []
  private maxMeasurements = 60

  /**
   * Start a performance measurement
   */
  start(): () => PerformanceMetrics {
    const startTime = performance.now()

    return () => {
      const endTime = performance.now()
      const renderTime = endTime - startTime

      this.measurements.push(renderTime)
      if (this.measurements.length > this.maxMeasurements) {
        this.measurements.shift()
      }

      // Calculate FPS
      this.frameCount++
      const now = performance.now()
      if (now - this.lastFrameTime >= 1000) {
        this.fps = this.frameCount
        this.frameCount = 0
        this.lastFrameTime = now
      }

      // Get memory if available
      let memoryMB: number | undefined
      // Check if memory API is available (may not exist in all environments)
      const perfMemory = (performance as unknown as { memory?: { usedJSHeapSize: number } }).memory
      if (perfMemory) {
        memoryMB = perfMemory.usedJSHeapSize / (1024 * 1024)
      }

      return {
        renderTime,
        segmentCount: 0, // Caller should set this
        fps: this.fps,
        memoryMB,
      }
    }
  }

  /**
   * Get average render time
   */
  getAverageRenderTime(): number {
    if (this.measurements.length === 0) return 0
    return this.measurements.reduce((a, b) => a + b, 0) / this.measurements.length
  }

  /**
   * Get current FPS
   */
  getFPS(): number {
    return this.fps
  }

  /**
   * Reset all measurements
   */
  reset(): void {
    this.frameCount = 0
    this.lastFrameTime = 0
    this.fps = 0
    this.measurements = []
  }
}

// ============================================================================
// CANVAS RENDERING UTILITIES
// ============================================================================

/**
 * Configuration for canvas-based timeline rendering
 */
export interface CanvasRenderConfig {
  /** Canvas width in pixels */
  width: number
  /** Canvas height in pixels */
  height: number
  /** Device pixel ratio for retina displays */
  dpr?: number
  /** Background color */
  backgroundColor?: string
}

/**
 * Setup canvas for high-DPI rendering
 */
export function setupHighDPICanvas(
  canvas: HTMLCanvasElement,
  config: CanvasRenderConfig
): CanvasRenderingContext2D | null {
  const { width, height, dpr = window.devicePixelRatio || 1 } = config

  canvas.width = width * dpr
  canvas.height = height * dpr
  canvas.style.width = `${width}px`
  canvas.style.height = `${height}px`

  const ctx = canvas.getContext('2d')
  if (ctx) {
    ctx.scale(dpr, dpr)
  }

  return ctx
}

/**
 * Segment render data for canvas
 */
export interface CanvasSegmentRect {
  x: number
  y: number
  width: number
  height: number
  color: string
  label?: string
}

/**
 * Convert segments to canvas render rectangles
 */
export function segmentsToCanvasRects(
  segments: Segment[],
  config: {
    duration: number
    canvasWidth: number
    tierHeight: number
    tierColors: Map<string, string>
    tiers: string[]
  }
): CanvasSegmentRect[] {
  const { duration, canvasWidth, tierHeight, tierColors, tiers } = config
  const pixelsPerSecond = canvasWidth / duration

  const rects: CanvasSegmentRect[] = []

  for (const seg of segments) {
    const tierIndex = tiers.indexOf(seg.tier)
    if (tierIndex === -1) continue

    const x = seg.start * pixelsPerSecond
    const width = Math.max(1, (seg.end - seg.start) * pixelsPerSecond)
    const y = tierIndex * tierHeight
    const color = tierColors.get(seg.tier) || '#888888'

    rects.push({
      x,
      y,
      width,
      height: tierHeight - 2,
      color,
      label: width > 30 ? seg.label : undefined,
    })
  }

  return rects
}

/**
 * Batch render segments to canvas
 * Much faster than DOM for 1000+ segments
 */
export function renderSegmentsToCanvas(
  ctx: CanvasRenderingContext2D,
  rects: CanvasSegmentRect[],
  config: { backgroundColor?: string; fontSize?: number }
): void {
  const { backgroundColor = '#1a1a1a', fontSize = 10 } = config

  // Clear canvas
  ctx.fillStyle = backgroundColor
  ctx.fillRect(0, 0, ctx.canvas.width, ctx.canvas.height)

  // Batch render rectangles by color for efficiency
  const byColor = new Map<string, CanvasSegmentRect[]>()
  for (const rect of rects) {
    const existing = byColor.get(rect.color)
    if (existing) {
      existing.push(rect)
    } else {
      byColor.set(rect.color, [rect])
    }
  }

  // Render each color batch
  for (const [color, colorRects] of byColor) {
    ctx.fillStyle = color
    ctx.beginPath()
    for (const rect of colorRects) {
      ctx.rect(rect.x, rect.y, rect.width, rect.height)
    }
    ctx.fill()
  }

  // Render labels (only for segments wide enough)
  ctx.fillStyle = '#ffffff'
  ctx.font = `${fontSize}px monospace`
  ctx.textBaseline = 'middle'

  for (const rect of rects) {
    if (rect.label) {
      const textWidth = ctx.measureText(rect.label).width
      if (textWidth < rect.width - 4) {
        ctx.fillText(
          rect.label,
          rect.x + (rect.width - textWidth) / 2,
          rect.y + rect.height / 2
        )
      }
    }
  }
}

// ============================================================================
// BENCHMARK UTILITIES
// ============================================================================

/**
 * Generate synthetic segments for testing
 */
export function generateTestSegments(
  count: number,
  duration: number,
  tiers: string[] = ['gloss', 'subtitle', 'translation']
): Segment[] {
  const segments: Segment[] = []
  const avgDuration = duration / (count / tiers.length)

  for (const tier of tiers) {
    let currentTime = 0
    const tierSegmentCount = Math.floor(count / tiers.length)

    for (let i = 0; i < tierSegmentCount; i++) {
      const segDuration = avgDuration * (0.5 + Math.random())
      const gap = avgDuration * 0.1 * Math.random()

      segments.push({
        start: currentTime,
        end: currentTime + segDuration,
        label: `${tier}_${i}`,
        tier,
        confidence: Math.random(),
      })

      currentTime += segDuration + gap
    }
  }

  return sortSegmentsByTime(segments)
}

/**
 * Run performance benchmark
 */
export async function runBenchmark(
  renderFn: (segments: Segment[]) => void,
  segmentCounts: number[] = [100, 500, 1000, 5000, 10000],
  iterations: number = 5
): Promise<Map<number, { avg: number; min: number; max: number }>> {
  const results = new Map<number, { avg: number; min: number; max: number }>()

  for (const count of segmentCounts) {
    const segments = generateTestSegments(count, 1800) // 30 min video
    const times: number[] = []

    for (let i = 0; i < iterations; i++) {
      const start = performance.now()
      renderFn(segments)
      const end = performance.now()
      times.push(end - start)

      // Small delay between iterations
      await new Promise(resolve => setTimeout(resolve, 10))
    }

    results.set(count, {
      avg: times.reduce((a, b) => a + b, 0) / times.length,
      min: Math.min(...times),
      max: Math.max(...times),
    })
  }

  return results
}

// ============================================================================
// REACT OPTIMIZATION HELPERS
// ============================================================================

/**
 * Comparison function for React.memo
 * Use with segment components to prevent unnecessary re-renders
 */
export function areSegmentsEqual(
  prevSegments: Segment[],
  nextSegments: Segment[]
): boolean {
  if (prevSegments.length !== nextSegments.length) return false

  for (let i = 0; i < prevSegments.length; i++) {
    const prev = prevSegments[i]
    const next = nextSegments[i]
    if (
      prev.start !== next.start ||
      prev.end !== next.end ||
      prev.label !== next.label ||
      prev.tier !== next.tier ||
      prev.confidence !== next.confidence
    ) {
      return false
    }
  }

  return true
}

/**
 * Create a stable key for a segment
 */
export function getSegmentKey(segment: Segment, index?: number): string {
  return `${segment.tier}-${segment.start.toFixed(3)}-${segment.end.toFixed(3)}-${index ?? ''}`
}

/**
 * Chunk segments for incremental rendering
 * Useful for initial render of large datasets
 */
export function chunkSegments(
  segments: Segment[],
  chunkSize: number = 100
): Segment[][] {
  const chunks: Segment[][] = []
  for (let i = 0; i < segments.length; i += chunkSize) {
    chunks.push(segments.slice(i, i + chunkSize))
  }
  return chunks
}
