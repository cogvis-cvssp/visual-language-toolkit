# Segmenter Performance Optimization Guide

This document provides recommendations for ensuring the Segmentation Tool performs well with large annotation datasets (1,000-10,000+ segments).

## Table of Contents

1. [Performance Challenges](#performance-challenges)
2. [Current Implementation Analysis](#current-implementation-analysis)
3. [Optimization Strategies](#optimization-strategies)
4. [React Performance Patterns](#react-performance-patterns)
5. [Canvas vs DOM Rendering](#canvas-vs-dom-rendering)
6. [Benchmarking Plan](#benchmarking-plan)
7. [Implementation Recommendations](#implementation-recommendations)

---

## Performance Challenges

Sign language annotation datasets present unique performance challenges:

| Challenge | Impact | Scale |
|-----------|--------|-------|
| Long videos | 30+ minute videos | ~54,000 frames at 30fps |
| Dense annotations | Multiple tiers | 3-8 annotation tiers |
| High segment count | DOM node explosion | 1,000-10,000+ segments |
| Real-time interaction | 60fps requirement | 16.67ms per frame |
| Zoom/pan operations | Continuous updates | Multiple events per second |

### Target Performance Metrics

- **Initial render**: < 100ms for 10,000 segments
- **Scroll/pan**: Consistent 60fps (16.67ms frame budget)
- **Zoom operations**: < 50ms response time
- **Memory**: < 100MB for timeline state
- **Interaction latency**: < 50ms for segment selection

---

## Current Implementation Analysis

### Timeline.tsx Analysis

**Location**: `/frontend/src/components/Timeline.tsx`

**Current Approach**:
- DOM-based rendering with div elements per segment
- Full segment array iteration on each render
- Inline styles calculated per segment

**Performance Issues Identified**:

1. **O(n) rendering**: Every segment creates a DOM node
   ```tsx
   // Current: renders ALL segments
   {tierSegments.map((segment, idx) => (
     <div key={...} style={{ left: `${left}%`, width: `${width}%` }}>
       {segment.label}
     </div>
   ))}
   ```

2. **No viewport culling**: Off-screen segments still rendered

3. **Missing memoization**: Recalculates on every parent render
   ```tsx
   // Current: useMemo only for grouping
   const segmentsByTier = React.useMemo(() => {...}, [segments, tiers])
   // Missing: memoization for individual segment components
   ```

4. **Inefficient event handlers**: Handlers recreated on render
   ```tsx
   // Current: useCallback with empty deps
   const handleMouseDown = useCallback((e: React.MouseEvent) => {
     isDragging.current = true
     handleSeek(e)  // handleSeek not in deps
   }, [])
   ```

### MultiTierTimeline.tsx Analysis

**Location**: `/frontend/src/components/MultiTierTimeline.tsx`

**Improvements over Timeline.tsx**:
- Better tier organization
- Confidence filtering reduces rendered count
- Hidden tier filtering

**Remaining Issues**:
- Same DOM-per-segment approach
- No virtualization
- Tooltip component per segment (expensive)

---

## Optimization Strategies

### 1. Virtual Scrolling for Segment Lists

For lists of segments (not timeline view), implement virtual scrolling:

```tsx
import { calculateVirtualScroll } from '@/components/segmenter/utils/performance'

function VirtualSegmentList({ segments, containerHeight }: Props) {
  const [scrollTop, setScrollTop] = useState(0)

  const { startIndex, endIndex, offsetY, totalHeight } = calculateVirtualScroll({
    totalItems: segments.length,
    itemHeight: 32,
    containerHeight,
    overscan: 5
  }, scrollTop)

  const visibleSegments = segments.slice(startIndex, endIndex + 1)

  return (
    <div
      style={{ height: containerHeight, overflow: 'auto' }}
      onScroll={e => setScrollTop(e.currentTarget.scrollTop)}
    >
      <div style={{ height: totalHeight, position: 'relative' }}>
        <div style={{ transform: `translateY(${offsetY}px)` }}>
          {visibleSegments.map((seg, i) => (
            <SegmentRow key={startIndex + i} segment={seg} />
          ))}
        </div>
      </div>
    </div>
  )
}
```

### 2. Viewport Culling for Timeline

Only render segments visible in the current viewport:

```tsx
import { getVisibleSegments, sortSegmentsByTime } from '@/components/segmenter/utils/performance'

function OptimizedTimeline({ segments, viewStartTime, viewEndTime, containerWidth, duration }: Props) {
  // Pre-sort segments once (can be done at data load time)
  const sortedSegments = useMemo(
    () => sortSegmentsByTime(segments),
    [segments]
  )

  // Filter to visible segments - O(log n) + O(visible)
  const visibleSegments = useMemo(
    () => getVisibleSegments(sortedSegments, {
      viewStartTime,
      viewEndTime,
      duration,
      containerWidth,
      minPixelWidth: 1
    }),
    [sortedSegments, viewStartTime, viewEndTime, duration, containerWidth]
  )

  // Only render visible segments
  return (
    <div>
      {visibleSegments.map(segment => (
        <SegmentBlock key={getSegmentKey(segment)} segment={segment} />
      ))}
    </div>
  )
}
```

### 3. Segment Aggregation for Overview

When zoomed out, aggregate nearby segments:

```tsx
import { aggregateSegments } from '@/components/segmenter/utils/performance'

function TimelineOverview({ segments, duration, zoom }: Props) {
  const renderMode = zoom < 0.5 ? 'aggregated' : 'individual'

  const displaySegments = useMemo(() => {
    if (renderMode === 'aggregated') {
      return aggregateSegments(segments, duration, 100)
    }
    return segments
  }, [segments, duration, renderMode])

  // Render aggregated or individual based on zoom
}
```

### 4. Debouncing Zoom/Pan Events

Prevent excessive updates during continuous operations:

```tsx
import { debounce, rafThrottle } from '@/components/segmenter/utils/performance'

function ZoomableTimeline() {
  // Debounce zoom (wait until user stops)
  const handleZoom = useMemo(
    () => debounce((zoomLevel: number) => {
      setZoom(zoomLevel)
    }, 100),
    []
  )

  // RAF throttle for pan (smooth 60fps)
  const handlePan = useMemo(
    () => rafThrottle((offset: number) => {
      setPanOffset(offset)
    }),
    []
  )

  // Use immediate feedback for UI, debounced for heavy computation
  const onWheel = (e: WheelEvent) => {
    const newZoom = calculateZoom(e.deltaY)
    setLocalZoom(newZoom)     // Immediate UI feedback
    handleZoom(newZoom)       // Debounced heavy computation
  }
}
```

---

## React Performance Patterns

### 1. Component Memoization

Wrap segment components with React.memo:

```tsx
import { memo } from 'react'
import { getSegmentKey } from '@/components/segmenter/utils/performance'

interface SegmentBlockProps {
  segment: Segment
  isSelected: boolean
  onClick: (segment: Segment) => void
}

// Memoized segment component
export const SegmentBlock = memo(function SegmentBlock({
  segment,
  isSelected,
  onClick
}: SegmentBlockProps) {
  return (
    <div
      className={cn('segment-block', isSelected && 'selected')}
      style={{
        left: `${segment.start}%`,
        width: `${segment.end - segment.start}%`
      }}
      onClick={() => onClick(segment)}
    >
      {segment.label}
    </div>
  )
}, (prev, next) => {
  // Custom comparison - only re-render if these change
  return (
    prev.segment.start === next.segment.start &&
    prev.segment.end === next.segment.end &&
    prev.segment.label === next.segment.label &&
    prev.isSelected === next.isSelected
  )
})
```

### 2. Stable Callbacks with useCallback

Ensure callbacks have correct dependencies:

```tsx
function Timeline({ onSegmentClick, duration }: Props) {
  // Stable callback - only changes if dependencies change
  const handleSegmentClick = useCallback((segment: Segment) => {
    onSegmentClick(segment)
  }, [onSegmentClick])  // Correct dependency

  // Stable seek handler
  const handleSeek = useCallback((e: React.MouseEvent) => {
    if (!containerRef.current) return
    const rect = containerRef.current.getBoundingClientRect()
    const x = e.clientX - rect.left
    const time = (x / rect.width) * duration
    onSeek(time)
  }, [duration, onSeek])  // All dependencies listed

  return (
    <div onMouseDown={handleSeek}>
      {segments.map(seg => (
        <SegmentBlock
          key={getSegmentKey(seg)}
          segment={seg}
          onClick={handleSegmentClick}  // Stable reference
        />
      ))}
    </div>
  )
}
```

### 3. Computed Values with useMemo

Memoize expensive computations:

```tsx
function Timeline({ segments, tiers, minConfidence }: Props) {
  // Memoize filtering - O(n)
  const filteredSegments = useMemo(() => {
    return segments.filter(seg =>
      !hiddenTiers.has(seg.tier) &&
      (seg.confidence ?? 1) >= minConfidence
    )
  }, [segments, hiddenTiers, minConfidence])

  // Memoize grouping - O(n)
  const segmentsByTier = useMemo(() => {
    const grouped: Record<string, Segment[]> = {}
    for (const seg of filteredSegments) {
      (grouped[seg.tier] ??= []).push(seg)
    }
    return grouped
  }, [filteredSegments])

  // Memoize statistics - O(n)
  const stats = useMemo(() => ({
    total: segments.length,
    filtered: filteredSegments.length,
    byTier: Object.fromEntries(
      Object.entries(segmentsByTier).map(([tier, segs]) => [tier, segs.length])
    )
  }), [segments.length, filteredSegments.length, segmentsByTier])
}
```

### 4. Avoid Inline Objects/Arrays

Inline objects cause unnecessary re-renders:

```tsx
// BAD: Creates new object every render
<SegmentBlock style={{ left: `${left}%`, width: `${width}%` }} />

// GOOD: Memoize or compute outside render
const segmentStyles = useMemo(() =>
  segments.map(seg => ({
    left: `${(seg.start / duration) * 100}%`,
    width: `${((seg.end - seg.start) / duration) * 100}%`
  })),
  [segments, duration]
)

// Or use CSS custom properties
<SegmentBlock
  style={{ '--start': seg.start / duration, '--end': seg.end / duration }}
/>
```

---

## Canvas vs DOM Rendering

### When to Use Canvas

| Scenario | Recommendation |
|----------|----------------|
| < 500 segments | DOM (simpler, accessible) |
| 500-2000 segments | DOM with virtualization |
| > 2000 segments | Canvas (or hybrid) |
| Minimap/overview | Always Canvas |
| Need text selection | DOM |
| Need accessibility | DOM |

### Canvas Implementation

```tsx
import {
  setupHighDPICanvas,
  segmentsToCanvasRects,
  renderSegmentsToCanvas
} from '@/components/segmenter/utils/performance'

function CanvasTimeline({ segments, duration, tiers }: Props) {
  const canvasRef = useRef<HTMLCanvasElement>(null)

  useEffect(() => {
    const canvas = canvasRef.current
    if (!canvas) return

    const ctx = setupHighDPICanvas(canvas, {
      width: canvas.parentElement?.clientWidth ?? 800,
      height: tiers.length * 32
    })
    if (!ctx) return

    const rects = segmentsToCanvasRects(segments, {
      duration,
      canvasWidth: canvas.width,
      tierHeight: 32,
      tierColors: new Map([
        ['gloss', '#3b82f6'],
        ['subtitle', '#22c55e'],
        ['translation', '#10b981']
      ]),
      tiers
    })

    renderSegmentsToCanvas(ctx, rects, {
      backgroundColor: '#1a1a1a',
      fontSize: 10
    })
  }, [segments, duration, tiers])

  return <canvas ref={canvasRef} />
}
```

### Hybrid Approach

Use Canvas for rendering, DOM for interaction:

```tsx
function HybridTimeline({ segments }: Props) {
  return (
    <div className="relative">
      {/* Canvas layer for fast rendering */}
      <canvas className="absolute inset-0 pointer-events-none" />

      {/* DOM layer for interaction (invisible, positioned) */}
      <div className="absolute inset-0">
        {visibleSegments.map(seg => (
          <button
            key={getSegmentKey(seg)}
            className="absolute h-full opacity-0"
            style={{ left: `${left}%`, width: `${width}%` }}
            onClick={() => onSelect(seg)}
            aria-label={`Segment: ${seg.label}`}
          />
        ))}
      </div>
    </div>
  )
}
```

---

## Benchmarking Plan

### Test Scenarios

| Test Case | Segments | Duration | Tiers |
|-----------|----------|----------|-------|
| Small | 100 | 60s | 3 |
| Medium | 1,000 | 300s | 5 |
| Large | 5,000 | 1,200s | 7 |
| Stress | 10,000 | 1,800s | 8 |

### Metrics to Measure

1. **Initial Render Time**: Time from component mount to first paint
2. **Re-render Time**: Time to update after props change
3. **Scroll FPS**: Frames per second during pan/scroll
4. **Zoom Response**: Time from zoom input to visual update
5. **Memory Usage**: JS heap size before/after
6. **Interaction Latency**: Time from click to visual feedback

### Benchmark Script

```tsx
import {
  generateTestSegments,
  runBenchmark,
  PerformanceMeasurer
} from '@/components/segmenter/utils/performance'

// Generate test data
const testCases = [100, 1000, 5000, 10000].map(count => ({
  count,
  segments: generateTestSegments(count, 1800, ['gloss', 'subtitle', 'translation'])
}))

// Run benchmarks
async function benchmark() {
  const measurer = new PerformanceMeasurer()

  for (const { count, segments } of testCases) {
    console.log(`Testing with ${count} segments...`)

    // Measure initial render
    const endMeasure = measurer.start()
    renderTimeline(segments)
    const metrics = endMeasure()

    console.log(`  Render time: ${metrics.renderTime.toFixed(2)}ms`)
    console.log(`  FPS: ${metrics.fps}`)
    console.log(`  Memory: ${metrics.memoryMB?.toFixed(2)}MB`)
  }
}
```

### FPS Measurement

```tsx
function FPSMonitor() {
  const [fps, setFps] = useState(0)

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

  return <div className="fps-counter">FPS: {fps}</div>
}
```

---

## Implementation Recommendations

### Priority 1: Quick Wins (Immediate)

1. **Add viewport culling** to `MultiTierTimeline.tsx`
   - Use `getVisibleSegments()` from performance utils
   - Expected improvement: 5-10x for zoomed-in views

2. **Fix useCallback dependencies** in `Timeline.tsx`
   - Add missing dependencies to prevent stale closures
   - Prevent unnecessary re-renders

3. **Memoize segment components**
   - Wrap segment rendering in `React.memo`
   - Add custom comparison function

### Priority 2: Medium Effort (1-2 days)

4. **Add segment list virtualization**
   - Implement virtual scrolling for segment panels
   - Use `calculateVirtualScroll()` utility

5. **Implement zoom/pan debouncing**
   - Use `rafThrottle()` for pan operations
   - Use `debounce()` for zoom operations

6. **Add segment aggregation for overview**
   - Implement minimap with aggregated segments
   - Use `aggregateSegments()` utility

### Priority 3: Major Refactor (1 week)

7. **Canvas-based timeline rendering**
   - Implement for > 2000 segments
   - Use hybrid approach for accessibility

8. **Web Worker for data processing**
   - Move filtering/sorting to worker
   - Keep main thread free for rendering

### Implementation Checklist

- [ ] Add performance utilities to project (`/components/segmenter/utils/performance.ts`)
- [ ] Update Timeline.tsx with viewport culling
- [ ] Update MultiTierTimeline.tsx with memoization
- [ ] Add benchmark tests
- [ ] Create CanvasTimeline component for large datasets
- [ ] Add FPS monitor in development mode
- [ ] Document performance characteristics in component JSDoc

---

## Additional Resources

- [React Performance Optimization](https://react.dev/reference/react/memo)
- [Canvas API Performance](https://developer.mozilla.org/en-US/docs/Web/API/Canvas_API/Tutorial/Optimizing_canvas)
- [Virtual Scrolling Concepts](https://web.dev/virtualize-long-lists-react-window/)
- [requestAnimationFrame Patterns](https://developer.mozilla.org/en-US/docs/Web/API/window/requestAnimationFrame)
