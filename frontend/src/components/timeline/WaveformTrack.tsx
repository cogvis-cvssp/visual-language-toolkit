import React, { useRef, useEffect, useMemo, useCallback } from 'react'
import { cn } from '@/lib/utils'

// ============================================================================
// Types
// ============================================================================

export interface WaveformTrackProps {
  /** Min/max peak pairs from the waveform API */
  peaks: [number, number][]
  /** Total media duration in seconds */
  duration: number
  /** Visible time window start */
  viewStart: number
  /** Visible time window end */
  viewEnd: number
  /** Height in pixels */
  height?: number
  /** Additional CSS class */
  className?: string
}

// ============================================================================
// Constants
// ============================================================================

export const WAVEFORM_HEIGHT = 48

const WAVEFORM_COLOR = 'rgba(99, 102, 241, 0.4)'
const WAVEFORM_COLOR_PEAK = 'rgba(99, 102, 241, 0.6)'

// ============================================================================
// Component
// ============================================================================

export const WaveformTrack = React.memo(function WaveformTrack({
  peaks,
  duration,
  viewStart,
  viewEnd,
  height = WAVEFORM_HEIGHT,
  className,
}: WaveformTrackProps) {
  const canvasRef = useRef<HTMLCanvasElement>(null)
  const containerRef = useRef<HTMLDivElement>(null)

  // Track container width via ResizeObserver
  const widthRef = useRef(0)

  // Compute the visible range of peak indices
  const visibleRange = useMemo(() => {
    if (peaks.length === 0 || duration <= 0) return { startIdx: 0, endIdx: 0 }
    const peaksPerSecond = peaks.length / duration
    const startIdx = Math.max(0, Math.floor(viewStart * peaksPerSecond))
    const endIdx = Math.min(peaks.length, Math.ceil(viewEnd * peaksPerSecond))
    return { startIdx, endIdx }
  }, [peaks, duration, viewStart, viewEnd])

  const draw = useCallback(() => {
    const canvas = canvasRef.current
    if (!canvas) return

    const ctx = canvas.getContext('2d')
    if (!ctx) return

    const w = canvas.width
    const h = canvas.height
    ctx.clearRect(0, 0, w, h)

    const { startIdx, endIdx } = visibleRange
    if (startIdx >= endIdx || peaks.length === 0) return

    const visiblePeaks = endIdx - startIdx
    const midY = h / 2

    // Draw filled waveform shape
    ctx.beginPath()
    ctx.moveTo(0, midY)

    // Top path (max values)
    for (let i = 0; i < w; i++) {
      const peakIdx = startIdx + Math.floor((i / w) * visiblePeaks)
      const peak = peaks[Math.min(peakIdx, peaks.length - 1)]
      const maxVal = peak[1]
      const y = midY - maxVal * midY
      ctx.lineTo(i, y)
    }

    // Bottom path (min values, reversed)
    for (let i = w - 1; i >= 0; i--) {
      const peakIdx = startIdx + Math.floor((i / w) * visiblePeaks)
      const peak = peaks[Math.min(peakIdx, peaks.length - 1)]
      const minVal = peak[0]
      const y = midY - minVal * midY
      ctx.lineTo(i, y)
    }

    ctx.closePath()
    ctx.fillStyle = WAVEFORM_COLOR
    ctx.fill()

    // Draw center line with peak color
    ctx.beginPath()
    for (let i = 0; i < w; i++) {
      const peakIdx = startIdx + Math.floor((i / w) * visiblePeaks)
      const peak = peaks[Math.min(peakIdx, peaks.length - 1)]
      const avg = (peak[0] + peak[1]) / 2
      const y = midY - avg * midY
      if (i === 0) ctx.moveTo(i, y)
      else ctx.lineTo(i, y)
    }
    ctx.strokeStyle = WAVEFORM_COLOR_PEAK
    ctx.lineWidth = 1
    ctx.stroke()
  }, [peaks, visibleRange])

  // Resize observer
  useEffect(() => {
    const container = containerRef.current
    const canvas = canvasRef.current
    if (!container || !canvas) return

    const observer = new ResizeObserver((entries) => {
      for (const entry of entries) {
        const w = Math.round(entry.contentRect.width)
        const h = Math.round(entry.contentRect.height)
        if (w !== widthRef.current || canvas.width !== w) {
          widthRef.current = w
          canvas.width = w * (window.devicePixelRatio || 1)
          canvas.height = h * (window.devicePixelRatio || 1)
          canvas.style.width = `${w}px`
          canvas.style.height = `${h}px`
          const ctx = canvas.getContext('2d')
          if (ctx) ctx.scale(window.devicePixelRatio || 1, window.devicePixelRatio || 1)
          draw()
        }
      }
    })

    observer.observe(container)
    return () => observer.disconnect()
  }, [draw])

  // Redraw on data/zoom changes
  useEffect(() => {
    draw()
  }, [draw])

  return (
    <div
      ref={containerRef}
      className={cn('relative', className)}
      style={{ height }}
    >
      <canvas
        ref={canvasRef}
        className="absolute inset-0"
      />
    </div>
  )
})

export default WaveformTrack
