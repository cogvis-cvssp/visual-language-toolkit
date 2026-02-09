/**
 * DurationAnalysis - Inline panel showing duration distribution for a given label.
 *
 * Computes stats client-side from the annotation store segments:
 * min, max, mean, median, stddev. Highlights the current segment's duration.
 * Uses recharts BarChart for a small distribution sparkline.
 */

import { useMemo } from 'react'
import { BarChart, Bar, XAxis, YAxis, Cell, ResponsiveContainer, Tooltip } from 'recharts'
import { Clock, TrendingUp, AlertTriangle } from 'lucide-react'
import { cn } from '@/lib/utils'
import { useAnnotationStore } from '@/stores/useAnnotationStore'

// ============================================================================
// Types
// ============================================================================

export interface DurationAnalysisProps {
  /** The label to analyze durations for */
  label: string
  /** The ID of the current segment (used to highlight it in the chart) */
  currentSegmentId?: string
  className?: string
}

interface DurationStats {
  min: number
  max: number
  mean: number
  median: number
  stddev: number
  count: number
  durations: number[]
  currentDuration: number | null
  isOutlier: boolean
}

// ============================================================================
// Helpers
// ============================================================================

function computeStats(
  durations: number[],
  currentDuration: number | null,
): DurationStats {
  if (durations.length === 0) {
    return { min: 0, max: 0, mean: 0, median: 0, stddev: 0, count: 0, durations: [], currentDuration, isOutlier: false }
  }

  const sorted = [...durations].sort((a, b) => a - b)
  const min = sorted[0]
  const max = sorted[sorted.length - 1]
  const sum = sorted.reduce((a, b) => a + b, 0)
  const mean = sum / sorted.length
  const median =
    sorted.length % 2 === 0
      ? (sorted[sorted.length / 2 - 1] + sorted[sorted.length / 2]) / 2
      : sorted[Math.floor(sorted.length / 2)]

  const variance = sorted.reduce((acc, d) => acc + (d - mean) ** 2, 0) / sorted.length
  const stddev = Math.sqrt(variance)

  const isOutlier =
    currentDuration !== null && stddev > 0
      ? Math.abs(currentDuration - mean) > 2 * stddev
      : false

  return { min, max, mean, median, stddev, count: sorted.length, durations: sorted, currentDuration, isOutlier }
}

function formatDuration(seconds: number): string {
  if (seconds < 1) return `${Math.round(seconds * 1000)}ms`
  if (seconds < 60) return `${seconds.toFixed(2)}s`
  const m = Math.floor(seconds / 60)
  const s = seconds % 60
  return `${m}m ${s.toFixed(1)}s`
}

/** Bin durations into histogram buckets */
function buildHistogram(durations: number[], bins = 10): { range: string; count: number; binStart: number; binEnd: number }[] {
  if (durations.length === 0) return []

  const min = durations[0]
  const max = durations[durations.length - 1]
  if (min === max) {
    return [{ range: formatDuration(min), count: durations.length, binStart: min, binEnd: max }]
  }

  const binWidth = (max - min) / bins
  const histogram: { range: string; count: number; binStart: number; binEnd: number }[] = []

  for (let i = 0; i < bins; i++) {
    const binStart = min + i * binWidth
    const binEnd = i === bins - 1 ? max + 0.001 : min + (i + 1) * binWidth
    const count = durations.filter(d => d >= binStart && d < binEnd).length
    histogram.push({
      range: formatDuration(binStart + binWidth / 2),
      count,
      binStart,
      binEnd,
    })
  }

  return histogram.filter(b => b.count > 0 || histogram.length <= 5)
}

// ============================================================================
// Component
// ============================================================================

export function DurationAnalysis({ label, currentSegmentId, className }: DurationAnalysisProps) {
  const segments = useAnnotationStore(s => s.segments)

  const stats = useMemo(() => {
    const matching = segments.filter(s => s.label === label)
    const durations = matching.map(s => s.end - s.start)
    const current = currentSegmentId
      ? matching.find(s => s.id === currentSegmentId)
      : null
    const currentDur = current ? current.end - current.start : null
    return computeStats(durations, currentDur)
  }, [segments, label, currentSegmentId])

  const histogram = useMemo(
    () => buildHistogram(stats.durations, Math.min(12, Math.max(3, stats.count))),
    [stats.durations, stats.count],
  )

  if (stats.count === 0) {
    return (
      <div className={cn('text-xs text-muted-foreground p-2', className)}>
        No segments with label "{label}"
      </div>
    )
  }

  const currentBinIndex = stats.currentDuration !== null
    ? histogram.findIndex(b => stats.currentDuration! >= b.binStart && stats.currentDuration! < b.binEnd)
    : -1

  return (
    <div className={cn('space-y-2', className)}>
      {/* Header */}
      <div className="flex items-center gap-1.5">
        <Clock className="w-3.5 h-3.5 text-zinc-400" />
        <span className="text-xs font-medium text-zinc-200">
          Duration: "{label}"
        </span>
        <span className="text-[10px] text-muted-foreground ml-auto">
          {stats.count} segment{stats.count !== 1 ? 's' : ''}
        </span>
      </div>

      {/* Stats grid */}
      <div className="grid grid-cols-4 gap-1">
        {[
          { label: 'Min', value: formatDuration(stats.min) },
          { label: 'Max', value: formatDuration(stats.max) },
          { label: 'Mean', value: formatDuration(stats.mean) },
          { label: 'Median', value: formatDuration(stats.median) },
        ].map(item => (
          <div key={item.label} className="text-center">
            <div className="text-[10px] text-muted-foreground">{item.label}</div>
            <div className="text-xs font-mono text-zinc-200">{item.value}</div>
          </div>
        ))}
      </div>

      {/* Current segment callout */}
      {stats.currentDuration !== null && (
        <div className={cn(
          'flex items-center gap-1.5 px-2 py-1 rounded text-xs',
          stats.isOutlier
            ? 'bg-amber-500/10 text-amber-400'
            : 'bg-zinc-800 text-zinc-300',
        )}>
          {stats.isOutlier ? (
            <AlertTriangle className="w-3 h-3 flex-shrink-0" />
          ) : (
            <TrendingUp className="w-3 h-3 flex-shrink-0" />
          )}
          <span>
            Current: {formatDuration(stats.currentDuration)}
            {stats.isOutlier && (
              <span className="text-[10px] ml-1">(outlier: &gt;2&sigma;)</span>
            )}
          </span>
        </div>
      )}

      {/* Histogram */}
      {histogram.length > 1 && (
        <div className="h-16">
          <ResponsiveContainer width="100%" height="100%">
            <BarChart data={histogram} margin={{ top: 2, right: 2, bottom: 0, left: 2 }}>
              <XAxis dataKey="range" hide />
              <YAxis hide />
              <Tooltip
                contentStyle={{
                  backgroundColor: '#18181b',
                  border: '1px solid #3f3f46',
                  borderRadius: '4px',
                  fontSize: '11px',
                  padding: '4px 8px',
                }}
                labelStyle={{ color: '#a1a1aa' }}
                itemStyle={{ color: '#e4e4e7' }}
                formatter={(value: number) => [`${value}`, 'Count']}
                labelFormatter={(label: string) => `~${label}`}
              />
              <Bar dataKey="count" radius={[2, 2, 0, 0]}>
                {histogram.map((_, index) => (
                  <Cell
                    key={index}
                    fill={index === currentBinIndex ? '#f59e0b' : '#3b82f6'}
                    fillOpacity={index === currentBinIndex ? 1 : 0.6}
                  />
                ))}
              </Bar>
            </BarChart>
          </ResponsiveContainer>
        </div>
      )}
    </div>
  )
}
