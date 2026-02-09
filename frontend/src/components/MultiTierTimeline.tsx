import React, { useRef, useCallback, useEffect, useMemo, useState } from 'react'
import { cn, formatTime } from '@/lib/utils'
import { Tooltip } from '@/components/ui/Tooltip'
import { Button } from '@/components/ui/Button'
import { Eye, EyeOff, Filter, Percent, Layers } from 'lucide-react'
import type { Segment } from '@/types'

// Standard tier colors matching the backend definitions
const TIER_COLORS: Record<string, { bg: string; text: string; label: string }> = {
  'gloss': { bg: 'bg-blue-500', text: 'text-blue-500', label: 'Gloss' },
  'gloss-rh': { bg: 'bg-blue-400', text: 'text-blue-400', label: 'Right Hand' },
  'gloss-lh': { bg: 'bg-cyan-400', text: 'text-cyan-400', label: 'Left Hand' },
  'mouthing': { bg: 'bg-purple-500', text: 'text-purple-500', label: 'Mouthing' },
  'subtitle': { bg: 'bg-green-500', text: 'text-green-500', label: 'Subtitle' },
  'translation': { bg: 'bg-emerald-500', text: 'text-emerald-500', label: 'Translation' },
  'sign-boundary': { bg: 'bg-orange-500', text: 'text-orange-500', label: 'Boundaries' },
  'caption': { bg: 'bg-yellow-500', text: 'text-yellow-500', label: 'Caption' },
  'default': { bg: 'bg-muted-foreground', text: 'text-muted-foreground', label: 'Other' },
}

function getTierStyle(tier: string) {
  return TIER_COLORS[tier] || TIER_COLORS['default']
}

interface MultiTierTimelineProps {
  duration: number
  currentTime: number
  segments: Segment[]
  onSeek: (time: number) => void
  onSegmentClick?: (segment: Segment) => void
  selectedSegment?: Segment
  zoom?: number
  showLabels?: boolean
  showConfidence?: boolean
  minConfidence?: number
  onMinConfidenceChange?: (value: number) => void
  className?: string
}

export function MultiTierTimeline({
  duration,
  currentTime,
  segments,
  onSeek,
  onSegmentClick,
  selectedSegment,
  zoom: _zoom = 1, // Reserved for future zoom functionality
  showLabels = true,
  showConfidence = true,
  minConfidence = 0,
  onMinConfidenceChange,
  className,
}: MultiTierTimelineProps) {
  void _zoom // Silence unused variable warning
  const containerRef = useRef<HTMLDivElement>(null)
  const isDragging = useRef(false)
  const [hiddenTiers, setHiddenTiers] = useState<Set<string>>(new Set())
  const [showFilterMenu, setShowFilterMenu] = useState(false)

  // Filter segments by confidence and hidden tiers
  const filteredSegments = useMemo(() => {
    return segments.filter(seg => {
      // Filter by hidden tier
      if (hiddenTiers.has(seg.tier)) return false
      // Filter by confidence
      if (minConfidence > 0 && seg.confidence !== undefined) {
        return seg.confidence >= minConfidence
      }
      return true
    })
  }, [segments, hiddenTiers, minConfidence])

  // Group segments by tier
  const segmentsByTier = useMemo(() => {
    const grouped: Record<string, Segment[]> = {}
    const tierOrder = ['subtitle', 'translation', 'gloss', 'gloss-rh', 'gloss-lh', 'mouthing', 'sign-boundary']

    // Initialize known tiers in order
    tierOrder.forEach(tier => {
      grouped[tier] = []
    })

    // Add segments to their tiers
    filteredSegments.forEach(seg => {
      if (!grouped[seg.tier]) {
        grouped[seg.tier] = []
      }
      grouped[seg.tier].push(seg)
    })

    // Remove empty tiers and sort segments within each
    const result: Record<string, Segment[]> = {}
    Object.entries(grouped).forEach(([tier, segs]) => {
      if (segs.length > 0) {
        result[tier] = segs.sort((a, b) => a.start - b.start)
      }
    })

    return result
  }, [filteredSegments])

  // Get all unique tiers for filter menu
  const allTiers = useMemo(() => {
    const tiers = new Set(segments.map(s => s.tier))
    return Array.from(tiers)
  }, [segments])

  // Statistics
  const stats = useMemo(() => {
    const tierCounts: Record<string, number> = {}
    segments.forEach(seg => {
      tierCounts[seg.tier] = (tierCounts[seg.tier] || 0) + 1
    })
    return {
      total: segments.length,
      filtered: filteredSegments.length,
      byTier: tierCounts,
    }
  }, [segments, filteredSegments])

  const toggleTier = useCallback((tier: string) => {
    setHiddenTiers(prev => {
      const next = new Set(prev)
      if (next.has(tier)) {
        next.delete(tier)
      } else {
        next.add(tier)
      }
      return next
    })
  }, [])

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
    onSeek(percentage * duration)
  }, [duration, onSeek])

  useEffect(() => {
    const handleGlobalMouseUp = () => {
      isDragging.current = false
    }
    window.addEventListener('mouseup', handleGlobalMouseUp)
    return () => window.removeEventListener('mouseup', handleGlobalMouseUp)
  }, [])

  const playheadPosition = duration > 0 ? (currentTime / duration) * 100 : 0
  const tierCount = Object.keys(segmentsByTier).length

  return (
    <div className={cn('select-none', className)}>
      {/* Header with controls */}
      <div className="flex items-center justify-between mb-2">
        <div className="flex items-center gap-2 text-xs text-muted-foreground">
          <span className="font-mono">{formatTime(currentTime)} / {formatTime(duration)}</span>
          <span className="text-[10px]">
            {stats.filtered} / {stats.total} segments
          </span>
        </div>

        <div className="flex items-center gap-2">
          {/* Confidence filter */}
          {showConfidence && onMinConfidenceChange && (
            <div className="flex items-center gap-1">
              <Percent className="w-3 h-3 text-muted-foreground" />
              <input
                type="range"
                min="0"
                max="100"
                value={minConfidence * 100}
                onChange={(e) => onMinConfidenceChange(Number(e.target.value) / 100)}
                className="w-20 h-1 accent-primary"
                title={`Min confidence: ${Math.round(minConfidence * 100)}%`}
              />
              <span className="text-[10px] font-mono w-8">
                {Math.round(minConfidence * 100)}%
              </span>
            </div>
          )}

          {/* Tier filter */}
          <div className="relative">
            <Button
              variant="ghost"
              size="sm"
              className="h-6 px-2"
              onClick={() => setShowFilterMenu(!showFilterMenu)}
            >
              <Filter className="w-3 h-3 mr-1" />
              <span className="text-[10px]">Tiers</span>
            </Button>

            {showFilterMenu && (
              <div className="absolute right-0 top-full mt-1 z-50 bg-card border rounded shadow-lg p-2 min-w-[160px]">
                <div className="text-[10px] text-muted-foreground mb-1 font-medium">
                  Show/hide tiers
                </div>
                {allTiers.map(tier => {
                  const style = getTierStyle(tier)
                  const isHidden = hiddenTiers.has(tier)
                  const count = stats.byTier[tier] || 0
                  return (
                    <button
                      key={tier}
                      className={cn(
                        'w-full flex items-center gap-2 px-2 py-1 text-xs rounded hover:bg-muted transition-colors',
                        isHidden && 'opacity-50'
                      )}
                      onClick={() => toggleTier(tier)}
                    >
                      {isHidden ? (
                        <EyeOff className="w-3 h-3 text-muted-foreground" />
                      ) : (
                        <Eye className="w-3 h-3" />
                      )}
                      <span className={cn('w-2 h-2 rounded-sm', style.bg)} />
                      <span className="flex-1 text-left">{style.label}</span>
                      <span className="font-mono text-muted-foreground">{count}</span>
                    </button>
                  )
                })}
              </div>
            )}
          </div>
        </div>
      </div>

      {/* Timeline tracks */}
      <div
        ref={containerRef}
        className="relative cursor-pointer"
        onMouseDown={handleMouseDown}
        onMouseMove={handleMouseMove}
        onMouseUp={handleMouseUp}
        onMouseLeave={handleMouseUp}
      >
        {/* Background track */}
        <div className="absolute inset-x-0 h-2 bg-muted/50 rounded top-0" />

        {/* Tier tracks */}
        {Object.entries(segmentsByTier).map(([tier, tierSegments]) => {
          const style = getTierStyle(tier)
          return (
            <div key={tier} className="relative h-7 mt-1 group">
              {/* Tier label */}
              {showLabels && (
                <div className="absolute left-0 -translate-x-full pr-2 flex items-center gap-1 h-full">
                  <span className={cn('w-2 h-2 rounded-sm', style.bg)} />
                  <span className="text-[10px] text-muted-foreground font-medium truncate max-w-[80px]">
                    {style.label}
                  </span>
                  <span className="text-[9px] text-muted-foreground/60 font-mono">
                    ({tierSegments.length})
                  </span>
                </div>
              )}

              {/* Tier track background */}
              <div className="absolute inset-0 bg-muted/30 rounded border border-transparent group-hover:border-muted-foreground/20 transition-colors" />

              {/* Segments */}
              {tierSegments.map((segment, idx) => {
                const left = (segment.start / duration) * 100
                const width = Math.max(((segment.end - segment.start) / duration) * 100, 0.3)
                const isSelected = selectedSegment?.start === segment.start &&
                                   selectedSegment?.end === segment.end &&
                                   selectedSegment?.tier === segment.tier
                const hasConfidence = segment.confidence !== undefined

                const tooltipText = hasConfidence
                  ? `${segment.label || '(no label)'}\n${formatTime(segment.start)} - ${formatTime(segment.end)}\nConfidence: ${Math.round((segment.confidence || 0) * 100)}%`
                  : `${segment.label || '(no label)'}\n${formatTime(segment.start)} - ${formatTime(segment.end)}`

                return (
                  <Tooltip
                    key={`${segment.start}-${segment.end}-${idx}`}
                    content={tooltipText}
                  >
                    <div
                      className={cn(
                        'absolute top-0.5 bottom-0.5 rounded-sm cursor-pointer transition-all',
                        style.bg,
                        hasConfidence ? `opacity-${Math.max(40, Math.round((segment.confidence || 0) * 60 + 40))}` : 'opacity-80',
                        'hover:opacity-100 hover:ring-1 hover:ring-white/50',
                        isSelected && 'ring-2 ring-white ring-offset-1 ring-offset-background'
                      )}
                      style={{
                        left: `${left}%`,
                        width: `${width}%`,
                        opacity: hasConfidence ? 0.4 + (segment.confidence || 0) * 0.6 : 0.8,
                      }}
                      onClick={(e) => {
                        e.stopPropagation()
                        onSegmentClick?.(segment)
                      }}
                    >
                      {/* Label inside segment if wide enough */}
                      {showLabels && width > 4 && (
                        <span className="absolute inset-0 flex items-center justify-center text-[9px] text-white truncate px-0.5 font-medium drop-shadow-sm">
                          {segment.label}
                        </span>
                      )}
                    </div>
                  </Tooltip>
                )
              })}
            </div>
          )
        })}

        {/* Empty state */}
        {tierCount === 0 && (
          <div className="h-16 flex items-center justify-center text-xs text-muted-foreground">
            <Layers className="w-4 h-4 mr-2 opacity-50" />
            No segments to display
          </div>
        )}

        {/* Playhead */}
        <div
          className="absolute top-0 w-0.5 bg-red-500 pointer-events-none z-20"
          style={{
            left: `${playheadPosition}%`,
            height: `${Math.max(32, tierCount * 32 + 8)}px`,
          }}
        >
          <div className="absolute -top-1 left-1/2 -translate-x-1/2 w-3 h-3 bg-red-500 rounded-full" />
        </div>
      </div>

      {/* Tier legend (compact) */}
      {tierCount > 0 && (
        <div className="flex flex-wrap gap-2 mt-3 pt-2 border-t">
          {Object.keys(segmentsByTier).map(tier => {
            const style = getTierStyle(tier)
            const count = segmentsByTier[tier].length
            return (
              <div key={tier} className="flex items-center gap-1 text-[10px]">
                <span className={cn('w-2 h-2 rounded-sm', style.bg)} />
                <span className="text-muted-foreground">{style.label}</span>
                <span className="font-mono text-muted-foreground/60">({count})</span>
              </div>
            )
          })}
        </div>
      )}
    </div>
  )
}
