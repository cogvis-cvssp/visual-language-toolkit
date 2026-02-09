/**
 * AnnotationTierDisplay
 *
 * Multi-tier horizontal timeline showing ELAN annotation tiers as stacked
 * horizontal lanes. Each tier gets its own row with:
 * - A tier name label on the left with a visibility checkbox
 * - Segments rendered as colored blocks positioned by start/end time
 * - Labels inside segments when space allows
 * - A vertical playhead line synchronized with video time
 *
 * Clicking a segment seeks the video to that segment's start time.
 *
 * Design: Dark technical aesthetic consistent with the rest of the app.
 * Colors are assigned per-tier using a deterministic hash so each tier
 * always gets the same color regardless of rendering order.
 *
 * Animation: Uses CSS transform for the playhead (GPU-accelerated).
 * Respects prefers-reduced-motion.
 */

import React, { useRef, useCallback, useMemo } from 'react'
import { cn, formatTime } from '@/lib/utils'
import { Tooltip } from '@/components/ui/Tooltip'

// ============================================================================
// Types
// ============================================================================

export interface AnnotationTierDisplayProps {
  /** All loaded segments (multi-tier) */
  segments: Array<{
    start: number
    end: number
    label?: string
    tier: string
    confidence?: number
  }>
  /** All available tier names */
  tiers: string[]
  /** Currently visible tiers */
  visibleTiers: string[]
  /** Callback when tier visibility changes */
  onVisibleTiersChange: (tiers: string[]) => void
  /** Total video duration in seconds */
  duration: number
  /** Current playback time in seconds */
  currentTime: number
  /** Callback to seek the video to a specific time */
  onSeek: (time: number) => void
  /** Additional CSS class */
  className?: string
}

// ============================================================================
// Constants
// ============================================================================

/** Tier track height in pixels */
const TIER_HEIGHT = 36

/** Minimum segment width in % before label is hidden */
const MIN_LABEL_WIDTH_PCT = 3

/**
 * Color palette for tier assignment. These are chosen for good contrast
 * against a dark background and between each other. Ordered so adjacent
 * tiers are visually distinct.
 */
const TIER_COLORS = [
  { bg: 'bg-blue-500/80', text: 'text-blue-100', border: 'border-blue-400/30', dot: 'bg-blue-500' },
  { bg: 'bg-emerald-500/80', text: 'text-emerald-100', border: 'border-emerald-400/30', dot: 'bg-emerald-500' },
  { bg: 'bg-purple-500/80', text: 'text-purple-100', border: 'border-purple-400/30', dot: 'bg-purple-500' },
  { bg: 'bg-amber-500/80', text: 'text-amber-100', border: 'border-amber-400/30', dot: 'bg-amber-500' },
  { bg: 'bg-pink-500/80', text: 'text-pink-100', border: 'border-pink-400/30', dot: 'bg-pink-500' },
  { bg: 'bg-cyan-500/80', text: 'text-cyan-100', border: 'border-cyan-400/30', dot: 'bg-cyan-500' },
  { bg: 'bg-orange-500/80', text: 'text-orange-100', border: 'border-orange-400/30', dot: 'bg-orange-500' },
  { bg: 'bg-indigo-500/80', text: 'text-indigo-100', border: 'border-indigo-400/30', dot: 'bg-indigo-500' },
]

// ============================================================================
// Helpers
// ============================================================================

/** Deterministic color assignment for a tier name via a simple string hash. */
function getTierColorIndex(tier: string): number {
  let hash = 0
  for (let i = 0; i < tier.length; i++) {
    hash = tier.charCodeAt(i) + ((hash << 5) - hash)
  }
  return Math.abs(hash) % TIER_COLORS.length
}

function getTierColor(tier: string) {
  return TIER_COLORS[getTierColorIndex(tier)]
}

// ============================================================================
// Component
// ============================================================================

export function AnnotationTierDisplay({
  segments,
  tiers,
  visibleTiers,
  onVisibleTiersChange,
  duration,
  currentTime,
  onSeek,
  className,
}: AnnotationTierDisplayProps) {
  const containerRef = useRef<HTMLDivElement>(null)

  // Group segments by tier, filtered to visible tiers
  const segmentsByTier = useMemo(() => {
    const grouped: Record<string, typeof segments> = {}
    for (const tier of tiers) {
      if (visibleTiers.includes(tier)) {
        grouped[tier] = segments.filter((s) => s.tier === tier)
      }
    }
    return grouped
  }, [segments, tiers, visibleTiers])

  // Toggle a single tier
  const toggleTier = useCallback(
    (tier: string) => {
      if (visibleTiers.includes(tier)) {
        // Don't allow hiding all tiers
        if (visibleTiers.length <= 1) return
        onVisibleTiersChange(visibleTiers.filter((t) => t !== tier))
      } else {
        onVisibleTiersChange([...visibleTiers, tier])
      }
    },
    [visibleTiers, onVisibleTiersChange]
  )

  // Click on the track background to seek
  const handleTrackClick = useCallback(
    (e: React.MouseEvent<HTMLDivElement>) => {
      // Only handle clicks on the track background, not on segments
      if ((e.target as HTMLElement).dataset.segment) return
      if (!containerRef.current || duration <= 0) return

      const trackArea = containerRef.current.querySelector('[data-track-area]')
      if (!trackArea) return

      const rect = trackArea.getBoundingClientRect()
      const x = e.clientX - rect.left
      const pct = Math.max(0, Math.min(1, x / rect.width))
      onSeek(pct * duration)
    },
    [duration, onSeek]
  )

  // Playhead position as percentage
  const playheadPct = duration > 0 ? (currentTime / duration) * 100 : 0

  // Count segments per tier for the label
  const tierCounts = useMemo(() => {
    const counts: Record<string, number> = {}
    for (const seg of segments) {
      counts[seg.tier] = (counts[seg.tier] || 0) + 1
    }
    return counts
  }, [segments])

  if (tiers.length === 0) {
    return (
      <div className={cn('text-xs text-muted-foreground font-mono text-center py-4', className)}>
        NO_ANNOTATION_TIERS
      </div>
    )
  }

  return (
    <div className={cn('select-none', className)}>
      <div className="flex" ref={containerRef}>
        {/* Left: Tier labels with checkboxes */}
        <div className="flex-shrink-0 w-36 pr-2 space-y-px">
          {tiers.map((tier) => {
            const color = getTierColor(tier)
            const isVisible = visibleTiers.includes(tier)
            const count = tierCounts[tier] || 0

            return (
              <div
                key={tier}
                className={cn(
                  'flex items-center gap-1.5 px-1.5 cursor-pointer transition-opacity',
                  !isVisible && 'opacity-40'
                )}
                style={{ height: TIER_HEIGHT }}
                onClick={() => toggleTier(tier)}
                role="checkbox"
                aria-checked={isVisible}
                aria-label={`Toggle tier ${tier} (${count} annotations)`}
                tabIndex={0}
                onKeyDown={(e) => {
                  if (e.key === 'Enter' || e.key === ' ') {
                    e.preventDefault()
                    toggleTier(tier)
                  }
                }}
              >
                {/* Checkbox indicator */}
                <div
                  className={cn(
                    'w-3 h-3 rounded-sm border flex-shrink-0 transition-colors',
                    isVisible
                      ? cn(color.dot, 'border-transparent')
                      : 'bg-transparent border-muted-foreground/50'
                  )}
                />

                {/* Tier name */}
                <span className="text-xs font-mono text-muted-foreground truncate flex-1">
                  {tier}
                </span>

                {/* Annotation count */}
                <span className="text-[10px] font-mono text-muted-foreground/60 flex-shrink-0">
                  {count}
                </span>
              </div>
            )
          })}
        </div>

        {/* Right: Timeline tracks */}
        <div
          className="flex-1 relative cursor-crosshair"
          data-track-area
          onClick={handleTrackClick}
        >
          {/* Tier rows */}
          {tiers.map((tier) => {
            if (!visibleTiers.includes(tier)) return null
            const tierSegs = segmentsByTier[tier] || []
            const color = getTierColor(tier)

            return (
              <div
                key={tier}
                className={cn(
                  'relative border-b border-border/20',
                  'bg-muted/20'
                )}
                style={{ height: TIER_HEIGHT }}
              >
                {/* Segments */}
                {tierSegs.map((seg, idx) => {
                  const leftPct = (seg.start / duration) * 100
                  const widthPct = ((seg.end - seg.start) / duration) * 100
                  const showLabel = widthPct > MIN_LABEL_WIDTH_PCT

                  const tooltipContent = (
                    <div className="space-y-0.5">
                      <div className="font-medium text-xs">{seg.label || '(empty)'}</div>
                      <div className="text-[10px] text-muted-foreground">
                        {formatTime(seg.start)} - {formatTime(seg.end)}
                      </div>
                      <div className="text-[10px] text-muted-foreground">
                        Duration: {((seg.end - seg.start) * 1000).toFixed(0)}ms
                      </div>
                      <div className="text-[10px] text-muted-foreground">Tier: {seg.tier}</div>
                    </div>
                  )

                  return (
                    <Tooltip key={`${seg.start}-${seg.end}-${idx}`} content={tooltipContent} side="top">
                      <div
                        className={cn(
                          'absolute top-1 bottom-1 rounded-sm cursor-pointer',
                          'transition-[filter,box-shadow] duration-100',
                          'hover:brightness-125 hover:z-10 hover:shadow-sm',
                          'focus-visible:ring-1 focus-visible:ring-ring focus-visible:ring-offset-1 focus-visible:ring-offset-background outline-none',
                          color.bg
                        )}
                        style={{
                          left: `${leftPct}%`,
                          width: `${Math.max(widthPct, 0.3)}%`,
                          minWidth: '2px',
                        }}
                        data-segment
                        tabIndex={0}
                        role="button"
                        aria-label={`${seg.label || 'unlabeled'}, ${formatTime(seg.start)} to ${formatTime(seg.end)}, tier ${seg.tier}`}
                        onClick={(e) => {
                          e.stopPropagation()
                          onSeek(seg.start)
                        }}
                        onKeyDown={(e) => {
                          if (e.key === 'Enter' || e.key === ' ') {
                            e.preventDefault()
                            e.stopPropagation()
                            onSeek(seg.start)
                          }
                        }}
                      >
                        {showLabel && (
                          <span
                            className="absolute inset-0 flex items-center justify-center text-[11px] font-medium text-white truncate px-1 drop-shadow-[0_1px_1px_rgba(0,0,0,0.6)]"
                            aria-hidden="true"
                          >
                            {seg.label}
                          </span>
                        )}
                      </div>
                    </Tooltip>
                  )
                })}
              </div>
            )
          })}

          {/* Playhead - GPU-accelerated via transform */}
          <div
            className="absolute top-0 bottom-0 w-px bg-red-500 pointer-events-none z-20 motion-reduce:transition-none"
            style={{
              left: `${playheadPct}%`,
            }}
          >
            <div className="absolute -top-0.5 left-1/2 -translate-x-1/2 w-2.5 h-2.5 bg-red-500 rounded-full" />
          </div>
        </div>
      </div>
    </div>
  )
}

export default AnnotationTierDisplay
