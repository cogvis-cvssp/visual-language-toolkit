import React, { useCallback } from 'react'
import { cn } from '@/lib/utils'
import { useAnnotationStore, type AnnotationSegment, type TierConfig } from '@/stores/useAnnotationStore'
import { SegmentBlock } from './SegmentBlock'
import { DrawOverlay } from './DrawOverlay'

// ============================================================================
// Constants
// ============================================================================

export const TRACK_HEIGHT = 48

// ============================================================================
// Types
// ============================================================================

export interface TierTrackProps {
  /** Tier configuration */
  tier: TierConfig
  /** Segments belonging to this tier (already viewport-culled) */
  segments: AnnotationSegment[]
  /** Visible time window start */
  viewStart: number
  /** Visible time window end */
  viewEnd: number
  /** Total timeline duration */
  duration: number
  /** Currently selected segment IDs */
  selectedIds: Set<string>
  /** Currently hovered segment ID */
  hoveredId: string | null
  /** Whether this tier is the active tier */
  isActive: boolean
  /** Click on empty area to seek */
  onSeek: (time: number) => void
  /** Index for alternating background */
  index: number
}

// ============================================================================
// Component
// ============================================================================

export function TierTrack({
  tier,
  segments,
  viewStart,
  viewEnd,
  duration,
  selectedIds,
  hoveredId,
  isActive,
  onSeek,
  index,
}: TierTrackProps) {
  const editMode = useAnnotationStore(s => s.editMode)

  const handleTrackClick = useCallback(
    (e: React.MouseEvent<HTMLDivElement>) => {
      // Only handle clicks on the track background, not on segments
      if ((e.target as HTMLElement).closest('[data-segment]')) return

      const rect = e.currentTarget.getBoundingClientRect()
      const x = e.clientX - rect.left
      const pct = x / rect.width
      const time = viewStart + pct * (viewEnd - viewStart)

      if (editMode === 'select') {
        onSeek(Math.max(0, Math.min(duration, time)))
      }
    },
    [viewStart, viewEnd, duration, onSeek, editMode]
  )

  return (
    <div className="flex" style={{ height: TRACK_HEIGHT }} role="group" aria-label={`${tier.name} tier track`}>
      {/* Tier label */}
      <div
        className={cn(
          'flex-shrink-0 w-[100px] flex items-center gap-1.5 px-2 border-r border-border/30',
          isActive && 'bg-white/5'
        )}
      >
        {/* Active indicator */}
        <div
          className={cn(
            'w-2 h-2 rounded-full flex-shrink-0 transition-colors',
            isActive ? 'ring-1 ring-white/50' : 'opacity-70'
          )}
          style={{ backgroundColor: tier.color }}
        />
        <span
          className={cn(
            'text-xs font-mono truncate',
            isActive ? 'text-foreground' : 'text-muted-foreground'
          )}
          title={tier.name}
        >
          {tier.name}
        </span>
      </div>

      {/* Track area */}
      <div
        className={cn(
          'flex-1 relative border-b border-border/20',
          index % 2 === 0 ? 'bg-muted/10' : 'bg-muted/20',
          editMode === 'select' ? 'cursor-crosshair' : 'cursor-cell'
        )}
        onClick={handleTrackClick}
        role="listbox"
        aria-label={`${tier.name} tier`}
        aria-orientation="horizontal"
      >
        {editMode === 'draw' && (
          <DrawOverlay
            tierName={tier.name}
            tierColor={tier.color}
            viewStart={viewStart}
            viewEnd={viewEnd}
            duration={duration}
          />
        )}
        {segments.map((segment) => (
          <SegmentBlock
            key={segment.id}
            segment={segment}
            color={tier.color}
            viewStart={viewStart}
            viewEnd={viewEnd}
            duration={duration}
            isSelected={selectedIds.has(segment.id)}
            isHovered={hoveredId === segment.id}
          />
        ))}
      </div>
    </div>
  )
}

export default TierTrack
