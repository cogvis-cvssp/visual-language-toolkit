import { cn } from '@/lib/utils'

interface TimelineSkeletonProps {
  /** Number of tier tracks to show */
  tierCount?: number
  /** Height of each track in pixels */
  trackHeight?: number
  /** Additional CSS classes */
  className?: string
}

/**
 * TimelineSkeleton Component
 *
 * A skeleton loading state for the timeline component.
 * Shows animated placeholder tracks while segments are being fetched.
 */
export function TimelineSkeleton({
  tierCount = 3,
  trackHeight = 28,
  className,
}: TimelineSkeletonProps) {
  return (
    <div className={cn('select-none animate-pulse', className)}>
      {/* Header skeleton */}
      <div className="flex items-center justify-between mb-2 px-1">
        <div className="flex items-center gap-2">
          {/* Time display skeleton */}
          <div className="h-4 w-24 bg-muted rounded" />
          {/* Selection info skeleton */}
          <div className="h-3 w-16 bg-muted/50 rounded" />
        </div>
        <div className="flex items-center gap-1">
          {/* Action buttons skeleton */}
          {Array.from({ length: 5 }).map((_, i) => (
            <div
              key={i}
              className="h-6 w-6 bg-muted rounded"
              style={{ animationDelay: `${i * 50}ms` }}
            />
          ))}
        </div>
      </div>

      {/* Timeline tracks skeleton */}
      <div className="relative">
        {/* Background track */}
        <div className="absolute inset-x-0 h-2 bg-muted/30 rounded top-0" />

        {/* Tier tracks */}
        {Array.from({ length: tierCount }).map((_, tierIndex) => (
          <div
            key={tierIndex}
            className="relative mt-1 group"
            style={{ height: trackHeight }}
          >
            {/* Tier label skeleton */}
            <div className="absolute left-0 -translate-x-full pr-2 flex items-center gap-1 h-full">
              <div className="w-2 h-2 bg-muted rounded-sm" />
              <div className="h-3 w-16 bg-muted/50 rounded" />
            </div>

            {/* Tier track background */}
            <div className="absolute inset-0 bg-muted/20 rounded" />

            {/* Segment placeholders */}
            <div className="absolute inset-0 flex items-center gap-1 px-1">
              {Array.from({ length: 4 + tierIndex }).map((_, segIndex) => {
                // Vary widths to look realistic
                const widths = ['8%', '12%', '6%', '15%', '10%', '8%', '14%']
                const width = widths[(tierIndex * 3 + segIndex) % widths.length]
                return (
                  <div
                    key={segIndex}
                    className="h-5 bg-muted/60 rounded"
                    style={{
                      width,
                      animationDelay: `${(tierIndex * 100 + segIndex * 50)}ms`,
                    }}
                  />
                )
              })}
            </div>
          </div>
        ))}

        {/* Playhead skeleton */}
        <div
          className="absolute top-0 w-0.5 bg-muted/50 z-20"
          style={{
            left: '25%',
            height: `${Math.max(32, tierCount * trackHeight + 8)}px`,
          }}
        >
          <div className="absolute -top-1 left-1/2 -translate-x-1/2 w-3 h-3 bg-muted/50 rounded-full" />
        </div>
      </div>

      {/* Tier legend skeleton */}
      <div className="flex flex-wrap gap-2 mt-3 pt-2 border-t border-muted/30">
        {Array.from({ length: tierCount }).map((_, i) => (
          <div key={i} className="flex items-center gap-1">
            <div className="w-2 h-2 bg-muted rounded-sm" />
            <div className="h-3 w-12 bg-muted/50 rounded" />
            <div className="h-3 w-6 bg-muted/30 rounded" />
          </div>
        ))}
      </div>
    </div>
  )
}

export default TimelineSkeleton
