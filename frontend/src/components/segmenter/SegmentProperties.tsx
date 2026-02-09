import { Button } from '@/components/ui/Button'
import { cn } from '@/lib/utils'
import { formatTime } from '@/lib/utils'
import type { DualTimelineSegment } from './DualTimeline'

interface SegmentPropertiesProps {
  segment: DualTimelineSegment | null
  onSeekToSegment?: (segment: DualTimelineSegment) => void
}

export function SegmentProperties({ segment, onSeekToSegment }: SegmentPropertiesProps) {
  if (!segment) {
    return (
      <div className="p-4 text-center text-sm text-muted-foreground">
        Click a segment to view its properties
      </div>
    )
  }

  const sourceStyle = segment.source === 'ground_truth'
    ? { color: 'text-emerald-500', label: 'Ground Truth' }
    : { color: 'text-amber-500', label: 'Prediction' }

  return (
    <div className="p-4 space-y-4">
      <div className="flex items-center justify-between">
        <span className={cn('text-xs font-medium uppercase', sourceStyle.color)}>
          {sourceStyle.label}
        </span>
        {onSeekToSegment && (
          <Button variant="ghost" size="xs" onClick={() => onSeekToSegment(segment)}>
            Jump to
          </Button>
        )}
      </div>
      <div className="space-y-2">
        <div className="flex justify-between">
          <span className="text-xs text-muted-foreground">Label</span>
          <span className="text-sm font-medium">{segment.label || '(no label)'}</span>
        </div>
        <div className="flex justify-between">
          <span className="text-xs text-muted-foreground">Tier</span>
          <span className="text-sm font-mono">{segment.tier}</span>
        </div>
        <div className="flex justify-between">
          <span className="text-xs text-muted-foreground">Start</span>
          <span className="text-sm font-mono">{formatTime(segment.start)}</span>
        </div>
        <div className="flex justify-between">
          <span className="text-xs text-muted-foreground">End</span>
          <span className="text-sm font-mono">{formatTime(segment.end)}</span>
        </div>
        <div className="flex justify-between">
          <span className="text-xs text-muted-foreground">Duration</span>
          <span className="text-sm font-mono">
            {((segment.end - segment.start) * 1000).toFixed(0)}ms
          </span>
        </div>
        {segment.confidence !== undefined && (
          <div className="flex justify-between">
            <span className="text-xs text-muted-foreground">Confidence</span>
            <span className="text-sm font-mono">{(segment.confidence * 100).toFixed(1)}%</span>
          </div>
        )}
      </div>
    </div>
  )
}
