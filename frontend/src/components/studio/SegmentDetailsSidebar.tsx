import { Target, X, SkipBack, SkipForward, Percent } from 'lucide-react'
import { Button } from '@/components/ui/Button'
import { formatTime } from '@/lib/utils'
import type { Segment } from '@/types'

interface SegmentDetailsSidebarProps {
  segment: Segment
  onClose: () => void
  onSeekToStart: () => void
  onSeekToEnd: () => void
}

export function SegmentDetailsSidebar({ segment, onClose, onSeekToStart, onSeekToEnd }: SegmentDetailsSidebarProps) {
  return (
    <div className="w-72 border-l bg-card/50 flex flex-col">
      <div className="p-3 border-b flex items-center justify-between">
        <div className="flex items-center gap-2">
          <Target className="w-4 h-4 text-primary" />
          <span className="text-xs font-medium">Segment Details</span>
        </div>
        <Button variant="ghost" size="icon" className="h-6 w-6" onClick={onClose}>
          <X className="w-3 h-3" />
        </Button>
      </div>
      <div className="flex-1 overflow-auto p-3 space-y-4">
        <div>
          <label className="text-[10px] text-muted-foreground block mb-1">Label</label>
          <p className="font-mono text-sm bg-muted px-2 py-1">{segment.label || '(empty)'}</p>
        </div>
        <div className="grid grid-cols-2 gap-2">
          <div>
            <label className="text-[10px] text-muted-foreground block mb-1">Start</label>
            <p className="font-mono text-xs bg-muted px-2 py-1">{formatTime(segment.start)}</p>
          </div>
          <div>
            <label className="text-[10px] text-muted-foreground block mb-1">End</label>
            <p className="font-mono text-xs bg-muted px-2 py-1">{formatTime(segment.end)}</p>
          </div>
        </div>
        <div>
          <label className="text-[10px] text-muted-foreground block mb-1">Duration</label>
          <p className="font-mono text-xs bg-muted px-2 py-1">{(segment.end - segment.start).toFixed(3)}s</p>
        </div>
        <div>
          <label className="text-[10px] text-muted-foreground block mb-1">Tier</label>
          <p className="font-mono text-xs bg-muted px-2 py-1">{segment.tier}</p>
        </div>
        {segment.confidence !== undefined && (
          <div>
            <label className="text-[10px] text-muted-foreground block mb-1">
              <Percent className="w-3 h-3 inline mr-1" />Confidence
            </label>
            <div className="bg-muted px-2 py-1">
              <div className="flex items-center justify-between mb-1">
                <span className="font-mono text-xs">{(segment.confidence * 100).toFixed(1)}%</span>
              </div>
              <div className="h-1 bg-background">
                <div className="h-full bg-primary transition-all" style={{ width: `${segment.confidence * 100}%` }} />
              </div>
            </div>
          </div>
        )}
        <div className="pt-2 space-y-2">
          <Button variant="outline" size="sm" className="w-full text-xs" onClick={onSeekToStart}>
            <SkipBack className="w-3 h-3 mr-2" />Go to start
          </Button>
          <Button variant="outline" size="sm" className="w-full text-xs" onClick={onSeekToEnd}>
            <SkipForward className="w-3 h-3 mr-2" />Go to end
          </Button>
        </div>
      </div>
    </div>
  )
}
