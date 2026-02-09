import { Layers, ZoomIn, ZoomOut } from 'lucide-react'
import { Card, CardContent, CardHeader, CardTitle } from '@/components/ui/Card'
import { Button } from '@/components/ui/Button'
import { Tooltip } from '@/components/ui/Tooltip'
import { Timeline } from '@/components/Timeline'
import type { Segment } from '@/types'

interface SegmentTimelineProps {
  duration: number
  currentTime: number
  segments: Segment[]
  selectedSegment: Segment | undefined
  timelineZoom: number
  onSeek: (time: number) => void
  onSegmentClick: (segment: Segment) => void
  onZoomIn: () => void
  onZoomOut: () => void
  onZoomReset: () => void
}

export function SegmentTimeline({
  duration, currentTime, segments, selectedSegment,
  timelineZoom, onSeek, onSegmentClick,
  onZoomIn, onZoomOut, onZoomReset,
}: SegmentTimelineProps) {
  return (
    <Card variant="technical">
      <CardHeader className="py-2 px-3">
        <div className="flex items-center justify-between">
          <CardTitle className="text-xs flex items-center gap-2">
            <Layers className="w-3 h-3" />Timeline
            <span className="text-[10px] text-muted-foreground ml-2">{segments.length} segments</span>
          </CardTitle>
          <div className="flex items-center gap-0.5">
            <Tooltip content="Zoom out"><Button variant="ghost" size="icon" className="h-6 w-6" onClick={onZoomOut}><ZoomOut className="w-3 h-3" /></Button></Tooltip>
            <Button variant="ghost" size="sm" className="h-6 text-[10px] font-mono px-1.5" onClick={onZoomReset}>{timelineZoom.toFixed(1)}x</Button>
            <Tooltip content="Zoom in"><Button variant="ghost" size="icon" className="h-6 w-6" onClick={onZoomIn}><ZoomIn className="w-3 h-3" /></Button></Tooltip>
          </div>
        </div>
      </CardHeader>
      <CardContent className="py-3 px-3 overflow-x-auto">
        <div style={{ width: `${timelineZoom * 100}%`, minWidth: '100%' }}>
          <Timeline duration={duration} currentTime={currentTime} segments={segments} onSeek={onSeek} onSegmentClick={onSegmentClick} selectedSegment={selectedSegment} zoom={timelineZoom} showLabels />
        </div>
      </CardContent>
    </Card>
  )
}

/** Empty state when segments toggle is on but no features extracted */
export function EmptySegmentTimeline() {
  return (
    <Card variant="technical" className="border-dashed">
      <CardContent className="py-6 text-center">
        <Layers className="w-6 h-6 mx-auto mb-2 text-muted-foreground" />
        <p className="text-xs text-muted-foreground mb-1">No segments available</p>
        <p className="text-[10px] text-muted-foreground">Run auto-segmentation in Process page</p>
      </CardContent>
    </Card>
  )
}
