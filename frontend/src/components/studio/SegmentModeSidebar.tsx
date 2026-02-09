import { BarChart2, Settings2, Keyboard } from 'lucide-react'
import { Card, CardContent, CardHeader, CardTitle } from '@/components/ui/Card'
import { Button } from '@/components/ui/Button'
import { MetricsPanel } from '@/components/segmenter/MetricsPanel'
import { SegmentProperties } from '@/components/segmenter/SegmentProperties'
import { SHORTCUT_HELP } from '@/components/segmenter/hooks'
import type { SegmentationMetrics } from '@/hooks/useSegmenterApi'
import type { DualTimelineSegment, DualTimelineHandle } from '@/components/segmenter'
import type { RefObject } from 'react'

interface SegmentModeSidebarProps {
  evaluationMetrics: SegmentationMetrics | null
  isEvaluating: boolean
  groundTruthCount: number
  predictionCount: number
  selectedSegment: DualTimelineSegment | null
  onSeekToSegment: (segment: DualTimelineSegment) => void
  showShortcutsHelp: boolean
  timelineRef: RefObject<DualTimelineHandle | null>
}

export function SegmentModeSidebar({
  evaluationMetrics, isEvaluating,
  groundTruthCount, predictionCount,
  selectedSegment, onSeekToSegment,
  showShortcutsHelp, timelineRef,
}: SegmentModeSidebarProps) {
  return (
    <div className="w-96 border-l flex flex-col bg-card/50">
      <Card className="m-6 border-0 shadow-none bg-transparent">
        <CardHeader className="pb-2 bg-gradient-to-r from-accent/20 to-transparent">
          <CardTitle className="text-base flex items-center gap-2"><BarChart2 className="w-5 h-5" />Metrics</CardTitle>
        </CardHeader>
        <CardContent className="p-0">
          <MetricsPanel metrics={evaluationMetrics} isLoading={isEvaluating} groundTruthCount={groundTruthCount} predictionCount={predictionCount} />
        </CardContent>
      </Card>
      <Card className="m-6 mt-0 border-0 shadow-none bg-transparent flex-1">
        <CardHeader className="pb-2 bg-gradient-to-r from-accent/20 to-transparent">
          <CardTitle className="text-base flex items-center gap-2"><Settings2 className="w-5 h-5" />Segment Properties</CardTitle>
        </CardHeader>
        <CardContent className="p-0">
          <SegmentProperties segment={selectedSegment} onSeekToSegment={onSeekToSegment} />
        </CardContent>
      </Card>

      {showShortcutsHelp && (
        <Card className="m-6 mt-0 border-0 shadow-none bg-transparent">
          <CardHeader className="pb-2 bg-gradient-to-r from-accent/20 to-transparent">
            <CardTitle className="text-base flex items-center gap-2"><Keyboard className="w-5 h-5" />Keyboard Shortcuts</CardTitle>
          </CardHeader>
          <CardContent className="p-0">
            <div className="p-4 space-y-1.5 max-h-48 overflow-auto">
              {SHORTCUT_HELP.map((shortcut, idx) => (
                <div key={idx} className="flex justify-between text-sm">
                  <span className="text-muted-foreground">{shortcut.action}</span>
                  <span className="font-mono bg-muted px-1.5 py-0.5 rounded text-xs">{shortcut.keys}</span>
                </div>
              ))}
            </div>
          </CardContent>
        </Card>
      )}

      <div className="p-6 border-t mt-auto">
        <div className="text-sm text-muted-foreground mb-2">Quick Actions</div>
        <div className="flex flex-wrap gap-2">
          <Button variant="outline" size="sm" onClick={() => timelineRef.current?.resetZoom()}>Reset Zoom</Button>
          <Button variant="outline" size="sm" onClick={() => timelineRef.current?.fitToView()}>Fit to View</Button>
        </div>
      </div>
    </div>
  )
}
