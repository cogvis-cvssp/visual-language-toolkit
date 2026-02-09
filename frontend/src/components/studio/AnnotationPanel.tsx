import { FileText } from 'lucide-react'
import { Card, CardContent, CardHeader, CardTitle } from '@/components/ui/Card'
import { AnnotationTierDisplay } from '@/components/viewer/AnnotationTierDisplay'

interface AnnotationPanelProps {
  annotationData: {
    segments: Array<{ start: number; end: number; tier: string; label?: string }>
    tiers: string[]
    count: number
  }
  visibleAnnotationTiers: string[]
  onVisibleTiersChange: (tiers: string[]) => void
  duration: number
  currentTime: number
  timelineZoom: number
  onSeek: (time: number) => void
}

export function AnnotationPanel({
  annotationData, visibleAnnotationTiers, onVisibleTiersChange,
  duration, currentTime, timelineZoom, onSeek,
}: AnnotationPanelProps) {
  return (
    <Card variant="technical">
      <CardHeader className="py-2 px-3">
        <CardTitle className="text-xs flex items-center gap-2">
          <FileText className="w-3 h-3" />Annotations
          <span className="text-[10px] text-muted-foreground ml-2">{annotationData.count} annotations across {annotationData.tiers.length} tiers</span>
        </CardTitle>
      </CardHeader>
      <CardContent className="py-3 px-3 overflow-x-auto">
        <div style={{ width: `${timelineZoom * 100}%`, minWidth: '100%' }}>
          <AnnotationTierDisplay
            segments={annotationData.segments}
            tiers={annotationData.tiers}
            visibleTiers={visibleAnnotationTiers}
            onVisibleTiersChange={onVisibleTiersChange}
            duration={duration}
            currentTime={currentTime}
            onSeek={onSeek}
          />
        </div>
      </CardContent>
    </Card>
  )
}

/** Loading state for annotations */
export function AnnotationLoadingState() {
  return (
    <Card variant="technical">
      <CardContent className="py-6 text-center">
        <div className="flex items-center justify-center gap-2">
          <div className="w-4 h-4 border-2 border-primary border-t-transparent rounded-full animate-spin" />
          <span className="text-xs text-muted-foreground">Loading annotations...</span>
        </div>
      </CardContent>
    </Card>
  )
}

/** Empty state when no ELAN file paired */
export function AnnotationEmptyState() {
  return (
    <Card variant="technical" className="border-dashed">
      <CardContent className="py-6 text-center">
        <FileText className="w-6 h-6 mx-auto mb-2 text-muted-foreground" />
        <p className="text-xs text-muted-foreground mb-1">No annotation file paired</p>
        <p className="text-[10px] text-muted-foreground">Pair an ELAN annotation file with this video in the project</p>
      </CardContent>
    </Card>
  )
}
