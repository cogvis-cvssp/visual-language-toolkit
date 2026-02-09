import { lazy, Suspense } from 'react'
import { useNavigate } from 'react-router-dom'
import { Activity, Square, ChevronRight } from 'lucide-react'
import { Card, CardContent, CardHeader, CardTitle } from '@/components/ui/Card'
import { Button } from '@/components/ui/Button'
import { PoseViewer2D } from '@/components/PoseViewer2D'
import { cn } from '@/lib/utils'
import type { PoseViewMode } from './ViewModeToolbar'

const PoseViewer3D = lazy(() =>
  import('@/components/viewer/PoseViewer3D')
    .then((m) => ({ default: m.PoseViewer3D }))
    .catch(() => ({
      default: () => (
        <div className="flex items-center justify-center h-full text-muted-foreground font-mono text-sm">
          3D viewer unavailable
        </div>
      ),
    }))
)

interface PoseViewerPanelProps {
  hasPoseFeatures: boolean
  poseViewMode: PoseViewMode
  poseFrame: { data: number[][]; confidence?: number[] } | undefined
  poseMetadata: { format?: string; fps?: number; num_frames?: number } | undefined
}

export function PoseViewerPanel({
  hasPoseFeatures, poseViewMode, poseFrame, poseMetadata,
}: PoseViewerPanelProps) {
  const navigate = useNavigate()

  return (
    <div className={cn('flex-[1] min-w-0 border-l border-border pl-3 flex flex-col gap-3', !hasPoseFeatures && 'opacity-60')}>
      <Card variant="technical">
        <CardHeader className="py-2 px-3">
          <CardTitle className="text-xs flex items-center gap-2">
            <Activity className="w-3 h-3" />Body Tracking
            <span className="text-[10px] text-muted-foreground ml-auto">{poseViewMode.toUpperCase()}</span>
          </CardTitle>
        </CardHeader>
        <CardContent className="flex items-center justify-center p-2">
          {hasPoseFeatures ? (
            poseViewMode === '2d' ? (
              <PoseViewer2D poseData={poseFrame?.data} confidence={poseFrame?.confidence} format={poseMetadata?.format} width={280} height={280} showConfidence />
            ) : (
              <Suspense fallback={<div className="w-[280px] h-[280px] flex items-center justify-center text-sm text-muted-foreground">Loading 3D viewer...</div>}>
                <PoseViewer3D
                  bodyData={poseFrame?.data ? { joints: poseFrame.data, confidence: poseFrame.confidence } : undefined}
                  viewMode="skeleton"
                  showBody
                  width={280}
                  height={280}
                />
              </Suspense>
            )
          ) : (
            <div className="w-full aspect-square flex items-center justify-center text-center p-4">
              <div>
                <Square className="w-8 h-8 mx-auto mb-2 text-muted-foreground" />
                <p className="text-xs text-muted-foreground mb-3">No body tracking data</p>
                <Button variant="tool" size="sm" onClick={() => navigate('/')}>
                  <ChevronRight className="w-3 h-3 mr-1" />Project
                </Button>
              </div>
            </div>
          )}
        </CardContent>
      </Card>
      {hasPoseFeatures && poseMetadata && (
        <div className="space-y-1 px-2 text-xs text-muted-foreground font-mono">
          <div className="flex justify-between"><span>FPS</span><span>{poseMetadata.fps ?? '?'}</span></div>
          <div className="flex justify-between"><span>Frames</span><span>{poseMetadata.num_frames ?? '?'}</span></div>
          <div className="flex justify-between"><span>Format</span><span>{poseMetadata.format ?? '?'}</span></div>
        </div>
      )}
    </div>
  )
}
