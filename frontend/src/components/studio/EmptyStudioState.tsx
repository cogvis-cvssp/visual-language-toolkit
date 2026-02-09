import { useState } from 'react'
import { useNavigate } from 'react-router-dom'
import { AlertCircle, ChevronRight, Info, Video } from 'lucide-react'
import { Button } from '@/components/ui/Button'
import { Input } from '@/components/ui/Input'
import { ModeTabBar } from './ModeTabBar'
import type { StudioMode } from '@/hooks/useStudioMode'

interface EmptyStudioStateProps {
  mode: StudioMode
  onModeChange: (m: StudioMode) => void
  currentVideoPath: string | undefined
  setCurrentVideoPath: (p: string) => void
  currentPosePath: string | undefined
  setCurrentPosePath: (p: string) => void
  currentSegmentsPath: string | undefined
  setCurrentSegmentsPath: (p: string) => void
}

export function EmptyStudioState({
  mode, onModeChange,
  currentVideoPath, setCurrentVideoPath,
  currentPosePath, setCurrentPosePath,
  currentSegmentsPath, setCurrentSegmentsPath,
}: EmptyStudioStateProps) {
  const navigate = useNavigate()
  const [showPathInputs, setShowPathInputs] = useState(false)

  return (
    <div className="h-full flex flex-col bg-background">
      <div className="border-b bg-card/50">
        <div className="flex items-center gap-2 px-4 py-2">
          <Video className="w-4 h-4 text-primary" />
          <span className="text-sm font-medium">Studio</span>
          <div className="h-4 w-px bg-border mx-2" />
          <ModeTabBar mode={mode} onModeChange={onModeChange} />
        </div>
      </div>
      <div className="flex-1 flex items-center justify-center p-6">
        <div className="technical-panel p-8 text-center max-w-md">
          <AlertCircle className="w-12 h-12 mx-auto mb-4 text-muted-foreground" />
          <h2 className="text-lg font-medium mb-2">No video loaded</h2>
          <p className="text-sm text-muted-foreground mb-6">
            Load a video from your project, or switch to Segment mode.
          </p>
          <div className="flex flex-col gap-2">
            <Button variant="tool" onClick={() => navigate('/')}>
              <ChevronRight className="w-4 h-4 mr-2" />Go to Project
            </Button>
            <Button variant="outline" onClick={() => setShowPathInputs(true)}>
              <Info className="w-4 h-4 mr-2" />Enter Paths Manually
            </Button>
          </div>
          {showPathInputs && (
            <div className="mt-6 space-y-3 text-left">
              <div>
                <label className="text-xs text-muted-foreground block mb-1">Video path</label>
                <Input placeholder="/path/to/video.mp4" value={currentVideoPath || ''} onChange={(e) => setCurrentVideoPath(e.target.value)} className="font-mono text-xs" />
              </div>
              <div>
                <label className="text-xs text-muted-foreground block mb-1">Pose path</label>
                <Input placeholder="/path/to/poses.h5" value={currentPosePath || ''} onChange={(e) => setCurrentPosePath(e.target.value)} className="font-mono text-xs" />
              </div>
              <div>
                <label className="text-xs text-muted-foreground block mb-1">Segments path</label>
                <Input placeholder="/path/to/segments.eaf" value={currentSegmentsPath || ''} onChange={(e) => setCurrentSegmentsPath(e.target.value)} className="font-mono text-xs" />
              </div>
            </div>
          )}
        </div>
      </div>
    </div>
  )
}
