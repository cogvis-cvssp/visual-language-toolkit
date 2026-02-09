import { useState } from 'react'
import { ChevronDown, Info } from 'lucide-react'
import { Button } from '@/components/ui/Button'
import { Input } from '@/components/ui/Input'
import { cn } from '@/lib/utils'
import type { VideoInfo } from '@/types'

interface VideoSelectorProps {
  videos: VideoInfo[]
  selectedVideo: VideoInfo | null
  currentVideoPath: string | undefined
  onVideoSelect: (video: VideoInfo) => void
  showPathInputs: boolean
  onTogglePathInputs: () => void
}

export function VideoSelector({
  videos, selectedVideo, currentVideoPath, onVideoSelect,
  showPathInputs, onTogglePathInputs,
}: VideoSelectorProps) {
  const [showVideoDropdown, setShowVideoDropdown] = useState(false)

  return (
    <>
      <div className="relative">
        <Button variant="outline" size="sm" onClick={() => setShowVideoDropdown(!showVideoDropdown)} className="min-w-[200px] justify-between font-mono text-xs">
          <span className="truncate">{selectedVideo?.name || currentVideoPath?.split('/').pop() || 'Choose a video...'}</span>
          <ChevronDown className="w-3 h-3 ml-2 shrink-0" />
        </Button>
        {showVideoDropdown && (
          <div className="absolute top-full left-0 mt-1 w-80 max-h-60 overflow-auto bg-card border shadow-lg z-50">
            {videos.length > 0 ? videos.map((video) => (
              <button key={video.path} className="w-full px-3 py-2 text-left text-xs font-mono hover:bg-muted truncate border-b border-border/50 last:border-0" onClick={() => { onVideoSelect(video); setShowVideoDropdown(false) }}>
                {video.name}
              </button>
            )) : (
              <p className="px-3 py-2 text-xs text-muted-foreground font-mono">No videos found</p>
            )}
          </div>
        )}
      </div>
      <Button variant="ghost" size="sm" onClick={onTogglePathInputs} className={cn(showPathInputs && 'bg-muted')}>
        <Info className="w-4 h-4" />
      </Button>
    </>
  )
}

/** Path inputs row shown below toolbar */
export function PathInputsRow({
  currentPosePath, setCurrentPosePath,
  currentSegmentsPath, setCurrentSegmentsPath,
}: {
  currentPosePath: string | undefined
  setCurrentPosePath: (p: string) => void
  currentSegmentsPath: string | undefined
  setCurrentSegmentsPath: (p: string) => void
}) {
  return (
    <div className="flex items-center gap-2 px-4 py-2 border-t bg-muted/50">
      <span className="text-xs text-muted-foreground w-16">Pose:</span>
      <Input placeholder="/path/to/poses.h5" value={currentPosePath || ''} onChange={(e) => setCurrentPosePath(e.target.value)} className="flex-1 font-mono text-xs h-7" />
      <span className="text-xs text-muted-foreground w-16">Segments:</span>
      <Input placeholder="/path/to/segments.eaf" value={currentSegmentsPath || ''} onChange={(e) => setCurrentSegmentsPath(e.target.value)} className="flex-1 font-mono text-xs h-7" />
    </div>
  )
}
