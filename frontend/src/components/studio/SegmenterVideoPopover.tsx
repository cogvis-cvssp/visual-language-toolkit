import { useEffect, useRef } from 'react'
import { FolderOpen, FileText, X } from 'lucide-react'
import { Input } from '@/components/ui/Input'
import { WorkspaceVideoSelector } from '@/components/segmenter'
import { cn } from '@/lib/utils'
import type { SegmenterInputMode } from '@/hooks/useSegmenterData'

interface SegmenterVideoPopoverProps {
  inputMode: SegmenterInputMode
  setInputMode: (m: SegmenterInputMode) => void
  videoPath: string
  elanPath: string
  anglesPath: string
  hamerPath: string
  setVideoPath: (p: string) => void
  setElanPath: (p: string) => void
  setAnglesPath: (p: string) => void
  setHamerPath: (p: string) => void
  outputPath: string
  onClose: () => void
}

export function SegmenterVideoPopover({
  inputMode, setInputMode,
  videoPath, elanPath, anglesPath, hamerPath,
  setVideoPath, setElanPath, setAnglesPath, setHamerPath,
  outputPath, onClose,
}: SegmenterVideoPopoverProps) {
  const popoverRef = useRef<HTMLDivElement>(null)

  useEffect(() => {
    function handleClickOutside(e: MouseEvent) {
      if (popoverRef.current && !popoverRef.current.contains(e.target as Node)) onClose()
    }
    const timer = setTimeout(() => document.addEventListener('mousedown', handleClickOutside), 0)
    return () => { clearTimeout(timer); document.removeEventListener('mousedown', handleClickOutside) }
  }, [onClose])

  useEffect(() => {
    function handleKeyDown(e: KeyboardEvent) { if (e.key === 'Escape') { e.stopPropagation(); onClose() } }
    document.addEventListener('keydown', handleKeyDown)
    return () => document.removeEventListener('keydown', handleKeyDown)
  }, [onClose])

  return (
    <div ref={popoverRef} className="absolute left-0 right-0 top-full z-30 bg-background border-b shadow-lg transition-all duration-150" role="dialog" aria-label="Video source selection">
      <div className="flex items-center gap-3 px-4 py-2 border-b bg-muted/20">
        <span className="text-xs text-muted-foreground font-medium">Source:</span>
        <div className="flex items-center gap-1 bg-muted p-0.5 rounded-sm">
          <button className={cn('flex items-center gap-1.5 px-3 py-1 text-xs font-medium rounded-sm transition-colors', inputMode === 'workspace' ? 'bg-background text-foreground shadow-sm' : 'text-muted-foreground hover:text-foreground')} onClick={() => setInputMode('workspace')}>
            <FolderOpen className="w-3 h-3" />Workspace
          </button>
          <button className={cn('flex items-center gap-1.5 px-3 py-1 text-xs font-medium rounded-sm transition-colors', inputMode === 'manual' ? 'bg-background text-foreground shadow-sm' : 'text-muted-foreground hover:text-foreground')} onClick={() => setInputMode('manual')}>
            <FileText className="w-3 h-3" />Manual Paths
          </button>
        </div>
        <button onClick={onClose} className="ml-auto p-1 text-muted-foreground hover:text-foreground transition-colors" aria-label="Close"><X className="w-4 h-4" /></button>
      </div>
      {inputMode === 'workspace' ? (
        <div className="max-h-80 overflow-auto">
          <WorkspaceVideoSelector
            selectedVideoPath={videoPath}
            featureScanPath={outputPath}
            onSelect={(video) => {
              setVideoPath(video.videoPath)
              if (video.elanPath) setElanPath(video.elanPath)
              if (video.anglesPath) setAnglesPath(video.anglesPath)
              if (video.hamerPath) setHamerPath(video.hamerPath)
              onClose()
            }}
          />
        </div>
      ) : (
        <div className="p-4 space-y-3">
          <div className="grid grid-cols-2 gap-3">
            <div className="flex items-center gap-2">
              <span className="text-xs text-muted-foreground w-16 flex-shrink-0">Video:</span>
              <Input value={videoPath} onChange={(e) => setVideoPath(e.target.value)} placeholder="/path/to/video.mp4" mono inputSize="sm" className="flex-1" />
            </div>
            <div className="flex items-center gap-2">
              <span className="text-xs text-muted-foreground w-16 flex-shrink-0">ELAN:</span>
              <Input value={elanPath} onChange={(e) => setElanPath(e.target.value)} placeholder="/path/to/annotations.eaf" mono inputSize="sm" className="flex-1" />
            </div>
          </div>
          <div className="grid grid-cols-2 gap-3">
            <div className="flex items-center gap-2">
              <span className="text-xs text-muted-foreground w-16 flex-shrink-0">Angles:</span>
              <Input value={anglesPath} onChange={(e) => setAnglesPath(e.target.value)} placeholder="/path/to/angles.h5" mono inputSize="sm" className="flex-1" />
            </div>
            <div className="flex items-center gap-2">
              <span className="text-xs text-muted-foreground w-16 flex-shrink-0">HaMeR:</span>
              <Input value={hamerPath} onChange={(e) => setHamerPath(e.target.value)} placeholder="/path/to/hamer.h5" mono inputSize="sm" className="flex-1" />
            </div>
          </div>
        </div>
      )}
    </div>
  )
}
