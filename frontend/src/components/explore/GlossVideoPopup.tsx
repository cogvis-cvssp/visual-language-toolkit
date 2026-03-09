import { useState, useCallback, useMemo } from 'react'
import { useNavigate } from 'react-router-dom'
import { Play, ExternalLink, Clock, FileText, User, Loader2 } from 'lucide-react'
import {
  Dialog,
  DialogContent,
  DialogHeader,
  DialogTitle,
  DialogDescription,
} from '@/components/ui/Dialog'
import { Button } from '@/components/ui/Button'
import { VideoPlayer } from '@/components/VideoPlayer'
import { useGlossOccurrences } from '@/hooks/useCorpus'
import { useAppStore } from '@/stores/appStore'
import { useWorkspaceStore } from '@/stores/workspaceStore'
import { cn, formatTime } from '@/lib/utils'
import { useTierCategoryMap } from '@/lib/tierColors'
import { TierBadge } from '@/components/TierBadge'
import { getVideoStreamUrl } from '@/api'
import type { GlossOccurrence } from '@/types'

interface GlossVideoPopupProps {
  open: boolean
  onOpenChange: (open: boolean) => void
  /** The gloss label to display */
  gloss: string
  /** Optional initial occurrence to show */
  initialOccurrence?: GlossOccurrence
}

/**
 * Resolve an ELAN file path/stem to the corresponding video path
 * using workspace match data. Returns undefined if no match found.
 */
function resolveVideoPath(
  occurrence: GlossOccurrence,
  matches: Array<{ video: { path: string; name: string }; elan?: { path: string; name: string } | null }>,
): string | undefined {
  // The corpus DB stores the ELAN file path in file_path.
  // Match by elan path first (most reliable)
  const byElan = matches.find((m) => m.elan?.path === occurrence.file_path)
  if (byElan) return byElan.video.path

  // Fallback: match by stem (file_stem from the occurrence matches video stem)
  if (occurrence.file_stem) {
    const byStem = matches.find((m) => {
      const videoStem = m.video.name.replace(/\.[^.]+$/, '')
      return videoStem === occurrence.file_stem
    })
    if (byStem) return byStem.video.path
  }

  return undefined
}

export function GlossVideoPopup({
  open,
  onOpenChange,
  gloss,
  initialOccurrence,
}: GlossVideoPopupProps) {
  const navigate = useNavigate()
  const { loadInViewer } = useAppStore()
  const { matches } = useWorkspaceStore()
  const tierCategoryMap = useTierCategoryMap()
  const { data: occurrences, isLoading } = useGlossOccurrences(gloss)

  const [selected, setSelected] = useState<GlossOccurrence | null>(
    initialOccurrence ?? null
  )

  // Use first occurrence if none selected and data loaded
  const current = selected ?? occurrences?.[0] ?? null

  const [currentTime, setCurrentTime] = useState(0)
  const [isPlaying, setIsPlaying] = useState(false)

  // Resolve the ELAN file_path to the actual video path
  const videoPath = useMemo(
    () => (current ? resolveVideoPath(current, matches) : undefined),
    [current, matches]
  )

  const videoSrc = videoPath
    ? getVideoStreamUrl(videoPath)
    : undefined

  const startSec = current ? current.start_ms / 1000 : 0
  const endSec = current ? current.end_ms / 1000 : 0

  const handleTimeUpdate = useCallback(
    (time: number) => {
      setCurrentTime(time)
      // Loop within segment bounds
      if (endSec > 0 && time >= endSec) {
        setCurrentTime(startSec)
      }
    },
    [startSec, endSec]
  )

  const handleOpenInViewer = useCallback(() => {
    if (videoPath) {
      // Pass both the video path and the ELAN path (for annotations)
      loadInViewer(videoPath, current?.file_path)
      navigate('/viewer')
      onOpenChange(false)
    }
  }, [videoPath, current, loadInViewer, navigate, onOpenChange])

  const handleSelectOccurrence = useCallback((occ: GlossOccurrence) => {
    setSelected(occ)
    setCurrentTime(occ.start_ms / 1000)
    setIsPlaying(true)
  }, [])

  return (
    <Dialog open={open} onOpenChange={onOpenChange}>
      <DialogContent className="max-w-3xl max-h-[85vh] overflow-hidden flex flex-col">
        <DialogHeader>
          <DialogTitle className="font-mono text-lg">{gloss.toUpperCase()}</DialogTitle>
          <DialogDescription>
            {isLoading
              ? 'Loading occurrences...'
              : `${occurrences?.length ?? 0} occurrence${occurrences?.length !== 1 ? 's' : ''} in corpus`}
          </DialogDescription>
        </DialogHeader>

        <div className="flex-1 overflow-hidden flex flex-col gap-4 min-h-0">
          {/* Video + info */}
          {current && (
            <div className="space-y-3">
              {videoSrc ? (
                <VideoPlayer
                  src={videoSrc}
                  currentTime={currentTime}
                  isPlaying={isPlaying}
                  onTimeUpdate={handleTimeUpdate}
                  onPlayPause={setIsPlaying}
                  className="aspect-video max-h-[300px]"
                />
              ) : (
                <div className="aspect-video max-h-[300px] bg-muted flex items-center justify-center">
                  <div className="text-center text-muted-foreground">
                    <Play className="w-8 h-8 mx-auto mb-2 opacity-50" />
                    <p className="text-sm">Video not found for this annotation</p>
                    <p className="text-xs font-mono mt-1">{current.file_name}</p>
                  </div>
                </div>
              )}

              {/* Segment info */}
              <div className="flex items-center gap-4 text-sm flex-wrap">
                <span className="flex items-center gap-1.5 text-muted-foreground">
                  <Clock className="w-3.5 h-3.5" />
                  {formatTime(startSec)} - {formatTime(endSec)}
                  <span className="font-mono text-xs">({current.duration_ms}ms)</span>
                </span>
                <span className="flex items-center gap-1.5">
                  <FileText className="w-3.5 h-3.5 text-muted-foreground" />
                  <TierBadge category={tierCategoryMap.get(current.tier)}>
                    {current.tier}
                  </TierBadge>
                </span>
                {current.participant && (
                  <span className="flex items-center gap-1.5 text-muted-foreground">
                    <User className="w-3.5 h-3.5" />
                    {current.participant}
                  </span>
                )}
                <span className="font-mono text-xs text-muted-foreground truncate max-w-[200px]">
                  {current.file_name}
                </span>

                <div className="ml-auto">
                  <Button
                    size="sm"
                    variant="outline"
                    onClick={handleOpenInViewer}
                    disabled={!videoPath}
                  >
                    <ExternalLink className="w-3.5 h-3.5 mr-1.5" />
                    Open in Viewer
                  </Button>
                </div>
              </div>
            </div>
          )}

          {/* Occurrences list */}
          <div className="flex-1 overflow-auto min-h-0 border rounded-sm">
            <div className="px-3 py-2 bg-muted/50 border-b sticky top-0 text-xs font-medium text-muted-foreground">
              All Occurrences
            </div>
            {isLoading ? (
              <div className="p-6 flex items-center justify-center">
                <Loader2 className="w-5 h-5 animate-spin text-muted-foreground" />
              </div>
            ) : occurrences && occurrences.length > 0 ? (
              <div className="divide-y">
                {occurrences.map((occ, i) => (
                  <button
                    key={`${occ.file_path}-${occ.start_ms}-${i}`}
                    onClick={() => handleSelectOccurrence(occ)}
                    className={cn(
                      'w-full text-left px-3 py-2 text-sm hover:bg-muted/50 transition-colors flex items-center gap-3',
                      current === occ && 'bg-primary/10'
                    )}
                  >
                    <Play className="w-3 h-3 flex-shrink-0 text-muted-foreground" />
                    <span className="font-mono text-xs text-muted-foreground w-24 flex-shrink-0">
                      {formatTime(occ.start_ms / 1000)} - {formatTime(occ.end_ms / 1000)}
                    </span>
                    <span className="font-mono text-xs w-16 flex-shrink-0">
                      {occ.duration_ms}ms
                    </span>
                    <TierBadge category={tierCategoryMap.get(occ.tier)} className="flex-shrink-0 text-[10px] py-0">
                      {occ.tier}
                    </TierBadge>
                    {occ.participant && (
                      <span className="text-xs text-muted-foreground flex-shrink-0">
                        {occ.participant}
                      </span>
                    )}
                    <span className="text-xs text-muted-foreground truncate ml-auto">
                      {occ.file_name}
                    </span>
                  </button>
                ))}
              </div>
            ) : (
              <div className="p-6 text-center text-muted-foreground text-sm">
                No occurrences found
              </div>
            )}
          </div>
        </div>
      </DialogContent>
    </Dialog>
  )
}

export default GlossVideoPopup
