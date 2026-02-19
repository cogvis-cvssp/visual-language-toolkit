import { useState, useCallback, useMemo, useEffect } from 'react'
import { useSearchParams } from 'react-router-dom'
import {
  Play,
  Video,
  FileText,
  ChevronRight,
} from 'lucide-react'
import { VideoPlayer } from '@/components/VideoPlayer'
import { AnnotationTierDisplay } from '@/components/viewer/AnnotationTierDisplay'
import { GlossVideoPopup } from '@/components/explore/GlossVideoPopup'
import { useAppStore } from '@/stores/appStore'
import { useWorkspaceStore } from '@/stores/workspaceStore'
import { useAnnotations } from '@/hooks/useAnnotations'
import { cn } from '@/lib/utils'
import { getVideoStreamUrl } from '@/api'
import { SearchPanel } from '@/components/SearchPanel'

export function ViewerPage() {
  const [searchParams] = useSearchParams()
  const {
    currentVideoPath,
    setCurrentVideoPath,
    currentSegmentsPath,
    setCurrentSegmentsPath,
    currentTime,
    setCurrentTime,
    isPlaying,
    setIsPlaying,
  } = useAppStore()

  const { matches, unmatchedVideos } = useWorkspaceStore()

  // Video state
  const [duration, setDuration] = useState(0)
  const [visibleTiers, setVisibleTiers] = useState<string[]>([])

  // Popup state
  const [popupOpen, setPopupOpen] = useState(false)
  const [popupGloss, setPopupGloss] = useState('')

  // Load from URL params if present
  useEffect(() => {
    const videoParam = searchParams.get('video')
    if (videoParam && videoParam !== currentVideoPath) {
      setCurrentVideoPath(videoParam)
    }
    const segmentsParam = searchParams.get('segments')
    if (segmentsParam && segmentsParam !== currentSegmentsPath) {
      setCurrentSegmentsPath(segmentsParam)
    }
  }, [searchParams]) // eslint-disable-line react-hooks/exhaustive-deps

  // Load annotations from paired ELAN
  const elanPath = currentSegmentsPath ?? findElanForVideo(currentVideoPath, matches)
  const { data: annotationData } = useAnnotations(elanPath)
  const segments = annotationData?.segments ?? []
  const tiers = annotationData?.tiers ?? []

  // Initialize visible tiers when tiers change
  useEffect(() => {
    if (tiers.length > 0 && visibleTiers.length === 0) {
      setVisibleTiers(tiers)
    }
  }, [tiers]) // eslint-disable-line react-hooks/exhaustive-deps

  const videoSrc = currentVideoPath
    ? getVideoStreamUrl(currentVideoPath)
    : undefined

  // Build file list from workspace
  const fileList = useMemo(() => {
    const items: Array<{
      videoPath: string
      videoName: string
      elanPath?: string
      elanName?: string
    }> = []
    for (const m of matches) {
      items.push({
        videoPath: m.video.path,
        videoName: m.video.name,
        elanPath: m.elan?.path,
        elanName: m.elan?.name,
      })
    }
    for (const v of unmatchedVideos) {
      items.push({
        videoPath: v.path,
        videoName: v.name,
      })
    }
    return items
  }, [matches, unmatchedVideos])

  const handleFileSelect = useCallback(
    (videoPath: string, segPath?: string) => {
      setCurrentVideoPath(videoPath)
      setCurrentSegmentsPath(segPath)
      setCurrentTime(0)
      setIsPlaying(false)
      setVisibleTiers([])
    },
    [setCurrentVideoPath, setCurrentSegmentsPath, setCurrentTime, setIsPlaying]
  )

  // Click on a segment label -> open GlossVideoPopup
  const handleSegmentClick = useCallback(
    (time: number) => {
      // Find the segment at this time
      const seg = segments.find(
        (s) => Math.abs(s.start - time) < 0.05 && visibleTiers.includes(s.tier)
      )
      if (seg?.label) {
        setPopupGloss(seg.label)
        setPopupOpen(true)
      } else {
        setCurrentTime(time)
      }
    },
    [segments, visibleTiers, setCurrentTime]
  )

  const hasWorkspace =
    useWorkspaceStore.getState().sourceType !== 'none' &&
    useWorkspaceStore.getState().sourcePath

  if (!hasWorkspace && !currentVideoPath) {
    return (
      <div className="h-full flex items-center justify-center p-6">
        <div className="text-center">
          <Play className="w-12 h-12 mx-auto mb-4 text-muted-foreground" />
          <h1 className="text-2xl font-bold mb-2">Viewer</h1>
          <p className="text-muted-foreground">
            Open a workspace first, then select a video to view.
          </p>
        </div>
      </div>
    )
  }

  return (
    <div className="h-full flex overflow-hidden">
      {/* Main content */}
      <div className="flex-1 flex flex-col min-w-0 overflow-hidden">
        {/* Video */}
        <div className="flex-1 min-h-0">
          <VideoPlayer
            src={videoSrc}
            currentTime={currentTime}
            isPlaying={isPlaying}
            onTimeUpdate={setCurrentTime}
            onPlayPause={setIsPlaying}
            onDurationChange={setDuration}
            className="w-full h-full"
          />
        </div>

        {/* Annotation timeline */}
        {tiers.length > 0 && duration > 0 && (
          <div className="border-t p-2 bg-card">
            <AnnotationTierDisplay
              segments={segments}
              tiers={tiers}
              visibleTiers={visibleTiers}
              onVisibleTiersChange={setVisibleTiers}
              duration={duration}
              currentTime={currentTime}
              onSeek={handleSegmentClick}
            />
          </div>
        )}
      </div>

      {/* Right sidebar - file list */}
      <div className="w-64 border-l bg-card flex flex-col overflow-hidden">
        <div className="px-3 py-2 border-b bg-muted/30 space-y-2">
          <span className="text-xs font-medium text-muted-foreground uppercase tracking-wider">
            Files
          </span>
          <SearchPanel compact />
        </div>
        <div className="flex-1 overflow-auto">
          {fileList.length > 0 ? (
            <div className="divide-y">
              {fileList.map((item) => {
                const isActive = item.videoPath === currentVideoPath
                return (
                  <button
                    key={item.videoPath}
                    onClick={() =>
                      handleFileSelect(item.videoPath, item.elanPath)
                    }
                    className={cn(
                      'w-full text-left px-3 py-2.5 transition-colors',
                      isActive
                        ? 'bg-primary/10 border-l-2 border-primary'
                        : 'hover:bg-muted border-l-2 border-transparent'
                    )}
                  >
                    <div className="flex items-center gap-2">
                      <Video className="w-3.5 h-3.5 text-muted-foreground flex-shrink-0" />
                      <span className="text-sm font-mono truncate">
                        {item.videoName}
                      </span>
                      {isActive && (
                        <ChevronRight className="w-3 h-3 text-primary ml-auto flex-shrink-0" />
                      )}
                    </div>
                    {item.elanName && (
                      <div className="flex items-center gap-1.5 mt-1 ml-5">
                        <FileText className="w-3 h-3 text-green-500" />
                        <span className="text-[11px] text-green-600 dark:text-green-400 font-mono truncate">
                          {item.elanName}
                        </span>
                      </div>
                    )}
                  </button>
                )
              })}
            </div>
          ) : (
            <div className="p-4 text-center text-xs text-muted-foreground">
              No files in workspace
            </div>
          )}
        </div>
      </div>

      {/* Gloss popup */}
      <GlossVideoPopup
        open={popupOpen}
        onOpenChange={setPopupOpen}
        gloss={popupGloss}
      />
    </div>
  )
}

/** Find the ELAN path paired with a video from workspace matches. */
function findElanForVideo(
  videoPath: string | undefined,
  matches: Array<{ video: { path: string }; elan?: { path: string } | null }>
): string | undefined {
  if (!videoPath) return undefined
  const match = matches.find((m) => m.video.path === videoPath)
  return match?.elan?.path ?? undefined
}

export default ViewerPage
