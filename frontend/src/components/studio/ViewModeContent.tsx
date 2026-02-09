import { useCallback, useState } from 'react'
import { Video, Clock, Activity, Keyboard } from 'lucide-react'
import { Button } from '@/components/ui/Button'
import { Tooltip } from '@/components/ui/Tooltip'
import { formatTime } from '@/lib/utils'
import { useEventListener } from '@/hooks'
import { ModeTabBar } from './ModeTabBar'
import { VideoSelector, PathInputsRow } from './VideoSelector'
import { ViewModeToolbar } from './ViewModeToolbar'
import { VideoPanel } from './VideoPanel'
import { PoseViewerPanel } from './PoseViewerPanel'
import { PlaybackControlsBar } from './PlaybackControlsBar'
import { SegmentTimeline, EmptySegmentTimeline } from './SegmentTimeline'
import { AnnotationPanel, AnnotationLoadingState, AnnotationEmptyState } from './AnnotationPanel'
import { SegmentDetailsSidebar } from './SegmentDetailsSidebar'
import { ShortcutsModal } from './ShortcutsModal'
import { ResizableStudioLayout } from './ResizableStudioLayout'
import { LayoutToggle, useLayoutDirection } from './LayoutToggle'
import type { StudioMode } from '@/hooks/useStudioMode'
import { usePlaybackControls } from '@/hooks/usePlaybackControls'
import type { useViewerData } from '@/hooks/useViewerData'

interface ViewModeContentProps {
  mode: StudioMode
  onModeChange: (m: StudioMode) => void
  viewer: ReturnType<typeof useViewerData>
}

export function ViewModeContent({ mode, onModeChange, viewer }: ViewModeContentProps) {
  const [showPathInputs, setShowPathInputs] = useState(false)
  const [showShortcutsHelp, setShowShortcutsHelp] = useState(false)
  const { direction, toggle: toggleLayout } = useLayoutDirection()

  const {
    playbackSpeed, setPlaybackSpeed,
    showSpeedDropdown, setShowSpeedDropdown,
    skipFrames, skipSeconds, changePlaybackSpeed,
  } = usePlaybackControls(viewer.currentTime, viewer.duration, viewer.setCurrentTime, viewer.poseMetadata?.fps)

  const handleSeek = useCallback((time: number) => viewer.setCurrentTime(time), [viewer.setCurrentTime])

  const handleZoomIn = useCallback(() => viewer.setTimelineZoom(Math.min(4, viewer.timelineZoom * 1.5)), [viewer.timelineZoom, viewer.setTimelineZoom])
  const handleZoomOut = useCallback(() => viewer.setTimelineZoom(Math.max(0.5, viewer.timelineZoom / 1.5)), [viewer.timelineZoom, viewer.setTimelineZoom])
  const handleZoomReset = useCallback(() => viewer.setTimelineZoom(1), [viewer.setTimelineZoom])

  // Keyboard handler
  const handleViewKeyDown = useCallback((e: KeyboardEvent) => {
    if (e.target instanceof HTMLInputElement || e.target instanceof HTMLTextAreaElement) return
    switch (e.key) {
      case ' ': e.preventDefault(); viewer.setIsPlaying(!viewer.isPlaying); break
      case 'ArrowLeft': e.preventDefault(); skipSeconds(-5); break
      case 'ArrowRight': e.preventDefault(); skipSeconds(5); break
      case 'j': case 'J': e.preventDefault(); skipFrames(-1); break
      case 'k': case 'K': e.preventDefault(); skipFrames(1); break
      case 'Home': e.preventDefault(); viewer.setCurrentTime(0); break
      case 'End': e.preventDefault(); viewer.setCurrentTime(viewer.duration); break
      case '[': e.preventDefault(); changePlaybackSpeed(-1); break
      case ']': e.preventDefault(); changePlaybackSpeed(1); break
      case '?': e.preventDefault(); setShowShortcutsHelp((prev) => !prev); break
    }
  }, [viewer.isPlaying, viewer.setIsPlaying, skipSeconds, skipFrames, viewer.setCurrentTime, viewer.duration, changePlaybackSpeed])

  useEventListener('keydown', handleViewKeyDown)

  return (
    <div className="h-full flex flex-col bg-background">
      {/* Toolbar */}
      <div className="border-b bg-card/50">
        <div className="flex items-center gap-2 px-4 py-2">
          <Video className="w-4 h-4 text-primary" />
          <span className="text-sm font-medium">Studio</span>
          <div className="h-4 w-px bg-border mx-2" />
          <ModeTabBar mode={mode} onModeChange={onModeChange} />
          <div className="h-4 w-px bg-border mx-2" />

          <VideoSelector
            videos={viewer.videos}
            selectedVideo={viewer.selectedVideo}
            currentVideoPath={viewer.currentVideoPath ?? undefined}
            onVideoSelect={viewer.handleVideoSelect}
            showPathInputs={showPathInputs}
            onTogglePathInputs={() => setShowPathInputs(!showPathInputs)}
          />
          <div className="h-4 w-px bg-border mx-2" />

          <ViewModeToolbar
            hasPoseFeatures={viewer.hasPoseFeatures}
            hasSegmentFeatures={viewer.hasSegmentFeatures}
            hasAnnotations={viewer.hasAnnotations}
            has3DFeatures={viewer.has3DFeatures}
            showPoseOverlay={viewer.showPoseOverlay}
            showSegments={viewer.showSegments}
            showAnnotations={viewer.showAnnotations}
            onTogglePoseOverlay={() => viewer.setShowPoseOverlay(!viewer.showPoseOverlay)}
            onToggleSegments={() => viewer.setShowSegments(!viewer.showSegments)}
            onToggleAnnotations={() => viewer.setShowAnnotations(!viewer.showAnnotations)}
            poseViewMode={viewer.poseViewMode}
            onPoseViewModeChange={viewer.setPoseViewMode}
          />

          <div className="flex-1" />

          {/* Status */}
          <div className="flex items-center gap-2">
            <div className="flex items-center gap-2 bg-muted/30 rounded border border-border px-3 py-1">
              <Clock className="w-3.5 h-3.5 text-muted-foreground" />
              <span className="font-mono text-base font-medium">{formatTime(viewer.currentTime)}</span>
              <span className="text-muted-foreground text-xs">/ {formatTime(viewer.duration)}</span>
            </div>
            <div className="flex items-center gap-2 bg-muted/30 rounded border border-border px-3 py-1">
              <Activity className="w-3.5 h-3.5 text-muted-foreground" />
              <span className="font-mono text-base font-medium">F{viewer.currentFrame}</span>
              <span className="text-muted-foreground text-xs">/ {viewer.poseMetadata?.num_frames ?? '?'}</span>
            </div>
          </div>

          <LayoutToggle direction={direction} onToggle={toggleLayout} />

          <Tooltip content="Keyboard shortcuts (?)">
            <Button variant="ghost" size="icon" onClick={() => setShowShortcutsHelp(!showShortcutsHelp)}>
              <Keyboard className="w-4 h-4" />
            </Button>
          </Tooltip>
        </div>

        {showPathInputs && (
          <PathInputsRow
            currentPosePath={viewer.currentPosePath ?? undefined}
            setCurrentPosePath={viewer.setCurrentPosePath}
            currentSegmentsPath={viewer.currentSegmentsPath ?? undefined}
            setCurrentSegmentsPath={viewer.setCurrentSegmentsPath}
          />
        )}
      </div>

      {showShortcutsHelp && <ShortcutsModal onClose={() => setShowShortcutsHelp(false)} />}

      {/* Main content - resizable panels */}
      <div className="flex-1 flex overflow-hidden">
        <ResizableStudioLayout
          direction={direction}
          videoContent={
            <div className="h-full flex flex-col p-4 gap-3 overflow-auto">
              <div className="flex gap-3">
                <div className="flex-[3] min-w-0">
                  <VideoPanel
                    currentVideoPath={viewer.currentVideoPath ?? undefined}
                    currentTime={viewer.currentTime}
                    isPlaying={viewer.isPlaying}
                    onTimeUpdate={handleSeek}
                    onPlayPause={viewer.setIsPlaying}
                    onDurationChange={viewer.setDuration}
                    playbackSpeed={playbackSpeed}
                  />
                </div>
                <PoseViewerPanel
                  hasPoseFeatures={viewer.hasPoseFeatures}
                  poseViewMode={viewer.poseViewMode}
                  poseFrame={viewer.poseFrame}
                  poseMetadata={viewer.poseMetadata}
                />
              </div>

              <PlaybackControlsBar
                currentTime={viewer.currentTime}
                duration={viewer.duration}
                currentFrame={viewer.currentFrame}
                totalFrames={viewer.poseMetadata?.num_frames}
                isPlaying={viewer.isPlaying}
                playbackSpeed={playbackSpeed}
                showSpeedDropdown={showSpeedDropdown}
                onPlayPause={() => viewer.setIsPlaying(!viewer.isPlaying)}
                onSkipFrames={skipFrames}
                onSetPlaybackSpeed={(s) => { setPlaybackSpeed(s); setShowSpeedDropdown(false) }}
                onToggleSpeedDropdown={() => setShowSpeedDropdown(!showSpeedDropdown)}
                disabled={!viewer.currentVideoPath}
              />
            </div>
          }
          dataContent={
            <div className="h-full flex flex-col p-4 gap-3 overflow-auto">
              {/* Segment timeline */}
              {viewer.showSegments && viewer.hasSegmentFeatures && (
                <SegmentTimeline
                  duration={viewer.duration}
                  currentTime={viewer.currentTime}
                  segments={viewer.segmentsData?.segments || []}
                  selectedSegment={viewer.selectedSegment}
                  timelineZoom={viewer.timelineZoom}
                  onSeek={handleSeek}
                  onSegmentClick={viewer.handleSegmentClick}
                  onZoomIn={handleZoomIn}
                  onZoomOut={handleZoomOut}
                  onZoomReset={handleZoomReset}
                />
              )}
              {viewer.showSegments && !viewer.hasSegmentFeatures && <EmptySegmentTimeline />}

              {/* Annotations */}
              {viewer.showAnnotations && viewer.annotationData && (
                <AnnotationPanel
                  annotationData={viewer.annotationData}
                  visibleAnnotationTiers={viewer.visibleAnnotationTiers}
                  onVisibleTiersChange={viewer.setVisibleAnnotationTiers}
                  duration={viewer.duration}
                  currentTime={viewer.currentTime}
                  timelineZoom={viewer.timelineZoom}
                  onSeek={handleSeek}
                />
              )}
              {viewer.showAnnotations && viewer.isLoadingAnnotations && <AnnotationLoadingState />}
              {viewer.showAnnotations && !viewer.hasAnnotations && <AnnotationEmptyState />}

              {/* Segment details sidebar */}
              {viewer.selectedSegment && (
                <SegmentDetailsSidebar
                  segment={viewer.selectedSegment}
                  onClose={() => viewer.setSelectedSegment(undefined)}
                  onSeekToStart={() => viewer.setCurrentTime(viewer.selectedSegment!.start)}
                  onSeekToEnd={() => viewer.setCurrentTime(viewer.selectedSegment!.end)}
                />
              )}
            </div>
          }
        />
      </div>
    </div>
  )
}
