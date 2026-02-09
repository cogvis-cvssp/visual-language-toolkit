import { useEffect, useCallback } from 'react'
import { Video, ChevronDown } from 'lucide-react'
import { VideoPlayer } from '@/components/VideoPlayer'
import { DualTimeline, ExportDialog } from '@/components/segmenter'
import { useKeyboardShortcuts } from '@/components/segmenter/hooks'
import { cn } from '@/lib/utils'
import { ModeTabBar } from './ModeTabBar'
import { SegmentModeToolbar } from './SegmentModeToolbar'
import { SegmenterVideoPopover } from './SegmenterVideoPopover'
import { FeatureBadgeInline } from './FeatureBadgeInline'
import { SegmentModeSidebar } from './SegmentModeSidebar'
import { ResizableStudioLayout } from './ResizableStudioLayout'
import { LayoutToggle, useLayoutDirection } from './LayoutToggle'
import type { StudioMode } from '@/hooks/useStudioMode'
import type { useSegmenterData } from '@/hooks/useSegmenterData'

interface SegmentModeContentProps {
  mode: StudioMode
  onModeChange: (m: StudioMode) => void
  seg: ReturnType<typeof useSegmenterData>
  showShortcutsHelp: boolean
  onToggleShortcuts: () => void
}

export function SegmentModeContent({
  mode, onModeChange, seg,
  showShortcutsHelp, onToggleShortcuts,
}: SegmentModeContentProps) {
  const { direction, toggle: toggleLayout } = useLayoutDirection()

  // Sync segment mode duration to store
  useEffect(() => {
    if (seg.segDuration > 0) seg.setStoreDuration(seg.segDuration)
  }, [seg.segDuration, seg.setStoreDuration])

  useEffect(() => {
    seg.setPlayheadTime(seg.segCurrentTime)
  }, [seg.segCurrentTime, seg.setPlayheadTime])

  // Segment mode keyboard shortcuts
  // Segment mode keyboard shortcuts — setters from useState are stable, so [] is safe for those.
  // Callbacks that close over seg.segDuration need it in deps.
  const onPlayPause = useCallback(() => seg.setSegIsPlaying(prev => !prev), [seg.setSegIsPlaying])
  const onSeekBackward = useCallback(() => seg.setSegCurrentTime(prev => Math.max(0, prev - 0.1)), [seg.setSegCurrentTime])
  const onSeekForward = useCallback(() => seg.setSegCurrentTime(prev => Math.min(seg.segDuration, prev + 0.1)), [seg.setSegCurrentTime, seg.segDuration])
  const onSeekBackwardLarge = useCallback(() => seg.setSegCurrentTime(prev => Math.max(0, prev - 5)), [seg.setSegCurrentTime])
  const onSeekForwardLarge = useCallback(() => seg.setSegCurrentTime(prev => Math.min(seg.segDuration, prev + 5)), [seg.setSegCurrentTime, seg.segDuration])
  const onGoToStart = useCallback(() => { seg.setSegCurrentTime(0); seg.timelineRef.current?.scrollToTime(0) }, [seg.setSegCurrentTime, seg.timelineRef])
  const onGoToEnd = useCallback(() => { seg.setSegCurrentTime(seg.segDuration); seg.timelineRef.current?.scrollToTime(seg.segDuration) }, [seg.setSegCurrentTime, seg.segDuration, seg.timelineRef])
  const onDeselect = useCallback(() => seg.setSegSelectedSegment(null), [seg.setSegSelectedSegment])
  const onPrevSegment = useCallback(() => {
    if (seg.allSegmenterSegments.length === 0) return
    const prev = [...seg.allSegmenterSegments].reverse().find(s => s.end < seg.segCurrentTime)
    if (prev) {
      seg.setSegCurrentTime(prev.start)
      seg.setSegSelectedSegment({ ...prev, source: seg.filteredGTSegments.includes(prev) ? 'ground_truth' : 'prediction' })
    }
  }, [seg.allSegmenterSegments, seg.segCurrentTime, seg.filteredGTSegments, seg.setSegCurrentTime, seg.setSegSelectedSegment])
  const onNextSegment = useCallback(() => {
    if (seg.allSegmenterSegments.length === 0) return
    const next = seg.allSegmenterSegments.find(s => s.start > seg.segCurrentTime)
    if (next) {
      seg.setSegCurrentTime(next.start)
      seg.setSegSelectedSegment({ ...next, source: seg.filteredGTSegments.includes(next) ? 'ground_truth' : 'prediction' })
    }
  }, [seg.allSegmenterSegments, seg.segCurrentTime, seg.filteredGTSegments, seg.setSegCurrentTime, seg.setSegSelectedSegment])

  useKeyboardShortcuts({
    enabled: true,
    actions: {
      onPlayPause, onSeekBackward, onSeekForward, onSeekBackwardLarge, onSeekForwardLarge,
      onGoToStart, onGoToEnd, onDeselect, onPrevSegment, onNextSegment,
    },
  })

  return (
    <div className="flex flex-col h-full">
      {/* Header */}
      <div className="flex items-center justify-between px-6 py-4 border-b">
        <div className="flex items-center gap-3">
          <Video className="w-4 h-4 text-primary" />
          <span className="text-base font-semibold">Studio</span>
          <div className="h-4 w-px bg-border mx-1" />
          <ModeTabBar mode={mode} onModeChange={onModeChange} />
          <div className="h-4 w-px bg-border mx-1" />
          <LayoutToggle direction={direction} onToggle={toggleLayout} />
          <div className="h-4 w-px bg-border mx-1" />
          <p className="text-sm text-muted-foreground">Compare ground truth vs AI predictions</p>
        </div>

        <SegmentModeToolbar
          showShortcutsHelp={showShortcutsHelp}
          onToggleShortcuts={onToggleShortcuts}
          segElanPath={seg.segElanPath}
          isLoadingGroundTruth={seg.isLoadingGroundTruth}
          onLoadGroundTruth={seg.handleLoadGroundTruth}
          availableTiers={seg.availableTiers}
          selectedGTTiers={seg.selectedGTTiers}
          onSelectedTiersChange={seg.setSelectedGTTiers}
          isPredicting={seg.isPredicting}
          segAnglesPath={seg.segAnglesPath}
          segHamerPath={seg.segHamerPath}
          onRunPrediction={seg.handleRunPrediction}
          isEvaluating={seg.isEvaluating}
          groundTruthCount={seg.filteredGTSegments.length}
          predictionCount={seg.predictedSegments.length}
          onEvaluate={seg.handleEvaluate}
          needsFeatures={seg.needsFeatures}
          isStartingExtraction={seg.isStartingExtraction}
          isExtracting={seg.isExtracting}
          extractionProgress={seg.extractionProgress}
          onExtract={seg.handleSegExtract}
          onExport={() => seg.setShowExportDialog(true)}
        />
      </div>

      {/* Content - resizable panels */}
      <div className="flex-1 flex overflow-hidden">
        <ResizableStudioLayout
          direction={direction}
          videoContent={
            <div className="h-full flex flex-col min-w-0">
              {/* Compact video bar */}
              <div className="relative flex-shrink-0">
                <button
                  onMouseDown={(e) => { e.stopPropagation(); seg.setShowVideoSelector(prev => !prev) }}
                  className={cn('w-full flex items-center gap-3 px-4 h-10 border-b bg-card/50 hover:bg-muted/30 transition-colors text-left', seg.showVideoSelector && 'bg-muted/50')}
                  aria-expanded={seg.showVideoSelector}
                >
                  <Video className="w-4 h-4 text-muted-foreground flex-shrink-0" />
                  {seg.segVideoPath ? (
                    <span className="font-mono text-sm truncate min-w-0 flex-1">{seg.segVideoPath.split('/').pop()}</span>
                  ) : (
                    <span className="text-sm text-muted-foreground italic flex-1">No video selected</span>
                  )}
                  {seg.segVideoPath && (
                    <div className="flex items-center gap-1 flex-shrink-0">
                      <FeatureBadgeInline type="elan" available={!!seg.segElanPath} />
                      <FeatureBadgeInline type="angles" available={!!seg.segAnglesPath} />
                      <FeatureBadgeInline type="hamer" available={!!seg.segHamerPath} />
                    </div>
                  )}
                  <ChevronDown className={cn('w-4 h-4 text-muted-foreground flex-shrink-0 transition-transform duration-200', seg.showVideoSelector && 'rotate-180')} />
                </button>

                {seg.showVideoSelector && (
                  <SegmenterVideoPopover
                    inputMode={seg.segInputMode}
                    setInputMode={seg.setSegInputMode}
                    videoPath={seg.segVideoPath}
                    elanPath={seg.segElanPath}
                    anglesPath={seg.segAnglesPath}
                    hamerPath={seg.segHamerPath}
                    setVideoPath={seg.setSegVideoPath}
                    setElanPath={seg.setSegElanPath}
                    setAnglesPath={seg.setSegAnglesPath}
                    setHamerPath={seg.setSegHamerPath}
                    outputPath={seg.outputPath}
                    onClose={() => seg.setShowVideoSelector(false)}
                  />
                )}
              </div>

              {/* Video Player */}
              <div className="flex-1 min-h-[240px] p-6 bg-gradient-to-b from-background to-muted/10">
                <VideoPlayer
                  src={seg.segVideoPath ? `/api/video/stream?path=${encodeURIComponent(seg.segVideoPath)}` : undefined}
                  currentTime={seg.segCurrentTime}
                  isPlaying={seg.segIsPlaying}
                  onTimeUpdate={seg.setSegCurrentTime}
                  onPlayPause={seg.setSegIsPlaying}
                  onDurationChange={seg.setSegDuration}
                  className="h-full"
                />
              </div>
            </div>
          }
          dataContent={
            <div className="h-full flex flex-col overflow-hidden">
              {/* Dual Timeline */}
              <div className="flex-1 min-h-[180px] p-6 overflow-auto bg-gradient-to-t from-muted/20 to-background">
                <DualTimeline
                  ref={seg.timelineRef}
                  duration={seg.segDuration || 60}
                  currentTime={seg.segCurrentTime}
                  groundTruthSegments={seg.filteredGTSegments}
                  predictionSegments={seg.predSegments}
                  onSeek={seg.handleSegSeek}
                  onSegmentClick={seg.handleSegSegmentClick}
                  selectedSegment={seg.segSelectedSegment}
                  showLabels={seg.viewState.showLabels}
                  showConfidence={seg.viewState.showConfidence}
                  minConfidence={seg.viewState.minConfidenceThreshold}
                  showRuler
                  showMinimap
                />
              </div>

              <SegmentModeSidebar
                evaluationMetrics={seg.evaluationMetrics}
                isEvaluating={seg.isEvaluating}
                groundTruthCount={seg.filteredGTSegments.length}
                predictionCount={seg.predictedSegments.length}
                selectedSegment={seg.segSelectedSegment}
                onSeekToSegment={seg.handleSegSeekToSegment}
                showShortcutsHelp={showShortcutsHelp}
                timelineRef={seg.timelineRef}
              />
            </div>
          }
        />
      </div>

      {/* Export Dialog */}
      <ExportDialog
        open={seg.showExportDialog}
        onOpenChange={seg.setShowExportDialog}
        segments={seg.predSegments}
        sourceElanPath={seg.segElanPath || undefined}
        videoPath={seg.segVideoPath || undefined}
        onExportSuccess={() => seg.setShowExportDialog(false)}
      />
    </div>
  )
}
