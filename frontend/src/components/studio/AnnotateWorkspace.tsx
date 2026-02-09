/**
 * AnnotateWorkspace - Unified annotation workspace layout
 *
 * Composes: VideoPlayer + TransportBar + AnnotationTimeline + TierManager + AnnotationPanel
 * Uses react-resizable-panels v4 for the left/right split.
 *
 * NOTE: String size values for percentages (v4 requirement).
 */

import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { Group, Panel, Separator, useDefaultLayout } from 'react-resizable-panels'
import {
  Save, FileDown, Undo2, Redo2,
  MousePointer, Pencil, Scissors,
  ChevronDown, ChevronRight, GitCompareArrows, AudioLines,
  FilePlus, Wand2, Search,
} from 'lucide-react'
import { cn } from '@/lib/utils'
import { Button } from '@/components/ui/Button'
import { VideoPlayer } from '@/components/VideoPlayer'
import { TransportBar } from '@/components/studio/TransportBar'
import { AnnotationTimeline } from '@/components/timeline'
import { AnnotationPanel } from '@/components/annotation/AnnotationPanel'
import { TierManager } from '@/components/annotation/TierManager'
import { CompareToolbar, computeCompareMetrics } from '@/components/annotation/CompareToolbar'
import { DualTimeline } from '@/components/segmenter'
import { MetricsPanel } from '@/components/segmenter/MetricsPanel'
import { useAnnotationStore, type AnnotationEditMode } from '@/stores/useAnnotationStore'
import { useAnnotationSessionManager } from '@/hooks/useAnnotationSession'
import { useAnnotationKeyboard } from '@/hooks/useAnnotationKeyboard'
import { useWaveform } from '@/hooks/useWaveform'
import { useABLoop } from '@/hooks/useABLoop'
import { ShortcutsDialog } from '@/components/annotation/ShortcutsDialog'
import { AutoSegmentDialog } from '@/components/annotation/AutoSegmentDialog'
import { ConflictDialog } from '@/components/annotation/ConflictDialog'
import { SaveDialog } from '@/components/annotation/SaveDialog'
import { FileList } from '@/components/annotation/FileList'
import { AnnotationSearchBar } from '@/components/annotation/AnnotationSearchBar'
import { SegmentContextMenu, type SegmentContextMenuState } from '@/components/annotation/SegmentContextMenu'
import { useAutoSegment } from '@/hooks/useAutoSegment'
import { useAnnounce } from '@/hooks/useAnnounce'
import * as api from '@/api'

// ============================================================================
// Types
// ============================================================================

export interface AnnotateWorkspaceProps {
  videoPath?: string
  elanPath?: string
  className?: string
}

// ============================================================================
// Constants
// ============================================================================

const LEFT_PANEL_ID = 'annotate-left'
const RIGHT_PANEL_ID = 'annotate-right'

const EDIT_MODES: { mode: AnnotationEditMode; label: string; icon: typeof MousePointer }[] = [
  { mode: 'select', label: 'Select', icon: MousePointer },
  { mode: 'draw', label: 'Draw', icon: Pencil },
  { mode: 'split', label: 'Split', icon: Scissors },
]

// ============================================================================
// Component
// ============================================================================

export function AnnotateWorkspace({ videoPath, elanPath, className }: AnnotateWorkspaceProps) {
  // Store state
  const editMode = useAnnotationStore(s => s.editMode)
  const isDirty = useAnnotationStore(s => s.isDirty)
  const undoStack = useAnnotationStore(s => s.undoStack)
  const redoStack = useAnnotationStore(s => s.redoStack)
  const undo = useAnnotationStore(s => s.undo)
  const redo = useAnnotationStore(s => s.redo)

  // Screen reader announcements
  const announce = useAnnounce()

  // Session manager
  const session = useAnnotationSessionManager()

  // Playback state
  const [currentTime, setCurrentTime] = useState(0)
  const [isPlaying, setIsPlaying] = useState(false)
  const [duration, setDuration] = useState(0)
  const [playbackRate, setPlaybackRate] = useState(1)
  const videoRef = useRef<HTMLVideoElement | null>(null)

  // Waveform
  const { peaks: waveformPeaks } = useWaveform(videoPath)
  const [showWaveform, setShowWaveform] = useState(true)

  // Compare mode
  const [compareMode, setCompareMode] = useState(false)
  const segments = useAnnotationStore(s => s.segments)

  const hasAiSegments = useMemo(
    () => segments.some(s => s.source === 'ai'),
    [segments],
  )

  const { humanSegments, aiSegments, compareMetrics } = useMemo(() => {
    if (!compareMode) return { humanSegments: [], aiSegments: [], compareMetrics: null }
    const human = segments.filter(s => s.source !== 'ai')
    const ai = segments.filter(s => s.source === 'ai')
    return {
      humanSegments: human,
      aiSegments: ai,
      compareMetrics: computeCompareMetrics(human, ai),
    }
  }, [compareMode, segments])

  // Auto-segment
  const [autoSegDialogOpen, setAutoSegDialogOpen] = useState(false)
  const autoSeg = useAutoSegment({
    videoPath: videoPath || '',
    onComplete: () => {
      // Results loaded via annotation store after pipeline completes
    },
  })

  // New annotation
  const [isCreatingAnnotation, setIsCreatingAnnotation] = useState(false)

  const handleNewAnnotation = useCallback(async () => {
    if (!videoPath) return
    setIsCreatingAnnotation(true)
    try {
      const result = await api.createNewAnnotation(videoPath)
      if (result.source_path) {
        session.createSession(result.source_path, videoPath)
      }
    } catch {
      // Error handled by API layer
    } finally {
      setIsCreatingAnnotation(false)
    }
  }, [videoPath, session])

  const handleAutoSegment = useCallback(() => {
    setAutoSegDialogOpen(true)
    autoSeg.autoSegment()
  }, [autoSeg])

  // Context menu state
  const [contextMenu, setContextMenu] = useState<SegmentContextMenuState | null>(null)
  const searchBarRef = useRef<{ setQuery: (q: string) => void } | null>(null)

  const handleFindAllOccurrences = useCallback((label: string) => {
    searchBarRef.current?.setQuery(label)
  }, [])

  // Save dialog
  const [saveDialogOpen, setSaveDialogOpen] = useState(false)

  const sourcePath = useAnnotationStore(s => s.sourcePath)

  // Right panel collapsible sections
  const [searchOpen, setSearchOpen] = useState(true)
  const [filesOpen, setFilesOpen] = useState(true)
  const [tierManagerOpen, setTierManagerOpen] = useState(true)
  const [propertiesOpen, setPropertiesOpen] = useState(true)
  const [metricsOpen, setMetricsOpen] = useState(true)

  // Resizable layout persistence
  const { defaultLayout, onLayoutChanged } = useDefaultLayout({
    id: 'annotate-workspace',
    storage: localStorage,
    panelIds: [LEFT_PANEL_ID, RIGHT_PANEL_ID],
  })

  // Build video URL
  const videoSrc = videoPath ? `/api/video/stream?path=${encodeURIComponent(videoPath)}` : undefined

  // Load session on mount when elanPath provided
  useEffect(() => {
    if (elanPath && !session.sessionId) {
      session.createSession(elanPath, videoPath)
    }
  }, [elanPath]) // eslint-disable-line react-hooks/exhaustive-deps

  // Sync playhead to annotation store
  const handleTimeUpdate = useCallback((time: number) => {
    setCurrentTime(time)
    useAnnotationStore.getState().setPlayheadTime(time)
  }, [])

  const handleDurationChange = useCallback((dur: number) => {
    setDuration(dur)
    useAnnotationStore.getState().setDuration(dur)
  }, [])

  const handlePlayPause = useCallback(() => {
    if (videoRef.current) {
      if (isPlaying) {
        videoRef.current.pause()
      } else {
        videoRef.current.play()
      }
    }
    setIsPlaying(prev => !prev)
  }, [isPlaying])

  const handleSeek = useCallback((time: number) => {
    setCurrentTime(time)
    if (videoRef.current) {
      videoRef.current.currentTime = time
    }
    useAnnotationStore.getState().setPlayheadTime(time)
  }, [])

  // A-B loop
  const abLoop = useABLoop(currentTime, handleSeek)

  const handleVideoRef = useCallback((el: HTMLVideoElement | null) => {
    videoRef.current = el
  }, [])

  const handlePlaybackRateChange = useCallback((rate: number) => {
    setPlaybackRate(rate)
    if (videoRef.current) {
      videoRef.current.playbackRate = rate
    }
  }, [])

  const handleSetEditMode = useCallback((mode: AnnotationEditMode) => {
    useAnnotationStore.setState({ editMode: mode })
  }, [])

  const handleSave = useCallback(() => {
    session.saveToFile()
    announce('Annotations saved')
  }, [session, announce])

  const handleExport = useCallback(() => {
    session.saveAsNewFile(elanPath || 'annotations.eaf')
    announce('Annotations exported')
  }, [session, elanPath, announce])

  // W key to toggle waveform, Ctrl+Shift+S for Save-As dialog
  useEffect(() => {
    const handler = (e: KeyboardEvent) => {
      const tag = (e.target as HTMLElement).tagName
      if (tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT') return

      // Ctrl+Shift+S → open Save dialog
      if ((e.ctrlKey || e.metaKey) && e.shiftKey && e.key === 'S') {
        e.preventDefault()
        setSaveDialogOpen(true)
        return
      }

      if (e.ctrlKey || e.metaKey || e.altKey) return
      if (e.key === 'w' || e.key === 'W') {
        setShowWaveform(prev => !prev)
      }
    }
    window.addEventListener('keydown', handler)
    return () => window.removeEventListener('keydown', handler)
  }, [])

  // Keyboard shortcuts
  useAnnotationKeyboard({
    onPlayPause: handlePlayPause,
    onSeek: handleSeek,
    onSave: handleSave,
    currentTime,
    duration,
    fps: 30,
  })

  return (
    <div className={cn('flex flex-col h-full', className)}>
      {/* Toolbar */}
      <div className="flex items-center justify-between h-10 px-3 bg-zinc-900 border-b border-zinc-800 flex-shrink-0">
        {/* Left: Save + Export */}
        <div className="flex items-center gap-1.5">
          <Button
            variant="ghost"
            size="sm"
            className="h-7 gap-1.5 text-xs"
            onClick={handleSave}
            disabled={!isDirty || session.isSaving}
          >
            <Save className="w-3.5 h-3.5" />
            Save
          </Button>
          <Button
            variant="ghost"
            size="sm"
            className="h-7 gap-1.5 text-xs"
            onClick={handleExport}
          >
            <FileDown className="w-3.5 h-3.5" />
            Export
          </Button>
          <div className="w-px h-4 bg-zinc-700" />
          <Button
            variant="ghost"
            size="sm"
            className="h-7 gap-1.5 text-xs"
            onClick={handleNewAnnotation}
            disabled={!videoPath || isCreatingAnnotation || !!session.sessionId}
            title="Create new blank annotation file"
          >
            <FilePlus className="w-3.5 h-3.5" />
            New
          </Button>
          <Button
            variant="ghost"
            size="sm"
            className="h-7 gap-1.5 text-xs text-amber-400 hover:text-amber-300"
            onClick={handleAutoSegment}
            disabled={!videoPath || autoSeg.status !== 'idle'}
            title="Auto-segment using AI"
          >
            <Wand2 className="w-3.5 h-3.5" />
            Auto-Segment
          </Button>
        </div>

        {/* Center: Undo / Redo */}
        <div className="flex items-center gap-1">
          <Button
            variant="ghost"
            size="icon"
            className="h-7 w-7"
            onClick={undo}
            disabled={undoStack.length === 0}
            title="Undo (Ctrl+Z)"
          >
            <Undo2 className="w-3.5 h-3.5" />
          </Button>
          {undoStack.length > 0 && (
            <span className="text-[10px] text-muted-foreground font-mono">{undoStack.length}</span>
          )}
          <Button
            variant="ghost"
            size="icon"
            className="h-7 w-7"
            onClick={redo}
            disabled={redoStack.length === 0}
            title="Redo (Ctrl+Shift+Z)"
          >
            <Redo2 className="w-3.5 h-3.5" />
          </Button>
        </div>

        {/* Right: Waveform + Compare toggle + Edit mode + dirty indicator */}
        <div className="flex items-center gap-2">
          <Button
            variant="ghost"
            size="sm"
            className={cn(
              'h-7 gap-1.5 text-xs',
              showWaveform
                ? 'bg-indigo-500/20 text-indigo-400 hover:bg-indigo-500/30'
                : 'text-zinc-400 hover:text-zinc-200'
            )}
            onClick={() => setShowWaveform(prev => !prev)}
            title="Toggle waveform (W)"
          >
            <AudioLines className="w-3.5 h-3.5" />
          </Button>
          {hasAiSegments && (
            <Button
              variant="ghost"
              size="sm"
              className={cn(
                'h-7 gap-1.5 text-xs',
                compareMode
                  ? 'bg-amber-500/20 text-amber-400 hover:bg-amber-500/30'
                  : 'text-zinc-400 hover:text-zinc-200'
              )}
              onClick={() => setCompareMode(prev => !prev)}
              title="Compare human vs AI annotations"
            >
              <GitCompareArrows className="w-3.5 h-3.5" />
              Compare
            </Button>
          )}
          <div className="flex items-center gap-0.5 bg-zinc-800 rounded px-0.5 py-0.5">
            {EDIT_MODES.map(({ mode, label, icon: Icon }) => (
              <button
                key={mode}
                type="button"
                onClick={() => handleSetEditMode(mode)}
                title={label}
                className={cn(
                  'flex items-center gap-1 px-2 py-1 rounded text-xs transition-colors',
                  editMode === mode
                    ? 'bg-zinc-700 text-zinc-100'
                    : 'text-zinc-400 hover:text-zinc-200'
                )}
              >
                <Icon className="w-3.5 h-3.5" />
                {label}
              </button>
            ))}
          </div>
          {isDirty && (
            <div className="w-2 h-2 rounded-full bg-yellow-400" title="Unsaved changes" />
          )}
        </div>
      </div>

      {/* Sync error banner */}
      {session.syncError && (
        <div className="flex items-center justify-between px-3 py-1.5 bg-red-900/40 border-b border-red-800 text-xs text-red-200 flex-shrink-0">
          <span>Sync failed: {session.syncError}. Your changes are saved locally.</span>
          <button
            type="button"
            onClick={session.retrySyncNow}
            className="text-red-100 hover:text-white underline ml-3"
          >
            Retry
          </button>
        </div>
      )}

      {/* Session error banner */}
      {session.error && !session.syncError && (
        <div className="flex items-center px-3 py-1.5 bg-red-900/40 border-b border-red-800 text-xs text-red-200 flex-shrink-0">
          <span>{session.error}</span>
        </div>
      )}

      {/* Main content */}
      <Group
        orientation="horizontal"
        defaultLayout={defaultLayout}
        onLayoutChanged={onLayoutChanged}
        className="flex-1 min-h-0"
      >
        {/* Left panel: Video + Transport + Timeline */}
        <Panel
          id={LEFT_PANEL_ID}
          defaultSize="60"
          minSize="35"
          maxSize="80"
          className="flex flex-col overflow-hidden"
        >
          {/* Video player */}
          <div className="relative bg-black flex-shrink-0">
            <div className="aspect-video">
              <VideoPlayer
                src={videoSrc}
                currentTime={currentTime}
                isPlaying={isPlaying}
                onTimeUpdate={handleTimeUpdate}
                onPlayPause={setIsPlaying}
                onDurationChange={handleDurationChange}
                playbackRate={playbackRate}
                onVideoRef={handleVideoRef}
                className="w-full h-full"
              />
            </div>
          </div>

          {/* Transport bar */}
          <TransportBar
            currentTime={currentTime}
            duration={duration}
            isPlaying={isPlaying}
            playbackRate={playbackRate}
            onSeek={handleSeek}
            onPlayPause={handlePlayPause}
            onPlaybackRateChange={handlePlaybackRateChange}
            loopInPoint={abLoop.inPoint}
            loopOutPoint={abLoop.outPoint}
            loopActive={abLoop.isLooping}
            onSetInPoint={abLoop.setInPoint}
            onSetOutPoint={abLoop.setOutPoint}
            onToggleLoop={abLoop.toggleLoop}
          />

          {/* Compare toolbar (shown in compare mode) */}
          {compareMode && (
            <CompareToolbar metrics={compareMetrics} />
          )}

          {/* Timeline: DualTimeline in compare mode, AnnotationTimeline otherwise */}
          <div className="flex-1 min-h-[120px] overflow-hidden border-t border-zinc-800">
            {compareMode ? (
              <DualTimeline
                duration={duration}
                currentTime={currentTime}
                groundTruthSegments={humanSegments}
                predictionSegments={aiSegments}
                onSeek={handleSeek}
                showLabels
              />
            ) : (
              <AnnotationTimeline
                duration={duration}
                currentTime={currentTime}
                onSeek={handleSeek}
                waveformPeaks={waveformPeaks}
                showWaveform={showWaveform}
                loopInPoint={abLoop.inPoint}
                loopOutPoint={abLoop.outPoint}
                className="h-full"
              />
            )}
          </div>
        </Panel>

        {/* Separator */}
        <Separator
          className="w-1.5 hover:w-2 bg-border/60 hover:bg-primary/30 transition-colors duration-100"
        />

        {/* Right panel: Tier Manager + Properties */}
        <Panel
          id={RIGHT_PANEL_ID}
          defaultSize="40"
          minSize="20"
          collapsible
          collapsedSize="0"
          className="flex flex-col overflow-hidden bg-zinc-900/50"
        >
          <div className="flex-1 overflow-y-auto">
            {/* Search section */}
            <div className="border-b border-zinc-800">
              <button
                type="button"
                onClick={() => setSearchOpen(prev => !prev)}
                className="flex items-center gap-2 w-full px-3 py-2 text-xs font-medium text-zinc-300 hover:text-zinc-100 hover:bg-zinc-800/50 transition-colors"
              >
                {searchOpen ? <ChevronDown className="w-3.5 h-3.5" /> : <ChevronRight className="w-3.5 h-3.5" />}
                <Search className="w-3.5 h-3.5" />
                Search
              </button>
              {searchOpen && (
                <div className="px-2 pb-2">
                  <AnnotationSearchBar
                    ref={searchBarRef}
                    onSeek={handleSeek}
                  />
                </div>
              )}
            </div>

            {/* Files section */}
            <div className="border-b border-zinc-800">
              <button
                type="button"
                onClick={() => setFilesOpen(prev => !prev)}
                className="flex items-center gap-2 w-full px-3 py-2 text-xs font-medium text-zinc-300 hover:text-zinc-100 hover:bg-zinc-800/50 transition-colors"
              >
                {filesOpen ? <ChevronDown className="w-3.5 h-3.5" /> : <ChevronRight className="w-3.5 h-3.5" />}
                Files
              </button>
              {filesOpen && (
                <FileList />
              )}
            </div>

            {/* Tier Manager section */}
            <div className="border-b border-zinc-800">
              <button
                type="button"
                onClick={() => setTierManagerOpen(prev => !prev)}
                className="flex items-center gap-2 w-full px-3 py-2 text-xs font-medium text-zinc-300 hover:text-zinc-100 hover:bg-zinc-800/50 transition-colors"
              >
                {tierManagerOpen ? <ChevronDown className="w-3.5 h-3.5" /> : <ChevronRight className="w-3.5 h-3.5" />}
                Tiers
              </button>
              {tierManagerOpen && (
                <div className="px-2 pb-2">
                  <TierManager />
                </div>
              )}
            </div>

            {/* Properties Panel section */}
            <div className="border-b border-zinc-800">
              <button
                type="button"
                onClick={() => setPropertiesOpen(prev => !prev)}
                className="flex items-center gap-2 w-full px-3 py-2 text-xs font-medium text-zinc-300 hover:text-zinc-100 hover:bg-zinc-800/50 transition-colors"
              >
                {propertiesOpen ? <ChevronDown className="w-3.5 h-3.5" /> : <ChevronRight className="w-3.5 h-3.5" />}
                Properties
              </button>
              {propertiesOpen && (
                <div className="px-2 pb-2">
                  <AnnotationPanel />
                </div>
              )}
            </div>

            {/* Metrics Panel (compare mode only) */}
            {compareMode && (
              <div className="border-b border-zinc-800">
                <button
                  type="button"
                  onClick={() => setMetricsOpen(prev => !prev)}
                  className="flex items-center gap-2 w-full px-3 py-2 text-xs font-medium text-zinc-300 hover:text-zinc-100 hover:bg-zinc-800/50 transition-colors"
                >
                  {metricsOpen ? <ChevronDown className="w-3.5 h-3.5" /> : <ChevronRight className="w-3.5 h-3.5" />}
                  Metrics
                </button>
                {metricsOpen && (
                  <MetricsPanel
                    metrics={compareMetrics}
                    isLoading={false}
                    groundTruthCount={humanSegments.length}
                    predictionCount={aiSegments.length}
                  />
                )}
              </div>
            )}
          </div>
        </Panel>
      </Group>

      {/* Shortcuts help dialog (triggered by ? key) */}
      <ShortcutsDialog />

      {/* Auto-segment progress dialog */}
      <AutoSegmentDialog
        open={autoSegDialogOpen}
        onClose={() => {
          setAutoSegDialogOpen(false)
          if (autoSeg.status === 'done' || autoSeg.status === 'error') {
            autoSeg.reset()
          }
        }}
        status={autoSeg.status}
        progress={autoSeg.progress}
        error={autoSeg.error}
        onCancel={() => {
          autoSeg.cancel()
          setAutoSegDialogOpen(false)
        }}
      />

      {/* Segment context menu (right-click on SegmentBlock) */}
      <SegmentContextMenu
        state={contextMenu}
        onClose={() => setContextMenu(null)}
        onFindAllOccurrences={handleFindAllOccurrences}
      />

      {/* Conflict dialog */}
      <ConflictDialog
        open={session.hasConflict}
        onClose={() => {/* conflict requires explicit resolution */}}
        sourcePath={sourcePath}
        serverMtime={session.conflictServerMtime}
        localMtime={session.conflictLocalMtime}
        onOverwrite={session.resolveConflictOverwrite}
        onReload={session.resolveConflictReload}
      />

      {/* Save dialog (Ctrl+Shift+S) */}
      <SaveDialog
        open={saveDialogOpen}
        onClose={() => setSaveDialogOpen(false)}
        sourcePath={sourcePath}
        isDirty={isDirty}
        isSaving={session.isSaving}
        onSave={() => session.saveToFile()}
        onSaveAs={(path) => session.saveAsNewFile(path)}
      />

      {/* Aria-live region for screen reader announcements */}
      <div role="status" aria-live="polite" aria-atomic="true" className="sr-only" />
    </div>
  )
}

export default AnnotateWorkspace
