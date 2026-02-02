import { useState, useCallback, useEffect, useMemo, lazy, Suspense } from 'react'
import { useNavigate, useSearchParams } from 'react-router-dom'
import * as api from '@/api'
import {
  Play,
  Pause,
  SkipBack,
  SkipForward,
  Eye,
  EyeOff,
  AlertCircle,
  ChevronDown,
  ZoomIn,
  ZoomOut,
  Keyboard,
  Gauge,
  Layers,
  Video,
  Activity,
  Clock,
  Target,
  Percent,
  ChevronRight,
  Grid3X3,
  Box,
  Square,
  X,
  Info,
  Scissors,
} from 'lucide-react'
import { Card, CardContent, CardHeader, CardTitle } from '@/components/ui/Card'
import { Button } from '@/components/ui/Button'
import { Input } from '@/components/ui/Input'
import { Tooltip } from '@/components/ui/Tooltip'
import { VideoPlayer } from '@/components/VideoPlayer'
import { PoseViewer2D } from '@/components/PoseViewer2D'
import { Timeline } from '@/components/Timeline'
import { usePoses, usePoseFrame, useSegments, useEventListener } from '@/hooks'
import { useAppStore } from '@/stores/appStore'
import { cn, formatTime } from '@/lib/utils'
import type { Segment, VideoInfo } from '@/types'

// Lazy load PoseViewer3D for when 3D mode is selected
const PoseViewer3D = lazy(() =>
  import('@/components/PoseViewer3D')
    .then((m) => ({ default: m.PoseViewer3D }))
    .catch(() => ({
      default: () => (
        <div className="flex items-center justify-center h-full text-muted-foreground font-mono text-sm">
          3D_VIEWER_UNAVAILABLE
        </div>
      ),
    }))
)

// Playback speed options
const PLAYBACK_SPEEDS = [0.25, 0.5, 0.75, 1, 1.25, 1.5, 2]

// Keyboard shortcuts configuration
const KEYBOARD_SHORTCUTS = [
  { key: 'Space', description: 'Play/Pause' },
  { key: '←', description: 'Seek -5s' },
  { key: '→', description: 'Seek +5s' },
  { key: 'J', description: 'Prev frame' },
  { key: 'K', description: 'Next frame' },
  { key: 'Home', description: 'Start' },
  { key: 'End', description: 'End' },
  { key: '[', description: 'Speed -' },
  { key: ']', description: 'Speed +' },
]

// View mode options
type PoseViewMode = '2d' | '3d' | 'mesh'

interface ViewModeOption {
  id: PoseViewMode
  label: string
  icon: React.ComponentType<{ className?: string }>
  requiresFeatures: boolean
}

const VIEW_MODES: ViewModeOption[] = [
  { id: '2d', label: '2D', icon: Grid3X3, requiresFeatures: false },
  { id: '3d', label: '3D', icon: Box, requiresFeatures: true },
  { id: 'mesh', label: 'MESH', icon: Layers, requiresFeatures: true },
]

export function Viewer() {
  const navigate = useNavigate()
  const [searchParams, setSearchParams] = useSearchParams()
  const {
    dataSource,
    currentVideoPath,
    setCurrentVideoPath,
    currentPosePath,
    setCurrentPosePath,
    currentSegmentsPath,
    setCurrentSegmentsPath,
    currentTime,
    setCurrentTime,
    isPlaying,
    setIsPlaying,
    selectedSegment,
    setSelectedSegment,
    showPoseOverlay,
    setShowPoseOverlay,
    showSegments,
    setShowSegments,
    poseViewMode,
    setPoseViewMode,
    outputPath,
    extractedFeatures,
    getExtractedFeatures,
    timelineZoom,
    setTimelineZoom,
    pendingNavigation,
    setPendingNavigation,
    addRecentItem,
    loadInSegmenter,
  } = useAppStore()

  const [duration, setDuration] = useState(0)
  const [currentFrame, setCurrentFrame] = useState(0)
  const [selectedVideo, setSelectedVideo] = useState<VideoInfo | null>(null)
  const [showVideoDropdown, setShowVideoDropdown] = useState(false)
  const [playbackSpeed, setPlaybackSpeed] = useState(1)
  const [showSpeedDropdown, setShowSpeedDropdown] = useState(false)
  const [showShortcutsHelp, setShowShortcutsHelp] = useState(false)
  const [showPathInputs, setShowPathInputs] = useState(false)

  // Handle URL parameters - load video/poses/segments from URL
  useEffect(() => {
    const videoParam = searchParams.get('video')
    const posesParam = searchParams.get('poses')
    const segmentsParam = searchParams.get('segments')

    if (videoParam && videoParam !== currentVideoPath) {
      setCurrentVideoPath(videoParam)
      // Track as recent item
      addRecentItem({
        type: 'video',
        path: videoParam,
        name: videoParam.split('/').pop() || videoParam,
      })
    }
    if (posesParam && posesParam !== currentPosePath) {
      setCurrentPosePath(posesParam)
    }
    if (segmentsParam && segmentsParam !== currentSegmentsPath) {
      setCurrentSegmentsPath(segmentsParam)
    }

    // Clear URL params after processing (keep URL clean)
    if (videoParam || posesParam || segmentsParam) {
      setSearchParams({}, { replace: true })
    }
  }, [searchParams])

  // Handle pending navigation from other pages
  useEffect(() => {
    if (pendingNavigation && pendingNavigation.target === '/viewer') {
      const { params } = pendingNavigation
      if (params.video && params.video !== currentVideoPath) {
        setCurrentVideoPath(params.video)
      }
      if (params.poses && params.poses !== currentPosePath) {
        setCurrentPosePath(params.poses)
      }
      if (params.segments && params.segments !== currentSegmentsPath) {
        setCurrentSegmentsPath(params.segments)
      }
      // Clear pending navigation
      setPendingNavigation(null)
    }
  }, [pendingNavigation])

  // Get videos from data source
  const hasDataSource = dataSource.type !== 'none'
  const videos = dataSource.videos || []

  // Refresh videos from data source if needed (after page reload)
  useEffect(() => {
    const needsRefresh = dataSource._needsVideoRefresh && dataSource.rootPath && videos.length === 0
    if (needsRefresh) {
      // Fetch videos from the stored root path
      api.discoverVideos(dataSource.rootPath!, true)
        .then((result) => {
          if (result.videos && result.videos.length > 0) {
            // Update data source with discovered videos
            useAppStore.getState().setDataSource({
              ...dataSource,
              videos: result.videos,
              _needsVideoRefresh: false,
            })
          }
        })
        .catch((err) => {
          console.error('Failed to refresh videos:', err)
        })
    }
  }, [dataSource._needsVideoRefresh, dataSource.rootPath, videos.length])

  // Check if features are extracted for current video
  const currentFeatures = useMemo(() => {
    if (!currentVideoPath) return null
    return getExtractedFeatures(currentVideoPath)
  }, [currentVideoPath, getExtractedFeatures, extractedFeatures])

  // Check what features are available
  const hasPoseFeatures =
    !!currentFeatures?.mediapipe ||
    !!currentFeatures?.wilor ||
    !!currentFeatures?.nlf ||
    !!currentPosePath
  const hasSegmentFeatures = !!currentFeatures?.segments || !!currentSegmentsPath
  const hasWilorFeatures = !!currentFeatures?.wilor
  const hasNlfFeatures = !!currentFeatures?.nlf
  const has3DFeatures = hasWilorFeatures || hasNlfFeatures

  // Fetch pose data for current frame
  const { data: poseMetadata } = usePoses(currentPosePath || '', 0, 1, 1, !!currentPosePath)
  const { data: poseFrame } = usePoseFrame(currentPosePath || '', currentFrame, !!currentPosePath)

  // Fetch segments
  const { data: segmentsData } = useSegments(currentSegmentsPath || '', !!currentSegmentsPath)

  // Update current frame based on time
  useEffect(() => {
    if (poseMetadata?.fps) {
      setCurrentFrame(Math.floor(currentTime * poseMetadata.fps))
    }
  }, [currentTime, poseMetadata?.fps])

  // Auto-populate paths when a video is selected
  useEffect(() => {
    if (selectedVideo && outputPath) {
      setCurrentVideoPath(selectedVideo.path)
      // Only set pose/segment paths if they exist in extracted features
      // Prefer mediapipe for 2D, but fallback to wilor/nlf if available
      if (currentFeatures?.mediapipe) {
        setCurrentPosePath(currentFeatures.mediapipe)
      } else if (currentFeatures?.wilor) {
        setCurrentPosePath(currentFeatures.wilor)
      } else if (currentFeatures?.nlf) {
        setCurrentPosePath(currentFeatures.nlf)
      }
      if (currentFeatures?.segments) {
        setCurrentSegmentsPath(currentFeatures.segments)
      }
    }
  }, [selectedVideo, outputPath])

  // Auto-populate pose/segment paths when features are detected for current video
  // This handles cases where video is set via URL params or navigation
  useEffect(() => {
    if (currentVideoPath && currentFeatures && !currentPosePath) {
      // Set pose path if we have features but no path set yet
      if (currentFeatures.mediapipe) {
        setCurrentPosePath(currentFeatures.mediapipe)
      } else if (currentFeatures.wilor) {
        setCurrentPosePath(currentFeatures.wilor)
      } else if (currentFeatures.nlf) {
        setCurrentPosePath(currentFeatures.nlf)
      }
    }
    if (currentVideoPath && currentFeatures && !currentSegmentsPath) {
      if (currentFeatures.segments) {
        setCurrentSegmentsPath(currentFeatures.segments)
      }
    }
  }, [currentVideoPath, currentFeatures, currentPosePath, currentSegmentsPath])

  const handleTimeUpdate = useCallback(
    (time: number) => {
      setCurrentTime(time)
    },
    [setCurrentTime]
  )

  const handleSeek = useCallback(
    (time: number) => {
      setCurrentTime(time)
    },
    [setCurrentTime]
  )

  const handleSegmentClick = useCallback(
    (segment: Segment) => {
      setSelectedSegment(segment)
      setCurrentTime(segment.start)
    },
    [setSelectedSegment, setCurrentTime]
  )

  const skipFrames = useCallback(
    (frames: number) => {
      if (poseMetadata?.fps) {
        const newTime = Math.max(0, Math.min(duration, currentTime + frames / poseMetadata.fps))
        setCurrentTime(newTime)
      } else {
        // Fallback: assume 25 fps
        const newTime = Math.max(0, Math.min(duration, currentTime + frames / 25))
        setCurrentTime(newTime)
      }
    },
    [currentTime, duration, poseMetadata?.fps, setCurrentTime]
  )

  const skipSeconds = useCallback(
    (seconds: number) => {
      const newTime = Math.max(0, Math.min(duration, currentTime + seconds))
      setCurrentTime(newTime)
    },
    [currentTime, duration, setCurrentTime]
  )

  const handleVideoSelect = useCallback(
    (video: VideoInfo) => {
      setSelectedVideo(video)
      setCurrentVideoPath(video.path)
      setShowVideoDropdown(false)
    },
    [setCurrentVideoPath]
  )

  const changePlaybackSpeed = useCallback(
    (delta: number) => {
      const currentIndex = PLAYBACK_SPEEDS.indexOf(playbackSpeed)
      const newIndex = Math.max(0, Math.min(PLAYBACK_SPEEDS.length - 1, currentIndex + delta))
      setPlaybackSpeed(PLAYBACK_SPEEDS[newIndex])
    },
    [playbackSpeed]
  )

  // Keyboard shortcuts handler - using useCallback to memoize the handler
  const handleKeyDown = useCallback(
    (e: KeyboardEvent) => {
      // Ignore if user is typing in an input
      if (e.target instanceof HTMLInputElement || e.target instanceof HTMLTextAreaElement) {
        return
      }

      switch (e.key) {
        case ' ':
          e.preventDefault()
          setIsPlaying(!isPlaying)
          break
        case 'ArrowLeft':
          e.preventDefault()
          skipSeconds(-5)
          break
        case 'ArrowRight':
          e.preventDefault()
          skipSeconds(5)
          break
        case 'j':
        case 'J':
          e.preventDefault()
          skipFrames(-1)
          break
        case 'k':
        case 'K':
          e.preventDefault()
          skipFrames(1)
          break
        case 'Home':
          e.preventDefault()
          setCurrentTime(0)
          break
        case 'End':
          e.preventDefault()
          setCurrentTime(duration)
          break
        case '[':
          e.preventDefault()
          changePlaybackSpeed(-1)
          break
        case ']':
          e.preventDefault()
          changePlaybackSpeed(1)
          break
        case '?':
          e.preventDefault()
          setShowShortcutsHelp((prev) => !prev)
          break
      }
    },
    [isPlaying, setIsPlaying, skipSeconds, skipFrames, setCurrentTime, duration, changePlaybackSpeed]
  )

  // Attach keyboard event listener using the custom hook for proper cleanup
  useEventListener('keydown', handleKeyDown)

  // Zoom controls for timeline
  const handleZoomIn = useCallback(() => {
    setTimelineZoom(Math.min(4, timelineZoom * 1.5))
  }, [timelineZoom, setTimelineZoom])

  const handleZoomOut = useCallback(() => {
    setTimelineZoom(Math.max(0.5, timelineZoom / 1.5))
  }, [timelineZoom, setTimelineZoom])

  const handleZoomReset = useCallback(() => {
    setTimelineZoom(1)
  }, [setTimelineZoom])

  // Open current video in Segmenter
  const handleOpenInSegmenter = useCallback(() => {
    if (currentVideoPath) {
      loadInSegmenter(
        currentVideoPath,
        currentSegmentsPath, // Use as ELAN path if available
        undefined, // angles - will be auto-detected
        undefined  // hamer - will be auto-detected
      )
      navigate('/segmenter')
    }
  }, [currentVideoPath, currentSegmentsPath, loadInSegmenter, navigate])

  // If no data source but has a video path directly set, still show the viewer
  const hasDirectVideoPath = !!currentVideoPath

  // If no data source AND no direct video path, show prompt
  if (!hasDataSource && !hasDirectVideoPath) {
    return (
      <div className="h-full flex items-center justify-center p-6">
        <div className="technical-panel p-8 text-center max-w-md">
          <AlertCircle className="w-12 h-12 mx-auto mb-4 text-muted-foreground" />
          <h2 className="text-lg font-mono font-medium mb-2">NO_DATA_SOURCE</h2>
          <p className="text-sm text-muted-foreground mb-6">
            Load a dataset, select a video directory, or use URL parameters to begin viewing.
          </p>
          <div className="flex flex-col gap-2">
            <Button variant="tool" onClick={() => navigate('/')}>
              <ChevronRight className="w-4 h-4 mr-2" />
              Go to Dashboard
            </Button>
            <Button variant="outline" onClick={() => setShowPathInputs(true)}>
              <Info className="w-4 h-4 mr-2" />
              Enter Paths Manually
            </Button>
          </div>

          {/* Manual path inputs for direct access */}
          {showPathInputs && (
            <div className="mt-6 space-y-3 text-left">
              <div>
                <label className="text-xs font-mono text-muted-foreground block mb-1">VIDEO PATH</label>
                <Input
                  placeholder="/path/to/video.mp4"
                  value={currentVideoPath || ''}
                  onChange={(e) => setCurrentVideoPath(e.target.value)}
                  className="font-mono text-xs"
                />
              </div>
              <div>
                <label className="text-xs font-mono text-muted-foreground block mb-1">POSE PATH</label>
                <Input
                  placeholder="/path/to/poses.h5"
                  value={currentPosePath || ''}
                  onChange={(e) => setCurrentPosePath(e.target.value)}
                  className="font-mono text-xs"
                />
              </div>
              <div>
                <label className="text-xs font-mono text-muted-foreground block mb-1">SEGMENTS PATH</label>
                <Input
                  placeholder="/path/to/segments.eaf"
                  value={currentSegmentsPath || ''}
                  onChange={(e) => setCurrentSegmentsPath(e.target.value)}
                  className="font-mono text-xs"
                />
              </div>
            </div>
          )}
        </div>
      </div>
    )
  }

  return (
    <div className="h-full flex flex-col bg-background">
      {/* Header toolbar */}
      <div className="border-b bg-card/50">
        <div className="flex items-center gap-2 px-4 py-2">
          {/* Page title */}
          <div className="flex items-center gap-2 mr-4">
            <Video className="w-4 h-4 text-primary" />
            <span className="font-mono text-sm font-medium">VIEWER</span>
          </div>

          {/* Video selector */}
          <div className="relative">
            <Button
              variant="outline"
              size="sm"
              onClick={() => setShowVideoDropdown(!showVideoDropdown)}
              className="min-w-[200px] justify-between font-mono text-xs"
            >
              <span className="truncate">
                {selectedVideo?.name || currentVideoPath?.split('/').pop() || 'select_video'}
              </span>
              <ChevronDown className="w-3 h-3 ml-2 shrink-0" />
            </Button>

            {showVideoDropdown && (
              <div className="absolute top-full left-0 mt-1 w-80 max-h-60 overflow-auto bg-card border shadow-lg z-50">
                {videos.length > 0 ? (
                  videos.map((video) => (
                    <button
                      key={video.path}
                      className="w-full px-3 py-2 text-left text-xs font-mono hover:bg-muted truncate border-b border-border/50 last:border-0"
                      onClick={() => handleVideoSelect(video)}
                    >
                      {video.name}
                    </button>
                  ))
                ) : (
                  <p className="px-3 py-2 text-xs text-muted-foreground font-mono">
                    NO_VIDEOS_FOUND
                  </p>
                )}
              </div>
            )}
          </div>

          {/* Manual path inputs toggle */}
          <Button
            variant="ghost"
            size="sm"
            onClick={() => setShowPathInputs(!showPathInputs)}
            className={cn(showPathInputs && 'bg-muted')}
          >
            <Info className="w-4 h-4" />
          </Button>

          <div className="h-4 w-px bg-border mx-2" />

          {/* Feature toggles */}
          <div className="flex items-center gap-1">
            <Tooltip content={hasPoseFeatures ? 'Toggle pose overlay' : 'Extract poses first'}>
              <Button
                variant={showPoseOverlay ? 'default' : 'outline'}
                size="sm"
                onClick={() => setShowPoseOverlay(!showPoseOverlay)}
                disabled={!hasPoseFeatures}
                className="font-mono text-xs"
              >
                {showPoseOverlay ? <Eye className="w-3 h-3 mr-1" /> : <EyeOff className="w-3 h-3 mr-1" />}
                POSE
              </Button>
            </Tooltip>

            <Tooltip content={hasSegmentFeatures ? 'Toggle segments' : 'Extract segments first'}>
              <Button
                variant={showSegments ? 'default' : 'outline'}
                size="sm"
                onClick={() => setShowSegments(!showSegments)}
                disabled={!hasSegmentFeatures}
                className="font-mono text-xs"
              >
                <Layers className="w-3 h-3 mr-1" />
                SEGS
              </Button>
            </Tooltip>
          </div>

          <div className="h-4 w-px bg-border mx-2" />

          {/* View mode selector */}
          <div className="flex items-center gap-0.5 bg-muted p-0.5">
            {VIEW_MODES.map((mode) => {
              const Icon = mode.icon
              const disabled = mode.requiresFeatures && !has3DFeatures
              return (
                <Tooltip
                  key={mode.id}
                  content={disabled ? 'Extract WiLoR/NLF first' : `${mode.label} view`}
                >
                  <button
                    className={cn(
                      'px-2 py-1 text-xs font-mono transition-colors',
                      poseViewMode === mode.id
                        ? 'bg-background text-foreground'
                        : 'text-muted-foreground hover:text-foreground',
                      disabled && 'opacity-50 cursor-not-allowed'
                    )}
                    onClick={() => !disabled && setPoseViewMode(mode.id)}
                    disabled={disabled}
                  >
                    <Icon className="w-3 h-3 inline mr-1" />
                    {mode.label}
                  </button>
                </Tooltip>
              )
            })}
          </div>

          <div className="h-4 w-px bg-border mx-2" />

          {/* Open in Segmenter */}
          <Tooltip content="Open in Segmenter tool">
            <Button
              variant="outline"
              size="sm"
              onClick={handleOpenInSegmenter}
              disabled={!currentVideoPath}
              className="font-mono text-xs"
            >
              <Scissors className="w-3 h-3 mr-1" />
              SEGMENT
            </Button>
          </Tooltip>

          <div className="flex-1" />

          {/* Status indicators */}
          <div className="flex items-center gap-4 text-xs font-mono text-muted-foreground">
            <div className="flex items-center gap-1">
              <Clock className="w-3 h-3" />
              <span>
                {formatTime(currentTime)}/{formatTime(duration)}
              </span>
            </div>
            <div className="flex items-center gap-1">
              <Activity className="w-3 h-3" />
              <span>
                F{currentFrame}/{poseMetadata?.num_frames ?? '?'}
              </span>
            </div>
            <div className="flex items-center gap-1">
              <Gauge className="w-3 h-3" />
              <span>{poseMetadata?.fps ?? '?'}fps</span>
            </div>
          </div>

          {/* Keyboard help */}
          <Tooltip content="Keyboard shortcuts (?)">
            <Button variant="ghost" size="icon" onClick={() => setShowShortcutsHelp(!showShortcutsHelp)}>
              <Keyboard className="w-4 h-4" />
            </Button>
          </Tooltip>
        </div>

        {/* Manual path inputs (collapsible) */}
        {showPathInputs && (
          <div className="flex items-center gap-2 px-4 py-2 border-t bg-muted/50">
            <span className="text-xs font-mono text-muted-foreground w-16">POSE:</span>
            <Input
              placeholder="/path/to/poses.h5"
              value={currentPosePath || ''}
              onChange={(e) => setCurrentPosePath(e.target.value)}
              className="flex-1 font-mono text-xs h-7"
            />
            <span className="text-xs font-mono text-muted-foreground w-16">SEGS:</span>
            <Input
              placeholder="/path/to/segments.eaf"
              value={currentSegmentsPath || ''}
              onChange={(e) => setCurrentSegmentsPath(e.target.value)}
              className="flex-1 font-mono text-xs h-7"
            />
          </div>
        )}
      </div>

      {/* Keyboard Shortcuts Modal */}
      {showShortcutsHelp && (
        <div
          className="fixed inset-0 bg-black/50 flex items-center justify-center z-50"
          onClick={() => setShowShortcutsHelp(false)}
        >
          <div className="technical-panel w-72" onClick={(e) => e.stopPropagation()}>
            <div className="flex items-center justify-between p-3 border-b">
              <div className="flex items-center gap-2">
                <Keyboard className="w-4 h-4" />
                <span className="font-mono text-sm">SHORTCUTS</span>
              </div>
              <Button variant="ghost" size="icon" onClick={() => setShowShortcutsHelp(false)}>
                <X className="w-4 h-4" />
              </Button>
            </div>
            <div className="p-3 space-y-1.5">
              {KEYBOARD_SHORTCUTS.map(({ key, description }) => (
                <div key={key} className="flex justify-between items-center text-xs">
                  <span className="text-muted-foreground">{description}</span>
                  <kbd className="px-1.5 py-0.5 bg-muted font-mono text-[10px]">{key}</kbd>
                </div>
              ))}
            </div>
          </div>
        </div>
      )}

      {/* Main content area */}
      <div className="flex-1 flex overflow-hidden">
        {/* Left: Video + Pose panels */}
        <div className="flex-1 flex flex-col p-4 gap-3 overflow-auto">
          {/* Video and Pose viewers */}
          <div className="grid grid-cols-1 lg:grid-cols-2 gap-3">
            {/* Video Player Panel */}
            <Card variant="technical">
              <CardHeader className="py-2 px-3">
                <CardTitle className="text-xs font-mono flex items-center gap-2">
                  <Video className="w-3 h-3" />
                  VIDEO_SOURCE
                </CardTitle>
              </CardHeader>
              <CardContent className="p-0">
                {currentVideoPath ? (
                  <VideoPlayer
                    src={api.getVideoStreamUrl(currentVideoPath)}
                    currentTime={currentTime}
                    isPlaying={isPlaying}
                    onTimeUpdate={handleTimeUpdate}
                    onPlayPause={setIsPlaying}
                    onDurationChange={setDuration}
                    playbackRate={playbackSpeed}
                    className="aspect-video"
                  />
                ) : (
                  <div className="aspect-video flex items-center justify-center bg-muted/50 text-muted-foreground font-mono text-sm">
                    SELECT_VIDEO
                  </div>
                )}
              </CardContent>
            </Card>

            {/* Pose Viewer Panel */}
            <Card variant="technical" className={!hasPoseFeatures ? 'opacity-60' : ''}>
              <CardHeader className="py-2 px-3">
                <CardTitle className="text-xs font-mono flex items-center gap-2">
                  <Activity className="w-3 h-3" />
                  POSE_DATA
                  <span className="text-[10px] text-muted-foreground ml-auto">
                    {poseViewMode.toUpperCase()}
                  </span>
                </CardTitle>
              </CardHeader>
              <CardContent className="flex items-center justify-center p-2">
                {hasPoseFeatures ? (
                  poseViewMode === '2d' ? (
                    <PoseViewer2D
                      poseData={poseFrame?.data}
                      confidence={poseFrame?.confidence}
                      format={poseMetadata?.format}
                      width={350}
                      height={350}
                      showConfidence
                    />
                  ) : (
                    <Suspense
                      fallback={
                        <div className="w-[350px] h-[350px] flex items-center justify-center font-mono text-sm text-muted-foreground">
                          LOADING_3D...
                        </div>
                      }
                    >
                      <PoseViewer3D
                        poseData={poseFrame?.data}
                        mode={poseViewMode}
                        wilorPath={currentFeatures?.wilor}
                        nlfPath={currentFeatures?.nlf}
                        frame={currentFrame}
                        width={350}
                        height={350}
                      />
                    </Suspense>
                  )
                ) : (
                  <div className="w-[350px] h-[350px] flex items-center justify-center text-center p-4">
                    <div>
                      <Square className="w-8 h-8 mx-auto mb-2 text-muted-foreground" />
                      <p className="font-mono text-xs text-muted-foreground mb-3">NO_POSE_DATA</p>
                      <Button variant="tool" size="sm" onClick={() => navigate('/extract')}>
                        <ChevronRight className="w-3 h-3 mr-1" />
                        Extract Features
                      </Button>
                    </div>
                  </div>
                )}
              </CardContent>
            </Card>
          </div>

          {/* Playback controls */}
          <Card variant="technical">
            <CardContent className="py-2 px-3">
              <div className="flex items-center gap-2">
                {/* Transport controls */}
                <div className="flex items-center gap-0.5">
                  <Tooltip content="Skip back 10 frames">
                    <Button
                      variant="ghost"
                      size="icon"
                      className="h-8 w-8"
                      onClick={() => skipFrames(-10)}
                      disabled={!currentVideoPath}
                    >
                      <SkipBack className="w-4 h-4" />
                    </Button>
                  </Tooltip>
                  <Tooltip content="Previous frame (J)">
                    <Button
                      variant="ghost"
                      size="sm"
                      className="h-8 w-8 font-mono text-xs"
                      onClick={() => skipFrames(-1)}
                      disabled={!currentVideoPath}
                    >
                      -1
                    </Button>
                  </Tooltip>
                  <Tooltip content="Play/Pause (Space)">
                    <Button
                      variant="default"
                      size="icon"
                      className="h-8 w-8"
                      onClick={() => setIsPlaying(!isPlaying)}
                      disabled={!currentVideoPath}
                    >
                      {isPlaying ? <Pause className="w-4 h-4" /> : <Play className="w-4 h-4" />}
                    </Button>
                  </Tooltip>
                  <Tooltip content="Next frame (K)">
                    <Button
                      variant="ghost"
                      size="sm"
                      className="h-8 w-8 font-mono text-xs"
                      onClick={() => skipFrames(1)}
                      disabled={!currentVideoPath}
                    >
                      +1
                    </Button>
                  </Tooltip>
                  <Tooltip content="Skip forward 10 frames">
                    <Button
                      variant="ghost"
                      size="icon"
                      className="h-8 w-8"
                      onClick={() => skipFrames(10)}
                      disabled={!currentVideoPath}
                    >
                      <SkipForward className="w-4 h-4" />
                    </Button>
                  </Tooltip>
                </div>

                <div className="h-4 w-px bg-border mx-1" />

                {/* Playback Speed Dropdown */}
                <div className="relative">
                  <Tooltip content="Playback speed ([ / ])">
                    <Button
                      variant="ghost"
                      size="sm"
                      className="h-8 font-mono text-xs"
                      onClick={() => setShowSpeedDropdown(!showSpeedDropdown)}
                    >
                      <Gauge className="w-3 h-3 mr-1" />
                      {playbackSpeed}x
                      <ChevronDown className="w-3 h-3 ml-1" />
                    </Button>
                  </Tooltip>
                  {showSpeedDropdown && (
                    <div className="absolute bottom-full left-0 mb-1 bg-card border shadow-lg z-50">
                      {PLAYBACK_SPEEDS.map((speed) => (
                        <button
                          key={speed}
                          className={cn(
                            'block w-full px-3 py-1.5 text-xs font-mono text-left hover:bg-muted',
                            speed === playbackSpeed && 'bg-primary/10 text-primary'
                          )}
                          onClick={() => {
                            setPlaybackSpeed(speed)
                            setShowSpeedDropdown(false)
                          }}
                        >
                          {speed}x
                        </button>
                      ))}
                    </div>
                  )}
                </div>

                <div className="flex-1" />

                {/* Time display */}
                <div className="stat-display py-1 px-2">
                  <span className="text-[10px] text-muted-foreground mr-2">TIME</span>
                  <span className="font-mono text-xs">
                    {formatTime(currentTime)} / {formatTime(duration)}
                  </span>
                </div>

                <div className="stat-display py-1 px-2">
                  <span className="text-[10px] text-muted-foreground mr-2">FRAME</span>
                  <span className="font-mono text-xs">
                    {currentFrame} / {poseMetadata?.num_frames ?? '?'}
                  </span>
                </div>
              </div>
            </CardContent>
          </Card>

          {/* Timeline with Zoom Controls */}
          {showSegments && hasSegmentFeatures && (
            <Card variant="technical">
              <CardHeader className="py-2 px-3">
                <div className="flex items-center justify-between">
                  <CardTitle className="text-xs font-mono flex items-center gap-2">
                    <Layers className="w-3 h-3" />
                    TIMELINE
                    <span className="text-[10px] text-muted-foreground ml-2">
                      {segmentsData?.segments?.length ?? 0} segments
                    </span>
                  </CardTitle>
                  <div className="flex items-center gap-0.5">
                    <Tooltip content="Zoom out">
                      <Button variant="ghost" size="icon" className="h-6 w-6" onClick={handleZoomOut}>
                        <ZoomOut className="w-3 h-3" />
                      </Button>
                    </Tooltip>
                    <Button
                      variant="ghost"
                      size="sm"
                      className="h-6 text-[10px] font-mono px-1.5"
                      onClick={handleZoomReset}
                    >
                      {timelineZoom.toFixed(1)}x
                    </Button>
                    <Tooltip content="Zoom in">
                      <Button variant="ghost" size="icon" className="h-6 w-6" onClick={handleZoomIn}>
                        <ZoomIn className="w-3 h-3" />
                      </Button>
                    </Tooltip>
                  </div>
                </div>
              </CardHeader>
              <CardContent className="py-3 px-3 overflow-x-auto">
                <div style={{ width: `${timelineZoom * 100}%`, minWidth: '100%' }}>
                  <Timeline
                    duration={duration}
                    currentTime={currentTime}
                    segments={segmentsData?.segments || []}
                    onSeek={handleSeek}
                    onSegmentClick={handleSegmentClick}
                    selectedSegment={selectedSegment}
                    zoom={timelineZoom}
                    showLabels
                  />
                </div>
              </CardContent>
            </Card>
          )}

          {/* Show message if segments requested but not available */}
          {showSegments && !hasSegmentFeatures && (
            <Card variant="technical" className="border-dashed">
              <CardContent className="py-6 text-center">
                <Layers className="w-6 h-6 mx-auto mb-2 text-muted-foreground" />
                <p className="font-mono text-xs text-muted-foreground mb-1">NO_SEGMENTS</p>
                <p className="text-[10px] text-muted-foreground">
                  Run auto-segmentation in Extract page
                </p>
              </CardContent>
            </Card>
          )}
        </div>

        {/* Right: Segment details panel */}
        {selectedSegment && (
          <div className="w-72 border-l bg-card/50 flex flex-col">
            <div className="p-3 border-b flex items-center justify-between">
              <div className="flex items-center gap-2">
                <Target className="w-4 h-4 text-primary" />
                <span className="font-mono text-xs font-medium">SEGMENT</span>
              </div>
              <Button variant="ghost" size="icon" className="h-6 w-6" onClick={() => setSelectedSegment(undefined)}>
                <X className="w-3 h-3" />
              </Button>
            </div>

            <div className="flex-1 overflow-auto p-3 space-y-4">
              {/* Label */}
              <div>
                <label className="text-[10px] font-mono text-muted-foreground block mb-1">LABEL</label>
                <p className="font-mono text-sm bg-muted px-2 py-1">
                  {selectedSegment.label || '(empty)'}
                </p>
              </div>

              {/* Timing */}
              <div className="grid grid-cols-2 gap-2">
                <div>
                  <label className="text-[10px] font-mono text-muted-foreground block mb-1">START</label>
                  <p className="font-mono text-xs bg-muted px-2 py-1">{formatTime(selectedSegment.start)}</p>
                </div>
                <div>
                  <label className="text-[10px] font-mono text-muted-foreground block mb-1">END</label>
                  <p className="font-mono text-xs bg-muted px-2 py-1">{formatTime(selectedSegment.end)}</p>
                </div>
              </div>

              {/* Duration */}
              <div>
                <label className="text-[10px] font-mono text-muted-foreground block mb-1">DURATION</label>
                <p className="font-mono text-xs bg-muted px-2 py-1">
                  {(selectedSegment.end - selectedSegment.start).toFixed(3)}s
                </p>
              </div>

              {/* Tier */}
              <div>
                <label className="text-[10px] font-mono text-muted-foreground block mb-1">TIER</label>
                <p className="font-mono text-xs bg-muted px-2 py-1">{selectedSegment.tier}</p>
              </div>

              {/* Confidence */}
              {selectedSegment.confidence !== undefined && (
                <div>
                  <label className="text-[10px] font-mono text-muted-foreground block mb-1">
                    <Percent className="w-3 h-3 inline mr-1" />
                    CONFIDENCE
                  </label>
                  <div className="bg-muted px-2 py-1">
                    <div className="flex items-center justify-between mb-1">
                      <span className="font-mono text-xs">
                        {(selectedSegment.confidence * 100).toFixed(1)}%
                      </span>
                    </div>
                    <div className="h-1 bg-background">
                      <div
                        className="h-full bg-primary transition-all"
                        style={{ width: `${selectedSegment.confidence * 100}%` }}
                      />
                    </div>
                  </div>
                </div>
              )}

              {/* Actions */}
              <div className="pt-2 space-y-2">
                <Button
                  variant="outline"
                  size="sm"
                  className="w-full font-mono text-xs"
                  onClick={() => setCurrentTime(selectedSegment.start)}
                >
                  <SkipBack className="w-3 h-3 mr-2" />
                  GO_TO_START
                </Button>
                <Button
                  variant="outline"
                  size="sm"
                  className="w-full font-mono text-xs"
                  onClick={() => setCurrentTime(selectedSegment.end)}
                >
                  <SkipForward className="w-3 h-3 mr-2" />
                  GO_TO_END
                </Button>
              </div>
            </div>
          </div>
        )}
      </div>
    </div>
  )
}
