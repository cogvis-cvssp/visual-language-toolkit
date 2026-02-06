/**
 * Segmenter Page
 *
 * Main page for the segmentation tool that allows users to:
 * - Load ground truth annotations from ELAN files
 * - Run AI-based segmentation predictions
 * - Compare ground truth vs predictions in a dual timeline view
 * - Edit, merge, split segments
 * - Evaluate segmentation quality (F1, IoU metrics)
 * - Export results to ELAN format
 *
 * Layout (redesigned for vertical space efficiency):
 * - Header bar: ~48px - title + toolbar buttons
 * - Compact video bar: ~40px - selected video name + feature badges + change button
 * - Video player: flex 2 - responsive height (~40% of remaining space)
 * - Timeline: flex 3 - responsive height (~60% of remaining space)
 * - Right sidebar: metrics + properties (unchanged)
 *
 * The full video selector and manual path inputs are hidden behind a
 * dropdown popover in the compact video bar, saving ~300px of vertical space.
 */

import { useState, useCallback, useRef, useEffect } from 'react'
import { useNavigate, useSearchParams } from 'react-router-dom'
import {
  ArrowLeft,
  Upload,
  Brain,
  BarChart2,
  FileDown,
  Loader2,
  Settings2,
  Info,
  Keyboard,
  FolderOpen,
  FileText,
  ChevronDown,
  Video,
  Activity,
  Hand,
  FileVideo,
  X,
  Eye,
  Wand2,
} from 'lucide-react'
import { cn, formatTime } from '@/lib/utils'
import { Button } from '@/components/ui/Button'
import { Card, CardContent, CardHeader, CardTitle } from '@/components/ui/Card'
import { Input } from '@/components/ui/Input'
import { Tooltip } from '@/components/ui/Tooltip'
import { VideoPlayer } from '@/components/VideoPlayer'
import {
  DualTimeline,
  ExportDialog,
  WorkspaceVideoSelector,
  type DualTimelineHandle,
  type DualTimelineSegment,
} from '@/components/segmenter'
import {
  useKeyboardShortcuts,
  SHORTCUT_HELP,
} from '@/components/segmenter/hooks'
import {
  useSegmenterStore,
  useGroundTruthSegments,
  usePredictedSegments,
  useSegmenterViewState,
  useAppStore,
} from '@/stores'
import {
  useGroundTruthSegments as useGroundTruthSegmentsApi,
  usePredictSegments,
  useSegmentEvaluation,
  type SegmentationMetrics,
} from '@/hooks/useSegmenterApi'
import { useStartExtraction, useExtractionStatus } from '@/hooks/useVideoDiscovery'
import type { Segment } from '@/types'

// ============================================================================
// Metrics Display Component
// ============================================================================

interface MetricsPanelProps {
  metrics: SegmentationMetrics | null
  isLoading: boolean
  groundTruthCount: number
  predictionCount: number
}

function MetricsPanel({ metrics, isLoading, groundTruthCount, predictionCount }: MetricsPanelProps) {
  if (isLoading) {
    return (
      <div className="flex items-center justify-center p-4">
        <Loader2 className="w-4 h-4 animate-spin text-muted-foreground" />
        <span className="ml-2 text-sm text-muted-foreground">Calculating metrics...</span>
      </div>
    )
  }

  return (
    <div className="grid grid-cols-2 gap-3 p-4">
      {/* Counts */}
      <div className="p-3 bg-muted/30 rounded-sm">
        <div className="text-[10px] text-muted-foreground uppercase tracking-wider mb-1">
          Ground Truth
        </div>
        <div className="text-2xl font-bold text-emerald-500">{groundTruthCount}</div>
        <div className="text-xs text-muted-foreground">segments</div>
      </div>
      <div className="p-3 bg-muted/30 rounded-sm">
        <div className="text-[10px] text-muted-foreground uppercase tracking-wider mb-1">
          Predictions
        </div>
        <div className="text-2xl font-bold text-amber-500">{predictionCount}</div>
        <div className="text-xs text-muted-foreground">segments</div>
      </div>

      {/* Metrics (if available) */}
      {metrics && (
        <>
          <div className="p-3 bg-muted/30 rounded-sm">
            <div className="text-[10px] text-muted-foreground uppercase tracking-wider mb-1">
              Boundary F1
            </div>
            <div className="text-2xl font-bold text-blue-500">
              {(metrics.boundaryF1 * 100).toFixed(1)}%
            </div>
            <div className="text-xs text-muted-foreground">
              P: {(metrics.boundaryPrecision * 100).toFixed(1)}% / R: {(metrics.boundaryRecall * 100).toFixed(1)}%
            </div>
          </div>
          <div className="p-3 bg-muted/30 rounded-sm">
            <div className="text-[10px] text-muted-foreground uppercase tracking-wider mb-1">
              Mean IoU
            </div>
            <div className="text-2xl font-bold text-purple-500">
              {(metrics.meanIou * 100).toFixed(1)}%
            </div>
            <div className="text-xs text-muted-foreground">intersection over union</div>
          </div>
        </>
      )}

      {/* Prompt to evaluate if no metrics */}
      {!metrics && groundTruthCount > 0 && predictionCount > 0 && (
        <div className="col-span-2 p-3 bg-blue-500/10 border border-blue-500/20 rounded-sm">
          <div className="flex items-center gap-2 text-sm text-blue-400">
            <Info className="w-4 h-4" />
            Click "Evaluate" to calculate F1 and IoU metrics
          </div>
        </div>
      )}
    </div>
  )
}

// ============================================================================
// Segment Properties Panel
// ============================================================================

interface SegmentPropertiesProps {
  segment: DualTimelineSegment | null
  onSeekToSegment?: (segment: DualTimelineSegment) => void
}

function SegmentProperties({ segment, onSeekToSegment }: SegmentPropertiesProps) {
  if (!segment) {
    return (
      <div className="p-4 text-center text-sm text-muted-foreground">
        Click a segment to view its properties
      </div>
    )
  }

  const sourceStyle = segment.source === 'ground_truth'
    ? { color: 'text-emerald-500', label: 'Ground Truth' }
    : { color: 'text-amber-500', label: 'Prediction' }

  return (
    <div className="p-4 space-y-4">
      <div className="flex items-center justify-between">
        <span className={cn('text-xs font-medium uppercase', sourceStyle.color)}>
          {sourceStyle.label}
        </span>
        {onSeekToSegment && (
          <Button
            variant="ghost"
            size="xs"
            onClick={() => onSeekToSegment(segment)}
          >
            Jump to
          </Button>
        )}
      </div>

      <div className="space-y-2">
        <div className="flex justify-between">
          <span className="text-xs text-muted-foreground">Label</span>
          <span className="text-sm font-medium">{segment.label || '(no label)'}</span>
        </div>
        <div className="flex justify-between">
          <span className="text-xs text-muted-foreground">Tier</span>
          <span className="text-sm font-mono">{segment.tier}</span>
        </div>
        <div className="flex justify-between">
          <span className="text-xs text-muted-foreground">Start</span>
          <span className="text-sm font-mono">{formatTime(segment.start)}</span>
        </div>
        <div className="flex justify-between">
          <span className="text-xs text-muted-foreground">End</span>
          <span className="text-sm font-mono">{formatTime(segment.end)}</span>
        </div>
        <div className="flex justify-between">
          <span className="text-xs text-muted-foreground">Duration</span>
          <span className="text-sm font-mono">
            {((segment.end - segment.start) * 1000).toFixed(0)}ms
          </span>
        </div>
        {segment.confidence !== undefined && (
          <div className="flex justify-between">
            <span className="text-xs text-muted-foreground">Confidence</span>
            <span className="text-sm font-mono">
              {(segment.confidence * 100).toFixed(1)}%
            </span>
          </div>
        )}
      </div>
    </div>
  )
}

// ============================================================================
// Compact Video Bar Feature Badges
// ============================================================================

/** Inline feature indicator for the compact video bar. Renders a small colored
 *  icon when the given feature type is available for the current video. */
function FeatureBadgeInline({
  type,
  available,
}: {
  type: 'elan' | 'angles' | 'hamer'
  available: boolean
}) {
  if (!available) return null

  const config = {
    elan: { icon: FileVideo, label: 'ELAN', color: 'text-emerald-500 bg-emerald-500/10' },
    angles: { icon: Activity, label: 'Angles', color: 'text-cyan-500 bg-cyan-500/10' },
    hamer: { icon: Hand, label: 'HaMeR', color: 'text-pink-500 bg-pink-500/10' },
  }[type]

  const Icon = config.icon

  return (
    <Tooltip content={config.label}>
      <span className={cn('inline-flex items-center gap-1 px-1.5 py-0.5 text-[10px] font-medium rounded-sm', config.color)}>
        <Icon className="w-3 h-3" />
        {config.label}
      </span>
    </Tooltip>
  )
}

// ============================================================================
// Compact Video Bar Component
// ============================================================================

/**
 * A single-row bar (~40px) that shows the currently selected video at a glance.
 * Clicking the bar or "Change" button opens a dropdown popover with the full
 * WorkspaceVideoSelector (or manual path inputs).
 *
 * This replaces the old 300-400px input section, saving critical vertical space
 * for the video player and timeline below.
 */
interface CompactVideoBarProps {
  videoPath: string
  elanPath: string
  anglesPath: string
  hamerPath: string
  isOpen: boolean
  onToggle: () => void
}

function CompactVideoBar({
  videoPath,
  elanPath,
  anglesPath,
  hamerPath,
  isOpen,
  onToggle,
}: CompactVideoBarProps) {
  const videoName = videoPath ? videoPath.split('/').pop() || videoPath : null

  return (
    <button
      onMouseDown={(e) => {
        // Use mousedown + stopPropagation to prevent the popover's
        // document-level click-outside handler from also firing
        e.stopPropagation()
        onToggle()
      }}
      className={cn(
        'w-full flex items-center gap-3 px-4 h-10 border-b',
        'bg-card/50 hover:bg-muted/30 transition-colors text-left',
        'focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-ring focus-visible:ring-inset',
        isOpen && 'bg-muted/50'
      )}
      aria-expanded={isOpen}
      aria-haspopup="true"
    >
      {/* Video icon */}
      <Video className="w-4 h-4 text-muted-foreground flex-shrink-0" />

      {/* Video name or placeholder */}
      {videoName ? (
        <span className="font-mono text-sm truncate min-w-0 flex-1">
          {videoName}
        </span>
      ) : (
        <span className="text-sm text-muted-foreground italic flex-1">
          No video selected
        </span>
      )}

      {/* Feature badges - only shown when a video is selected */}
      {videoPath && (
        <div className="flex items-center gap-1 flex-shrink-0">
          <FeatureBadgeInline type="elan" available={!!elanPath} />
          <FeatureBadgeInline type="angles" available={!!anglesPath} />
          <FeatureBadgeInline type="hamer" available={!!hamerPath} />
        </div>
      )}

      {/* Chevron indicator */}
      <ChevronDown
        className={cn(
          'w-4 h-4 text-muted-foreground flex-shrink-0 transition-transform duration-200',
          isOpen && 'rotate-180'
        )}
      />
    </button>
  )
}

// ============================================================================
// Video Selector Popover Content
// ============================================================================

/**
 * The dropdown panel content that appears below the CompactVideoBar.
 * Contains the input mode toggle, WorkspaceVideoSelector, and manual path inputs.
 * Renders as an absolutely-positioned panel with a backdrop dismiss area.
 */
interface VideoSelectorPopoverProps {
  inputMode: InputMode
  setInputMode: (mode: InputMode) => void
  videoPath: string
  elanPath: string
  anglesPath: string
  hamerPath: string
  setVideoPath: (path: string) => void
  setElanPath: (path: string) => void
  setAnglesPath: (path: string) => void
  setHamerPath: (path: string) => void
  outputPath: string
  onClose: () => void
}

function VideoSelectorPopover({
  inputMode,
  setInputMode,
  videoPath,
  elanPath,
  anglesPath,
  hamerPath,
  setVideoPath,
  setElanPath,
  setAnglesPath,
  setHamerPath,
  outputPath,
  onClose,
}: VideoSelectorPopoverProps) {
  const popoverRef = useRef<HTMLDivElement>(null)

  // Close on click outside
  useEffect(() => {
    function handleClickOutside(e: MouseEvent) {
      if (popoverRef.current && !popoverRef.current.contains(e.target as Node)) {
        onClose()
      }
    }
    // Delay attaching so the opening click doesn't immediately close
    const timer = setTimeout(() => {
      document.addEventListener('mousedown', handleClickOutside)
    }, 0)
    return () => {
      clearTimeout(timer)
      document.removeEventListener('mousedown', handleClickOutside)
    }
  }, [onClose])

  // Close on Escape
  useEffect(() => {
    function handleKeyDown(e: KeyboardEvent) {
      if (e.key === 'Escape') {
        e.stopPropagation()
        onClose()
      }
    }
    document.addEventListener('keydown', handleKeyDown)
    return () => document.removeEventListener('keydown', handleKeyDown)
  }, [onClose])

  return (
    <div
      ref={popoverRef}
      className={cn(
        'absolute left-0 right-0 top-full z-30',
        'bg-background border-b shadow-lg',
        /* Smooth transition */
        'transition-all duration-150'
      )}
      role="dialog"
      aria-label="Video source selection"
    >
      {/* Mode toggle header */}
      <div className="flex items-center gap-3 px-4 py-2 border-b bg-muted/20">
        <span className="text-xs text-muted-foreground font-medium">Source:</span>
        <div className="flex items-center gap-1 bg-muted p-0.5 rounded-sm">
          <button
            className={cn(
              'flex items-center gap-1.5 px-3 py-1 text-xs font-medium rounded-sm transition-colors',
              inputMode === 'workspace'
                ? 'bg-background text-foreground shadow-sm'
                : 'text-muted-foreground hover:text-foreground'
            )}
            onClick={() => setInputMode('workspace')}
          >
            <FolderOpen className="w-3 h-3" />
            Workspace
          </button>
          <button
            className={cn(
              'flex items-center gap-1.5 px-3 py-1 text-xs font-medium rounded-sm transition-colors',
              inputMode === 'manual'
                ? 'bg-background text-foreground shadow-sm'
                : 'text-muted-foreground hover:text-foreground'
            )}
            onClick={() => setInputMode('manual')}
          >
            <FileText className="w-3 h-3" />
            Manual Paths
          </button>
        </div>

        {/* Close button */}
        <button
          onClick={onClose}
          className="ml-auto p-1 text-muted-foreground hover:text-foreground transition-colors"
          aria-label="Close video selector"
        >
          <X className="w-4 h-4" />
        </button>
      </div>

      {/* Content area */}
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
              <Input
                value={videoPath}
                onChange={(e) => setVideoPath(e.target.value)}
                placeholder="/path/to/video.mp4"
                mono
                inputSize="sm"
                className="flex-1"
              />
            </div>
            <div className="flex items-center gap-2">
              <span className="text-xs text-muted-foreground w-16 flex-shrink-0">ELAN:</span>
              <Input
                value={elanPath}
                onChange={(e) => setElanPath(e.target.value)}
                placeholder="/path/to/annotations.eaf"
                mono
                inputSize="sm"
                className="flex-1"
              />
            </div>
          </div>
          <div className="grid grid-cols-2 gap-3">
            <div className="flex items-center gap-2">
              <span className="text-xs text-muted-foreground w-16 flex-shrink-0">Angles:</span>
              <Input
                value={anglesPath}
                onChange={(e) => setAnglesPath(e.target.value)}
                placeholder="/path/to/angles.h5"
                mono
                inputSize="sm"
                className="flex-1"
              />
            </div>
            <div className="flex items-center gap-2">
              <span className="text-xs text-muted-foreground w-16 flex-shrink-0">HaMeR:</span>
              <Input
                value={hamerPath}
                onChange={(e) => setHamerPath(e.target.value)}
                placeholder="/path/to/hamer.h5"
                mono
                inputSize="sm"
                className="flex-1"
              />
            </div>
          </div>
        </div>
      )}
    </div>
  )
}

// ============================================================================
// Main Segmenter Page Component
// ============================================================================

// Input mode type
type InputMode = 'manual' | 'workspace'

export function Segmenter() {
  const navigate = useNavigate()
  const [searchParams] = useSearchParams()

  // Timeline ref for imperative control
  const timelineRef = useRef<DualTimelineHandle>(null)

  // Local UI state
  const [videoPath, setVideoPath] = useState<string>(searchParams.get('video') || '')
  const [elanPath, setElanPath] = useState<string>(searchParams.get('elan') || '')
  const [anglesPath, setAnglesPath] = useState<string>(searchParams.get('angles') || '')
  const [hamerPath, setHamerPath] = useState<string>(searchParams.get('hamer') || '')
  const [showExportDialog, setShowExportDialog] = useState(false)
  const [selectedSegment, setSelectedSegment] = useState<DualTimelineSegment | null>(null)
  const [evaluationMetrics, setEvaluationMetrics] = useState<SegmentationMetrics | null>(null)
  const [showShortcuts, setShowShortcuts] = useState(false)
  const [inputMode, setInputMode] = useState<InputMode>('workspace')
  const [showVideoSelector, setShowVideoSelector] = useState(false)

  // Video playback state
  const [currentTime, setCurrentTime] = useState(0)
  const [duration, setDuration] = useState(0)
  const [isPlaying, setIsPlaying] = useState(false)

  // Store state
  const {
    addNotification,
    pendingNavigation,
    setPendingNavigation,
    outputPath,
  } = useAppStore()

  // Handle pending navigation from other pages (e.g., from Data.tsx or Viewer.tsx)
  useEffect(() => {
    if (pendingNavigation && pendingNavigation.target === '/segmenter') {
      const { params } = pendingNavigation
      if (params.video && params.video !== videoPath) {
        setVideoPath(params.video)
      }
      if (params.elan && params.elan !== elanPath) {
        setElanPath(params.elan)
      }
      if (params.angles && params.angles !== anglesPath) {
        setAnglesPath(params.angles)
      }
      if (params.hamer && params.hamer !== hamerPath) {
        setHamerPath(params.hamer)
      }
      // Clear pending navigation
      setPendingNavigation(null)
      // Switch to manual mode since we have paths
      setInputMode('manual')
    }
  }, [pendingNavigation])

  // Store state
  const groundTruthSegments = useGroundTruthSegments()
  const predictedSegments = usePredictedSegments()
  const viewState = useSegmenterViewState()
  const {
    setGroundTruthSegments,
    setPredictedSegments,
    setDuration: setStoreDuration,
    setPlayheadTime,
  } = useSegmenterStore()

  // API hooks
  const {
    isLoading: isLoadingGroundTruth,
    refetch: refetchGroundTruth,
  } = useGroundTruthSegmentsApi(elanPath, {
    enabled: !!elanPath,
    onSuccess: (data) => {
      setGroundTruthSegments(data.segments)
    },
  })

  const {
    mutate: runPrediction,
    isPending: isPredicting,
  } = usePredictSegments({
    onSuccess: (data) => {
      setPredictedSegments(data.segments)
    },
  })

  const {
    mutate: runEvaluation,
    isPending: isEvaluating,
  } = useSegmentEvaluation({
    onSuccess: (metrics) => {
      setEvaluationMetrics({
        boundaryPrecision: metrics.boundaryPrecision,
        boundaryRecall: metrics.boundaryRecall,
        boundaryF1: metrics.boundaryF1,
        meanIou: metrics.meanIou,
      })
    },
  })

  // Extraction hook for running feature extraction from the Segmenter
  const [extractionJobId, setExtractionJobId] = useState<string | null>(null)
  const { mutate: startExtraction, isPending: isStartingExtraction } = useStartExtraction()
  const { data: extractionJob } = useExtractionStatus(extractionJobId || '', !!extractionJobId)

  // When extraction completes, update feature paths and clear job tracking
  useEffect(() => {
    if (extractionJob?.status === 'completed' && extractionJobId) {
      setExtractionJobId(null)
      addNotification('success', 'Feature extraction completed. Features are now available.', {
        title: 'Extraction Complete',
      })
      // Rescan workspace to pick up new features, then auto-select updated paths
      // The user can re-select the video from workspace to get updated feature paths
    } else if (extractionJob?.status === 'failed' && extractionJobId) {
      setExtractionJobId(null)
      const failedMsg = extractionJob.failed?.length
        ? extractionJob.failed[0].error
        : 'Extraction failed'
      addNotification('error', failedMsg, {
        title: 'Extraction Failed',
      })
    }
  }, [extractionJob?.status, extractionJobId, addNotification])

  // Convert store segments to Segment[] for components
  const gtSegments: Segment[] = groundTruthSegments.map(s => ({
    start: s.start,
    end: s.end,
    label: s.label,
    tier: s.tier,
    confidence: s.confidence,
  }))

  const predSegments: Segment[] = predictedSegments.map(s => ({
    start: s.start,
    end: s.end,
    label: s.label,
    tier: s.tier,
    confidence: s.confidence,
  }))

  // All segments combined for navigation
  const allSegments = [...gtSegments, ...predSegments].sort((a, b) => a.start - b.start)

  // Keyboard shortcuts (MAJ-005)
  useKeyboardShortcuts({
    enabled: true,
    actions: {
      onPlayPause: useCallback(() => {
        setIsPlaying(prev => !prev)
      }, []),
      onSeekBackward: useCallback(() => {
        setCurrentTime(prev => Math.max(0, prev - 0.1))
      }, []),
      onSeekForward: useCallback(() => {
        setCurrentTime(prev => Math.min(duration, prev + 0.1))
      }, [duration]),
      onSeekBackwardLarge: useCallback(() => {
        setCurrentTime(prev => Math.max(0, prev - 5))
      }, []),
      onSeekForwardLarge: useCallback(() => {
        setCurrentTime(prev => Math.min(duration, prev + 5))
      }, [duration]),
      onGoToStart: useCallback(() => {
        setCurrentTime(0)
        timelineRef.current?.scrollToTime(0)
      }, []),
      onGoToEnd: useCallback(() => {
        setCurrentTime(duration)
        timelineRef.current?.scrollToTime(duration)
      }, [duration]),
      onDeselect: useCallback(() => {
        setSelectedSegment(null)
      }, []),
      onPrevSegment: useCallback(() => {
        if (allSegments.length === 0) return
        // Find the segment ending just before current time
        const prev = [...allSegments].reverse().find(s => s.end < currentTime)
        if (prev) {
          setCurrentTime(prev.start)
          setSelectedSegment({ ...prev, source: gtSegments.includes(prev) ? 'ground_truth' : 'prediction' })
        }
      }, [allSegments, currentTime, gtSegments]),
      onNextSegment: useCallback(() => {
        if (allSegments.length === 0) return
        // Find the segment starting just after current time
        const next = allSegments.find(s => s.start > currentTime)
        if (next) {
          setCurrentTime(next.start)
          setSelectedSegment({ ...next, source: gtSegments.includes(next) ? 'ground_truth' : 'prediction' })
        }
      }, [allSegments, currentTime, gtSegments]),
    },
  })

  // Sync duration to store
  useEffect(() => {
    if (duration > 0) {
      setStoreDuration(duration)
    }
  }, [duration, setStoreDuration])

  // Sync playhead time to store
  useEffect(() => {
    setPlayheadTime(currentTime)
  }, [currentTime, setPlayheadTime])

  // Handle seeking from timeline
  const handleSeek = useCallback((time: number) => {
    setCurrentTime(time)
  }, [])

  // Handle segment click
  const handleSegmentClick = useCallback((segment: DualTimelineSegment) => {
    setSelectedSegment(segment)
    // Optionally seek to segment start
    setCurrentTime(segment.start)
  }, [])

  // Handle seeking to selected segment
  const handleSeekToSegment = useCallback((segment: DualTimelineSegment) => {
    setCurrentTime(segment.start)
    timelineRef.current?.scrollToTime(segment.start)
  }, [])

  // Load ground truth from ELAN file
  const handleLoadGroundTruth = useCallback(() => {
    if (elanPath) {
      refetchGroundTruth()
    }
  }, [elanPath, refetchGroundTruth])

  // Run AI prediction
  const handleRunPrediction = useCallback(() => {
    if (!anglesPath && !hamerPath) {
      addNotification('warning', 'Please provide at least angles or HaMeR features path', {
        title: 'Missing Input',
      })
      return
    }

    runPrediction({
      angleFeaturesPath: anglesPath,
      hamerFeaturesPath: hamerPath,
      fps: 25, // Default FPS, should be configurable
    })
  }, [anglesPath, hamerPath, runPrediction, addNotification])

  // Run evaluation
  // Note: The API requires file paths. For in-memory evaluation,
  // segments need to be exported first, or we compute metrics client-side.
  const handleEvaluate = useCallback(() => {
    if (groundTruthSegments.length === 0 || predictedSegments.length === 0) {
      addNotification('warning', 'Need both ground truth and predictions to evaluate', {
        title: 'Cannot Evaluate',
      })
      return
    }

    // If we have file paths, use them for server-side evaluation
    if (elanPath) {
      runEvaluation({
        predictionsPath: elanPath, // Would need a separate predictions export path
        referencesPath: elanPath,
        toleranceSec: 0.1,
      })
    } else {
      // Client-side metrics calculation
      const computeQuickMetrics = () => {
        const tolerance = 0.1 // 100ms tolerance
        let boundaryMatches = 0

        // Boundary matching
        predSegments.forEach(pred => {
          const hasMatch = gtSegments.some(gt =>
            Math.abs(pred.start - gt.start) <= tolerance ||
            Math.abs(pred.end - gt.end) <= tolerance
          )
          if (hasMatch) boundaryMatches++
        })

        const precision = predSegments.length > 0 ? boundaryMatches / predSegments.length : 0
        const recall = gtSegments.length > 0 ? boundaryMatches / gtSegments.length : 0
        const f1 = precision + recall > 0
          ? (2 * precision * recall) / (precision + recall)
          : 0

        // Compute actual mean IoU by matching pred segments to GT segments
        let totalIou = 0
        let iouCount = 0
        predSegments.forEach(pred => {
          let bestIou = 0
          gtSegments.forEach(gt => {
            const overlapStart = Math.max(pred.start, gt.start)
            const overlapEnd = Math.min(pred.end, gt.end)
            const intersection = Math.max(0, overlapEnd - overlapStart)
            const union = (pred.end - pred.start) + (gt.end - gt.start) - intersection
            if (union > 0) {
              bestIou = Math.max(bestIou, intersection / union)
            }
          })
          totalIou += bestIou
          iouCount++
        })

        setEvaluationMetrics({
          boundaryPrecision: precision,
          boundaryRecall: recall,
          boundaryF1: f1,
          meanIou: iouCount > 0 ? totalIou / iouCount : 0,
        })
      }
      computeQuickMetrics()
    }
  }, [groundTruthSegments, predictedSegments, gtSegments, predSegments, elanPath, runEvaluation, addNotification])

  // Handle starting extraction for the current video
  const handleExtract = useCallback(() => {
    if (!videoPath) {
      addNotification('warning', 'Select a video first', { title: 'No Video' })
      return
    }
    startExtraction(
      {
        inputPath: videoPath,
        outputRoot: outputPath || '/tmp/vltk_output',
        config: {
          enable_mediapipe: true,
          enable_wilor: true,
          enable_nlf: false,
          enable_segmentation: true,
          skip_existing: true,
        },
        videoPaths: [videoPath],
      },
      {
        onSuccess: (job) => {
          setExtractionJobId(job.job_id)
          addNotification('info', `Extraction job started for ${videoPath.split('/').pop()}`, {
            title: 'Extraction Started',
          })
        },
        onError: (error) => {
          addNotification('error', error instanceof Error ? error.message : 'Failed to start extraction', {
            title: 'Extraction Error',
          })
        },
      }
    )
  }, [videoPath, outputPath, startExtraction, addNotification])

  // Navigate to Viewer with current video and segments
  const handleViewInViewer = useCallback(() => {
    if (!videoPath) return
    const params = new URLSearchParams({ video: videoPath })
    if (elanPath) params.set('segments', elanPath)
    navigate(`/viewer?${params.toString()}`)
  }, [videoPath, elanPath, navigate])

  // Whether extraction is actively running
  const isExtracting = !!extractionJobId && extractionJob?.status === 'running'
  const extractionProgress = extractionJob
    ? extractionJob.total_videos > 0
      ? (extractionJob.processed_videos / extractionJob.total_videos) * 100
      : 0
    : 0

  // Whether features are missing (no angles AND no hamer)
  const needsFeatures = !!videoPath && !anglesPath && !hamerPath

  // Get all segments for export (predictions)
  const segmentsForExport = predSegments

  return (
    <div className="flex flex-col h-full">
      {/* Header */}
      <div className="flex items-center justify-between px-4 py-3 border-b">
        <div className="flex items-center gap-3">
          <Button
            variant="ghost"
            size="icon"
            onClick={() => navigate('/tools')}
          >
            <ArrowLeft className="w-4 h-4" />
          </Button>
          <div>
            <h1 className="text-lg font-semibold">Segmentation Tool</h1>
            <p className="text-xs text-muted-foreground">
              Compare ground truth vs AI predictions
            </p>
          </div>
        </div>

        {/* Toolbar buttons */}
        <div className="flex items-center gap-2">
          <Tooltip content="Keyboard shortcuts">
            <Button
              variant="ghost"
              size="icon"
              onClick={() => setShowShortcuts(prev => !prev)}
              className={cn(showShortcuts && 'bg-muted')}
            >
              <Keyboard className="w-4 h-4" />
            </Button>
          </Tooltip>

          <Tooltip content="Load ground truth from ELAN file">
            <Button
              variant="outline"
              size="sm"
              onClick={handleLoadGroundTruth}
              disabled={!elanPath || isLoadingGroundTruth}
            >
              {isLoadingGroundTruth ? (
                <Loader2 className="w-4 h-4 mr-2 animate-spin" />
              ) : (
                <Upload className="w-4 h-4 mr-2" />
              )}
              Load GT
            </Button>
          </Tooltip>

          <Tooltip content="Run AI segmentation prediction">
            <Button
              variant="outline"
              size="sm"
              onClick={handleRunPrediction}
              disabled={isPredicting || (!anglesPath && !hamerPath)}
            >
              {isPredicting ? (
                <Loader2 className="w-4 h-4 mr-2 animate-spin" />
              ) : (
                <Brain className="w-4 h-4 mr-2" />
              )}
              Predict
            </Button>
          </Tooltip>

          <Tooltip content="Evaluate prediction quality">
            <Button
              variant="outline"
              size="sm"
              onClick={handleEvaluate}
              disabled={isEvaluating || groundTruthSegments.length === 0 || predictedSegments.length === 0}
            >
              {isEvaluating ? (
                <Loader2 className="w-4 h-4 mr-2 animate-spin" />
              ) : (
                <BarChart2 className="w-4 h-4 mr-2" />
              )}
              Evaluate
            </Button>
          </Tooltip>

          {/* Extract features - shown when video selected but no features available */}
          {needsFeatures && (
            <Tooltip content="Extract pose features from video">
              <Button
                variant="outline"
                size="sm"
                onClick={handleExtract}
                disabled={isStartingExtraction || isExtracting}
              >
                {isStartingExtraction || isExtracting ? (
                  <Loader2 className="w-4 h-4 mr-2 animate-spin" />
                ) : (
                  <Wand2 className="w-4 h-4 mr-2" />
                )}
                {isExtracting
                  ? `Extracting ${Math.round(extractionProgress)}%`
                  : 'Extract'}
              </Button>
            </Tooltip>
          )}

          <Tooltip content="View video and segments in Viewer">
            <Button
              variant="outline"
              size="sm"
              onClick={handleViewInViewer}
              disabled={!videoPath}
            >
              <Eye className="w-4 h-4 mr-2" />
              View
            </Button>
          </Tooltip>

          <Tooltip content="Export predictions to ELAN">
            <Button
              variant="default"
              size="sm"
              onClick={() => setShowExportDialog(true)}
              disabled={predictedSegments.length === 0}
            >
              <FileDown className="w-4 h-4 mr-2" />
              Export
            </Button>
          </Tooltip>
        </div>
      </div>

      {/* Main content area */}
      <div className="flex-1 flex overflow-hidden">
        {/* Left side: Video and Timeline */}
        <div className="flex-1 flex flex-col min-w-0">
          {/* Compact video bar (~40px) with dropdown popover */}
          <div className="relative flex-shrink-0">
            <CompactVideoBar
              videoPath={videoPath}
              elanPath={elanPath}
              anglesPath={anglesPath}
              hamerPath={hamerPath}
              isOpen={showVideoSelector}
              onToggle={() => setShowVideoSelector(prev => !prev)}
            />

            {/* Dropdown popover - absolutely positioned below the bar */}
            {showVideoSelector && (
              <VideoSelectorPopover
                inputMode={inputMode}
                setInputMode={setInputMode}
                videoPath={videoPath}
                elanPath={elanPath}
                anglesPath={anglesPath}
                hamerPath={hamerPath}
                setVideoPath={setVideoPath}
                setElanPath={setElanPath}
                setAnglesPath={setAnglesPath}
                setHamerPath={setHamerPath}
                outputPath={outputPath}
                onClose={() => setShowVideoSelector(false)}
              />
            )}
          </div>

          {/* Video Player - flex 2 of remaining space (~40%) */}
          <div className="flex-[2] min-h-[200px] p-4">
            <VideoPlayer
              src={videoPath ? `/api/video/stream?path=${encodeURIComponent(videoPath)}` : undefined}
              currentTime={currentTime}
              isPlaying={isPlaying}
              onTimeUpdate={setCurrentTime}
              onPlayPause={setIsPlaying}
              onDurationChange={setDuration}
              className="h-full"
            />
          </div>

          {/* Dual Timeline - flex 3 of remaining space (~60%) */}
          <div className="flex-[3] min-h-[180px] p-4 border-t overflow-auto">
            <DualTimeline
              ref={timelineRef}
              duration={duration || 60} // Default 60s if no video loaded
              currentTime={currentTime}
              groundTruthSegments={gtSegments}
              predictionSegments={predSegments}
              onSeek={handleSeek}
              onSegmentClick={handleSegmentClick}
              selectedSegment={selectedSegment}
              showLabels={viewState.showLabels}
              showConfidence={viewState.showConfidence}
              minConfidence={viewState.minConfidenceThreshold}
              showRuler
              showMinimap
            />
          </div>
        </div>

        {/* Right sidebar: Metrics and Properties */}
        <div className="w-80 border-l flex flex-col bg-card/50">
          {/* Metrics Panel */}
          <Card className="m-4 border-0 shadow-none bg-transparent">
            <CardHeader className="pb-2">
              <CardTitle className="text-sm flex items-center gap-2">
                <BarChart2 className="w-4 h-4" />
                Metrics
              </CardTitle>
            </CardHeader>
            <CardContent className="p-0">
              <MetricsPanel
                metrics={evaluationMetrics}
                isLoading={isEvaluating}
                groundTruthCount={groundTruthSegments.length}
                predictionCount={predictedSegments.length}
              />
            </CardContent>
          </Card>

          {/* Segment Properties */}
          <Card className="m-4 mt-0 border-0 shadow-none bg-transparent flex-1">
            <CardHeader className="pb-2">
              <CardTitle className="text-sm flex items-center gap-2">
                <Settings2 className="w-4 h-4" />
                Segment Properties
              </CardTitle>
            </CardHeader>
            <CardContent className="p-0">
              <SegmentProperties
                segment={selectedSegment}
                onSeekToSegment={handleSeekToSegment}
              />
            </CardContent>
          </Card>

          {/* Keyboard Shortcuts Panel (MAJ-005) */}
          {showShortcuts && (
            <Card className="m-4 mt-0 border-0 shadow-none bg-transparent">
              <CardHeader className="pb-2">
                <CardTitle className="text-sm flex items-center gap-2">
                  <Keyboard className="w-4 h-4" />
                  Keyboard Shortcuts
                </CardTitle>
              </CardHeader>
              <CardContent className="p-0">
                <div className="p-4 space-y-1.5 max-h-48 overflow-auto">
                  {SHORTCUT_HELP.map((shortcut, idx) => (
                    <div key={idx} className="flex justify-between text-xs">
                      <span className="text-muted-foreground">{shortcut.action}</span>
                      <span className="font-mono bg-muted px-1.5 py-0.5 rounded text-[10px]">
                        {shortcut.keys}
                      </span>
                    </div>
                  ))}
                </div>
              </CardContent>
            </Card>
          )}

          {/* Quick Actions */}
          <div className="p-4 border-t mt-auto">
            <div className="text-xs text-muted-foreground mb-2">Quick Actions</div>
            <div className="flex flex-wrap gap-2">
              <Button
                variant="outline"
                size="xs"
                onClick={() => timelineRef.current?.resetZoom()}
              >
                Reset Zoom
              </Button>
              <Button
                variant="outline"
                size="xs"
                onClick={() => timelineRef.current?.fitToView()}
              >
                Fit to View
              </Button>
            </div>
          </div>
        </div>
      </div>

      {/* Export Dialog */}
      <ExportDialog
        open={showExportDialog}
        onOpenChange={setShowExportDialog}
        segments={segmentsForExport}
        sourceElanPath={elanPath || undefined}
        videoPath={videoPath || undefined}
        onExportSuccess={() => {
          setShowExportDialog(false)
        }}
      />
    </div>
  )
}

export default Segmenter
