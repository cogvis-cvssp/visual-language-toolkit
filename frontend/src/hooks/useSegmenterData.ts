import { useState, useEffect, useMemo, useRef, useCallback } from 'react'
import {
  useSegmenterStore,
  useGroundTruthSegments,
  usePredictedSegments,
  useSegmenterViewState,
} from '@/stores'
import { useAppStore } from '@/stores/appStore'
import {
  useGroundTruthSegments as useGroundTruthSegmentsApi,
  usePredictSegments,
  useSegmentEvaluation,
  type SegmentationMetrics,
} from '@/hooks/useSegmenterApi'
import { useStartExtraction, useExtractionStatus } from '@/hooks/useVideoDiscovery'
import { type DualTimelineHandle, type DualTimelineSegment } from '@/components/segmenter'
import type { Segment } from '@/types'

type SegmenterInputMode = 'manual' | 'workspace'

/** Calculate boundary metrics client-side when no server-side evaluation is available */
function computeClientMetrics(predictions: Segment[], groundTruth: Segment[], tolerance = 0.1) {
  let boundaryMatches = 0
  predictions.forEach(pred => {
    if (groundTruth.some(gt => Math.abs(pred.start - gt.start) <= tolerance || Math.abs(pred.end - gt.end) <= tolerance))
      boundaryMatches++
  })
  const precision = predictions.length > 0 ? boundaryMatches / predictions.length : 0
  const recall = groundTruth.length > 0 ? boundaryMatches / groundTruth.length : 0
  const f1 = precision + recall > 0 ? (2 * precision * recall) / (precision + recall) : 0
  let totalIou = 0
  predictions.forEach(pred => {
    let bestIou = 0
    groundTruth.forEach(gt => {
      const intersection = Math.max(0, Math.min(pred.end, gt.end) - Math.max(pred.start, gt.start))
      const union = (pred.end - pred.start) + (gt.end - gt.start) - intersection
      if (union > 0) bestIou = Math.max(bestIou, intersection / union)
    })
    totalIou += bestIou
  })
  return {
    boundaryPrecision: precision, boundaryRecall: recall, boundaryF1: f1,
    meanIou: predictions.length > 0 ? totalIou / predictions.length : 0,
  }
}

export function useSegmenterData() {
  const addNotification = useAppStore((s) => s.addNotification)
  const outputPath = useAppStore((s) => s.outputPath)

  const timelineRef = useRef<DualTimelineHandle>(null)
  const [segVideoPath, setSegVideoPath] = useState<string>('')
  const [segElanPath, setSegElanPath] = useState<string>('')
  const [segAnglesPath, setSegAnglesPath] = useState<string>('')
  const [segHamerPath, setSegHamerPath] = useState<string>('')
  const [showExportDialog, setShowExportDialog] = useState(false)
  const [segSelectedSegment, setSegSelectedSegment] = useState<DualTimelineSegment | null>(null)
  const [evaluationMetrics, setEvaluationMetrics] = useState<SegmentationMetrics | null>(null)
  const [segInputMode, setSegInputMode] = useState<SegmenterInputMode>('workspace')
  const [showVideoSelector, setShowVideoSelector] = useState(false)
  const [selectedGTTiers, setSelectedGTTiers] = useState<string[]>([])
  const [availableTiers, setAvailableTiers] = useState<Array<{ name: string; count: number }>>([])

  // Segment mode playback
  const [segCurrentTime, setSegCurrentTime] = useState(0)
  const [segDuration, setSegDuration] = useState(0)
  const [segIsPlaying, setSegIsPlaying] = useState(false)

  // Segmenter store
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
  } = useGroundTruthSegmentsApi(segElanPath, {
    enabled: !!segElanPath,
    onSuccess: (data) => {
      setGroundTruthSegments(data.segments)
      const tierCounts = new Map<string, number>()
      data.segments.forEach((s) => {
        tierCounts.set(s.tier, (tierCounts.get(s.tier) || 0) + 1)
      })
      const tierInfo = Array.from(tierCounts.entries()).map(([name, count]) => ({ name, count }))
      setAvailableTiers(tierInfo)
      setSelectedGTTiers(tierInfo.map((t) => t.name))
    },
  })

  const { mutate: runPrediction, isPending: isPredicting } = usePredictSegments({
    onSuccess: (data) => setPredictedSegments(data.segments),
  })

  const { mutate: runEvaluation, isPending: isEvaluating } = useSegmentEvaluation({
    onSuccess: (metrics) => {
      setEvaluationMetrics({
        boundaryPrecision: metrics.boundaryPrecision,
        boundaryRecall: metrics.boundaryRecall,
        boundaryF1: metrics.boundaryF1,
        meanIou: metrics.meanIou,
      })
    },
  })

  // Extraction
  const [extractionJobId, setExtractionJobId] = useState<string | null>(null)
  const { mutate: startExtraction, isPending: isStartingExtraction } = useStartExtraction()
  const { data: extractionJob } = useExtractionStatus(extractionJobId || '', !!extractionJobId)

  useEffect(() => {
    if (extractionJob?.status === 'completed' && extractionJobId) {
      setExtractionJobId(null)
      addNotification('success', 'Feature extraction completed.', { title: 'Extraction Complete' })
    } else if (extractionJob?.status === 'failed' && extractionJobId) {
      setExtractionJobId(null)
      const failedMsg = extractionJob.failed?.length ? extractionJob.failed[0].error : 'Extraction failed'
      addNotification('error', failedMsg, { title: 'Extraction Failed' })
    }
  }, [extractionJob?.status, extractionJobId, addNotification])

  // Derived data
  const gtSegments: Segment[] = groundTruthSegments.map(s => ({
    start: s.start, end: s.end, label: s.label, tier: s.tier, confidence: s.confidence,
  }))
  const predSegments: Segment[] = predictedSegments.map(s => ({
    start: s.start, end: s.end, label: s.label, tier: s.tier, confidence: s.confidence,
  }))

  const filteredGTSegments = useMemo(() => {
    if (selectedGTTiers.length === 0 || selectedGTTiers.length === availableTiers.length) return gtSegments
    return gtSegments.filter((s) => selectedGTTiers.includes(s.tier))
  }, [gtSegments, selectedGTTiers, availableTiers.length])

  const allSegmenterSegments = [...filteredGTSegments, ...predSegments].sort((a, b) => a.start - b.start)

  const needsFeatures = !!segVideoPath && !segAnglesPath && !segHamerPath
  const isExtracting = !!extractionJobId && extractionJob?.status === 'running'
  const extractionProgress = extractionJob
    ? extractionJob.total_videos > 0 ? (extractionJob.processed_videos / extractionJob.total_videos) * 100 : 0
    : 0

  // Handlers
  const handleLoadGroundTruth = useCallback(() => {
    if (segElanPath) refetchGroundTruth()
  }, [segElanPath, refetchGroundTruth])

  const handleRunPrediction = useCallback(() => {
    if (!segAnglesPath && !segHamerPath) {
      addNotification('warning', 'Please provide at least angles or HaMeR features path', { title: 'Missing Input' })
      return
    }
    runPrediction({ angleFeaturesPath: segAnglesPath, hamerFeaturesPath: segHamerPath, fps: 25 })
  }, [segAnglesPath, segHamerPath, runPrediction, addNotification])

  const handleEvaluate = useCallback(() => {
    if (filteredGTSegments.length === 0 || predictedSegments.length === 0) {
      addNotification('warning', 'Need both ground truth and predictions to evaluate', { title: 'Cannot Evaluate' })
      return
    }
    if (segElanPath) {
      runEvaluation({ predictionsPath: segElanPath, referencesPath: segElanPath, toleranceSec: 0.1 })
    } else {
      setEvaluationMetrics(computeClientMetrics(predSegments, filteredGTSegments))
    }
  }, [filteredGTSegments, predictedSegments, predSegments, segElanPath, runEvaluation, addNotification])

  const handleSegExtract = useCallback(() => {
    if (!segVideoPath) { addNotification('warning', 'Select a video first', { title: 'No Video' }); return }
    startExtraction(
      {
        inputPath: segVideoPath, outputRoot: outputPath || '/tmp/vltk_output',
        config: { enable_mediapipe: true, enable_wilor: true, enable_nlf: false, enable_segmentation: true, skip_existing: true },
        videoPaths: [segVideoPath],
      },
      {
        onSuccess: (job) => { setExtractionJobId(job.job_id); addNotification('info', `Extraction started for ${segVideoPath.split('/').pop()}`, { title: 'Extraction Started' }) },
        onError: (error) => addNotification('error', error instanceof Error ? error.message : 'Failed', { title: 'Extraction Error' }),
      }
    )
  }, [segVideoPath, outputPath, startExtraction, addNotification])

  const handleSegSeek = useCallback((time: number) => setSegCurrentTime(time), [])
  const handleSegSegmentClick = useCallback((segment: DualTimelineSegment) => {
    setSegSelectedSegment(segment)
    setSegCurrentTime(segment.start)
  }, [])
  const handleSegSeekToSegment = useCallback((segment: DualTimelineSegment) => {
    setSegCurrentTime(segment.start)
    timelineRef.current?.scrollToTime(segment.start)
  }, [])

  return {
    timelineRef,
    // Paths
    segVideoPath, setSegVideoPath,
    segElanPath, setSegElanPath,
    segAnglesPath, setSegAnglesPath,
    segHamerPath, setSegHamerPath,
    // UI state
    showExportDialog, setShowExportDialog,
    segSelectedSegment, setSegSelectedSegment,
    segInputMode, setSegInputMode,
    showVideoSelector, setShowVideoSelector,
    selectedGTTiers, setSelectedGTTiers,
    availableTiers,
    // Playback
    segCurrentTime, setSegCurrentTime,
    segDuration, setSegDuration,
    segIsPlaying, setSegIsPlaying,
    // Store data
    groundTruthSegments, predictedSegments, viewState,
    setStoreDuration, setPlayheadTime,
    // Derived
    gtSegments, predSegments, filteredGTSegments, allSegmenterSegments,
    evaluationMetrics,
    needsFeatures, isExtracting, extractionProgress,
    // Loading states
    isLoadingGroundTruth, isPredicting, isEvaluating,
    isStartingExtraction,
    // Handlers
    handleLoadGroundTruth, handleRunPrediction, handleEvaluate, handleSegExtract,
    handleSegSeek, handleSegSegmentClick, handleSegSeekToSegment,
    // Misc
    outputPath,
  }
}

export type { SegmenterInputMode }
