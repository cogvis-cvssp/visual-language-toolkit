import { useCallback, useRef, useState } from 'react'
import { useQuery } from '@tanstack/react-query'
import * as api from '@/api'

// ============================================================================
// Types
// ============================================================================

export type AutoSegmentStatus =
  | 'idle'
  | 'checking'
  | 'extracting'
  | 'segmenting'
  | 'done'
  | 'error'

export interface AutoSegmentProgress {
  step: number
  total: number
  message: string
}

interface UseAutoSegmentOptions {
  videoPath: string
  featureRoot?: string
  onComplete?: (segments: api.DetectedFeatures) => void
}

// ============================================================================
// Hook
// ============================================================================

export function useAutoSegment({ videoPath, featureRoot, onComplete }: UseAutoSegmentOptions) {
  const [status, setStatus] = useState<AutoSegmentStatus>('idle')
  const [progress, setProgress] = useState<AutoSegmentProgress>({ step: 0, total: 3, message: '' })
  const [error, setError] = useState<string | null>(null)
  const [extractionJobId, setExtractionJobId] = useState<string | null>(null)
  const cancelledRef = useRef(false)

  // Poll extraction job when active
  const { data: extractionJob } = useQuery({
    queryKey: ['extraction-job-autoseg', extractionJobId],
    queryFn: () => api.getExtractionStatus(extractionJobId!),
    enabled: !!extractionJobId && status === 'extracting',
    refetchInterval: 1500,
    staleTime: 500,
  })

  // When extraction completes, move to segmentation
  const runSegmentation = useCallback(async () => {
    if (cancelledRef.current) return

    setStatus('segmenting')
    setProgress({ step: 3, total: 3, message: 'Running AI segmentation...' })

    try {
      // Detect features again to get the paths
      const detected = await api.detectFeatures([videoPath], featureRoot)
      const feat = detected.features?.[0]
      if (!feat) {
        throw new Error('No features found after extraction')
      }

      if (!feat.angles || !feat.hamer) {
        throw new Error('Missing angle or hamer features for segmentation')
      }

      await api.detectSegments(feat.angles, feat.hamer)

      if (cancelledRef.current) return

      setStatus('done')
      setProgress({ step: 3, total: 3, message: 'Segmentation complete' })
      onComplete?.(feat)
    } catch (err) {
      if (cancelledRef.current) return
      const msg = err instanceof Error ? err.message : 'Segmentation failed'
      setError(msg)
      setStatus('error')
      setProgress(p => ({ ...p, message: msg }))
    }
  }, [videoPath, featureRoot, onComplete])

  // Watch extraction job for completion
  if (extractionJob && status === 'extracting') {
    if (extractionJob.status === 'completed') {
      setExtractionJobId(null)
      runSegmentation()
    } else if (extractionJob.status === 'failed' || extractionJob.status === 'cancelled') {
      setExtractionJobId(null)
      const failMsg = extractionJob.failed?.[0]?.error || 'Extraction failed'
      setError(failMsg)
      setStatus('error')
    } else {
      // Update progress from job
      const total = extractionJob.total_videos || 1
      const processed = extractionJob.processed_videos || 0
      const pct = total > 0 ? (processed / total) * 100 : 0
      setProgress({
        step: 2,
        total: 3,
        message: `Extracting features... ${Math.round(pct)}% (${extractionJob.current_stage || 'starting'})`,
      })
    }
  }

  const autoSegment = useCallback(async () => {
    cancelledRef.current = false
    setError(null)
    setStatus('checking')
    setProgress({ step: 1, total: 3, message: 'Checking existing features...' })

    try {
      // Step 1: Check if features already exist
      const detected = await api.detectFeatures([videoPath], featureRoot)
      const feat = detected.features?.[0]

      if (cancelledRef.current) return

      const hasRequiredFeatures = feat?.angles && feat?.hamer

      if (hasRequiredFeatures) {
        // Skip straight to segmentation
        await runSegmentation()
        return
      }

      // Step 2: Need to extract features first
      setStatus('extracting')
      setProgress({ step: 2, total: 3, message: 'Starting feature extraction...' })

      const videoDir = videoPath.substring(0, videoPath.lastIndexOf('/'))
      const job = await api.startExtraction(
        videoDir,
        videoDir,
        {
          enable_mediapipe: true,
          enable_wilor: true,
          enable_segmentation: false, // We'll run segmentation separately
        },
        false,
        [videoPath],
      )

      if (cancelledRef.current) return

      setExtractionJobId(job.job_id)
    } catch (err) {
      if (cancelledRef.current) return
      const msg = err instanceof Error ? err.message : 'Auto-segment failed'
      setError(msg)
      setStatus('error')
      setProgress(p => ({ ...p, message: msg }))
    }
  }, [videoPath, featureRoot, runSegmentation])

  const cancel = useCallback(() => {
    cancelledRef.current = true
    if (extractionJobId) {
      api.cancelExtraction(extractionJobId).catch(() => {})
      setExtractionJobId(null)
    }
    setStatus('idle')
    setProgress({ step: 0, total: 3, message: '' })
    setError(null)
  }, [extractionJobId])

  const reset = useCallback(() => {
    cancelledRef.current = false
    setStatus('idle')
    setProgress({ step: 0, total: 3, message: '' })
    setError(null)
    setExtractionJobId(null)
  }, [])

  return {
    autoSegment,
    status,
    progress,
    error,
    cancel,
    reset,
    extractionJobId,
  }
}
