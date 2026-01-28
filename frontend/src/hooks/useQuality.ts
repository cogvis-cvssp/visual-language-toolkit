import { useQuery, useMutation } from '@tanstack/react-query'
import * as api from '@/api'

// Types (re-exported from api for convenience)
export type {
  QualityMetrics,
  QualityMetricsResponse,
  ApiHealthResponse,
} from '@/api'

// Extended types for UI
export interface VideoQualityMetrics {
  video_id: string
  video_path?: string
  total_frames: number
  hand_detection_rate: number
  body_detection_rate: number
  face_detection_rate: number
  mean_hand_confidence: number
  mean_body_confidence: number
  problem_frames: ProblemFrame[]
  has_left_hand: boolean
  has_right_hand: boolean
}

export interface ProblemFrame {
  frame: number
  time: number
  issues: string[]
  confidence?: number
}

export interface DatasetQualityResponse {
  dataset: string
  total_videos: number
  total_frames: number
  overall_hand_detection_rate: number
  overall_body_detection_rate: number
  overall_face_detection_rate: number
  mean_confidence: number
  videos_with_issues: number
  per_video_metrics: VideoQualityMetrics[]
}

export interface QualityBreakdown {
  category: string
  count: number
  percentage: number
}

// Hooks

// Quality metrics for video paths
export function useQualityMetrics(videoPaths: string[], enabled = true) {
  return useQuery({
    queryKey: ['quality-metrics', videoPaths],
    queryFn: () => api.getQualityMetrics(videoPaths),
    enabled: enabled && videoPaths.length > 0,
  })
}

export function useQualityMetricsMutation() {
  return useMutation({
    mutationFn: (videoPaths: string[]) => api.getQualityMetrics(videoPaths),
  })
}

// API health check
export function useApiHealth(enabled = true) {
  return useQuery({
    queryKey: ['api-health'],
    queryFn: () => api.checkApiHealth(),
    enabled,
    refetchInterval: 30000, // Refetch every 30 seconds
    staleTime: 10000, // Consider data stale after 10 seconds
  })
}

export function useApiHealthMutation() {
  return useMutation({
    mutationFn: () => api.checkApiHealth(),
  })
}

// Legacy hooks for backward compatibility
export function useDatasetQuality(dataset: string | null, limit: number = 50) {
  return useQuery({
    queryKey: ['dataset-quality', dataset, limit],
    queryFn: async () => {
      // This would need a separate API endpoint for dataset-level quality
      // For now, return a placeholder that can be implemented later
      const response = await fetch('/api/analysis/quality', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ dataset, limit }),
      })
      if (!response.ok) throw new Error('Failed to fetch dataset quality')
      return response.json() as Promise<DatasetQualityResponse>
    },
    enabled: !!dataset,
  })
}

export function useDatasetQualityMutation() {
  return useMutation({
    mutationFn: async ({ dataset, limit }: { dataset: string; limit?: number }) => {
      const response = await fetch('/api/analysis/quality', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ dataset, limit: limit ?? 50 }),
      })
      if (!response.ok) throw new Error('Failed to fetch dataset quality')
      return response.json() as Promise<DatasetQualityResponse>
    },
  })
}

export function useVideoQuality(videoPath: string | null) {
  return useQuery({
    queryKey: ['video-quality', videoPath],
    queryFn: () => api.getQualityMetrics([videoPath!]).then((res) => res.metrics[0]),
    enabled: !!videoPath,
  })
}

export function useVideoQualityMutation() {
  return useMutation({
    mutationFn: (videoPath: string) =>
      api.getQualityMetrics([videoPath]).then((res) => res.metrics[0]),
  })
}

export function useProblemFrames(
  dataset: string | null,
  threshold: number = 0.5,
  limit: number = 100
) {
  return useQuery({
    queryKey: ['problem-frames', dataset, threshold, limit],
    queryFn: async () => {
      const response = await fetch('/api/analysis/quality/problems', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ dataset, threshold, limit }),
      })
      if (!response.ok) throw new Error('Failed to fetch problem frames')
      return response.json() as Promise<{ frames: ProblemFrame[]; total: number }>
    },
    enabled: !!dataset,
  })
}

export function useProblemFramesMutation() {
  return useMutation({
    mutationFn: async ({
      dataset,
      threshold,
      limit,
    }: {
      dataset: string
      threshold?: number
      limit?: number
    }) => {
      const response = await fetch('/api/analysis/quality/problems', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ dataset, threshold: threshold ?? 0.5, limit: limit ?? 100 }),
      })
      if (!response.ok) throw new Error('Failed to fetch problem frames')
      return response.json() as Promise<{ frames: ProblemFrame[]; total: number }>
    },
  })
}
