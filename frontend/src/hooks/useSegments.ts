import { useQuery, useMutation } from '@tanstack/react-query'
import * as api from '@/api'
import type { Segment } from '@/types'

export function useSegments(path: string, enabled = true) {
  return useQuery({
    queryKey: ['segments', path],
    queryFn: () => api.loadSegments(path),
    enabled: enabled && !!path,
  })
}

export function useDetectSegments() {
  return useMutation({
    mutationFn: ({
      angleFeaturesPath,
      hamerFeaturesPath,
      fps,
      minSegmentDuration,
      modelPath,
    }: {
      angleFeaturesPath: string
      hamerFeaturesPath: string
      fps?: number
      minSegmentDuration?: number
      modelPath?: string
    }) =>
      api.detectSegments(
        angleFeaturesPath,
        hamerFeaturesPath,
        fps,
        minSegmentDuration,
        modelPath
      ),
  })
}

export function useEvaluateSegments() {
  return useMutation({
    mutationFn: ({
      predictionsPath,
      referencesPath,
      toleranceSec,
    }: {
      predictionsPath: string
      referencesPath: string
      toleranceSec?: number
    }) => api.evaluateSegments(predictionsPath, referencesPath, toleranceSec),
  })
}

export function useExportSegments() {
  return useMutation({
    mutationFn: ({
      segments,
      outputPath,
      videoPath,
    }: {
      segments: Segment[]
      outputPath: string
      videoPath?: string
    }) => api.exportSegments(segments, outputPath, videoPath),
  })
}
