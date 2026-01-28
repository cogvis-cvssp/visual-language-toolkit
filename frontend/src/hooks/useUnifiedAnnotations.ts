import { useQuery } from '@tanstack/react-query'
import * as api from '@/api'

/**
 * Hook to list all datasets with unified annotations.
 */
export function useAnnotationDatasets(enabled = true) {
  return useQuery({
    queryKey: ['unified-annotations', 'datasets'],
    queryFn: api.listAnnotationDatasets,
    enabled,
    staleTime: 5 * 60 * 1000, // Cache for 5 minutes
  })
}

/**
 * Hook to list samples from a dataset's unified annotations.
 */
export function useAnnotationSamples(
  dataset: string,
  options?: {
    split?: string
    limit?: number
    offset?: number
    enabled?: boolean
  }
) {
  const { split, limit = 100, offset = 0, enabled = true } = options || {}

  return useQuery({
    queryKey: ['unified-annotations', 'samples', dataset, split, limit, offset],
    queryFn: () => api.listAnnotationSamples(dataset, split, limit, offset),
    enabled: enabled && !!dataset,
    staleTime: 2 * 60 * 1000, // Cache for 2 minutes
  })
}

/**
 * Hook to get a full annotation for a specific sample.
 */
export function useAnnotationSample(
  dataset: string,
  sampleId: string,
  enabled = true
) {
  return useQuery({
    queryKey: ['unified-annotations', 'sample', dataset, sampleId],
    queryFn: () => api.getAnnotationSample(dataset, sampleId),
    enabled: enabled && !!dataset && !!sampleId,
    staleTime: 5 * 60 * 1000,
  })
}

/**
 * Hook to get just the segments for a sample (lightweight for Timeline).
 */
export function useAnnotationSegments(
  dataset: string,
  sampleId: string,
  options?: {
    tier?: string
    enabled?: boolean
  }
) {
  const { tier, enabled = true } = options || {}

  return useQuery({
    queryKey: ['unified-annotations', 'segments', dataset, sampleId, tier],
    queryFn: () => api.getSampleSegments(dataset, sampleId, tier),
    enabled: enabled && !!dataset && !!sampleId,
    staleTime: 5 * 60 * 1000,
  })
}
