import { useQuery } from '@tanstack/react-query'
import * as api from '@/api'

export function useFileSources() {
  return useQuery({
    queryKey: ['corpus', 'file-sources'],
    queryFn: () => api.getFileSources(),
    staleTime: 300_000,
  })
}

export function useCompareAnnotations(fileStem: string | null, toleranceMs: number = 100) {
  return useQuery({
    queryKey: ['evaluation', 'compare', fileStem, toleranceMs],
    queryFn: () => api.compareAnnotations(fileStem!, toleranceMs),
    enabled: !!fileStem,
    staleTime: 300_000,
  })
}

export function useBatchCompare(toleranceMs: number = 100) {
  return useQuery({
    queryKey: ['evaluation', 'batch-compare', toleranceMs],
    queryFn: () => api.batchCompare(toleranceMs),
    staleTime: 300_000,
  })
}

export function useSpottingAccuracy(fileStem: string | null, rankThreshold: number = 5) {
  return useQuery({
    queryKey: ['evaluation', 'spotting', fileStem, rankThreshold],
    queryFn: () => api.spottingAccuracy(fileStem!, rankThreshold),
    enabled: !!fileStem,
    staleTime: 300_000,
  })
}
