import { useQuery, useMutation, useQueryClient } from '@tanstack/react-query'
import * as api from '@/api'
import type { ExtractionConfig } from '@/types'

export function useVideoDiscovery(rootPath: string, enabled = true) {
  return useQuery({
    queryKey: ['videos', rootPath],
    queryFn: () => api.discoverVideos(rootPath),
    enabled: enabled && !!rootPath,
  })
}

export function useVideoInfo(path: string, enabled = true) {
  return useQuery({
    queryKey: ['video-info', path],
    queryFn: () => api.getVideoInfo(path),
    enabled: enabled && !!path,
  })
}

export function useStartExtraction() {
  const queryClient = useQueryClient()

  return useMutation({
    mutationFn: ({
      inputPath,
      outputRoot,
      config,
      recursive,
      videoPaths,
    }: {
      inputPath: string
      outputRoot: string
      config?: Partial<ExtractionConfig>
      recursive?: boolean
      videoPaths?: string[]
    }) => api.startExtraction(inputPath, outputRoot, config, recursive, videoPaths),
    onSuccess: () => {
      queryClient.invalidateQueries({ queryKey: ['extraction-jobs'] })
    },
  })
}

export function useExtractionStatus(jobId: string, enabled = true) {
  return useQuery({
    queryKey: ['extraction-status', jobId],
    queryFn: () => api.getExtractionStatus(jobId),
    enabled: enabled && !!jobId,
    refetchInterval: (query) => {
      const job = query.state.data
      if (job && (job.status === 'running' || job.status === 'pending')) {
        return 2000 // Poll every 2 seconds while running
      }
      return false
    },
  })
}

export function useCancelExtraction() {
  const queryClient = useQueryClient()

  return useMutation({
    mutationFn: (jobId: string) => api.cancelExtraction(jobId),
    onSuccess: (_data, jobId) => {
      // Invalidate both the jobs list and the specific job status
      queryClient.invalidateQueries({ queryKey: ['extraction-jobs'] })
      queryClient.invalidateQueries({ queryKey: ['extraction-status', jobId] })
    },
  })
}

export function useExtractionJobs() {
  return useQuery({
    queryKey: ['extraction-jobs'],
    queryFn: api.listExtractionJobs,
  })
}
