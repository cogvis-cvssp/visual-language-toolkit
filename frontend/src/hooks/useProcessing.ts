import { useQuery, useMutation, useQueryClient } from '@tanstack/react-query'
import { queryKeys } from '@/api/queryKeys'
import * as api from '@/api'

export function useSubmitProcessing() {
  const queryClient = useQueryClient()
  return useMutation({
    mutationFn: api.submitProcessing,
    onSuccess: () => {
      queryClient.invalidateQueries({ queryKey: queryKeys.processing.jobs() })
    },
  })
}

export function useProcessingStatus(jobId: string | null) {
  return useQuery({
    queryKey: queryKeys.processing.status(jobId ?? ''),
    queryFn: () => api.getProcessingStatus(jobId!),
    enabled: !!jobId,
    refetchInterval: (query) => {
      const status = query.state.data?.status
      if (status === 'completed' || status === 'failed') return false
      return 2000
    },
  })
}

export function useProcessingJobs() {
  return useQuery({
    queryKey: queryKeys.processing.jobs(),
    queryFn: api.getProcessingJobs,
    refetchInterval: 10_000,
  })
}
