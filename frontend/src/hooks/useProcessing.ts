import { useEffect, useRef } from 'react'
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
  const queryClient = useQueryClient()
  const prevStatusRef = useRef<string | undefined>(undefined)

  const query = useQuery({
    queryKey: queryKeys.processing.status(jobId ?? ''),
    queryFn: () => api.getProcessingStatus(jobId!),
    enabled: !!jobId,
    refetchInterval: (q) => {
      const status = q.state.data?.status
      if (status === 'completed' || status === 'failed') return false
      return 2000
    },
  })

  // Invalidate corpus queries when a job transitions to completed
  useEffect(() => {
    const currentStatus = query.data?.status
    if (prevStatusRef.current !== 'completed' && currentStatus === 'completed') {
      queryClient.invalidateQueries({ queryKey: queryKeys.corpus.all })
      queryClient.invalidateQueries({ queryKey: queryKeys.processing.jobs() })
    }
    prevStatusRef.current = currentStatus
  }, [query.data?.status, queryClient])

  return query
}

export function useProcessingJobs() {
  return useQuery({
    queryKey: queryKeys.processing.jobs(),
    queryFn: api.getProcessingJobs,
    refetchInterval: 10_000,
  })
}

export function useSignRepDictionaries() {
  return useQuery({
    queryKey: ['signrep', 'dictionaries'] as const,
    queryFn: api.getSignRepDictionaries,
    staleTime: 300_000,
  })
}
