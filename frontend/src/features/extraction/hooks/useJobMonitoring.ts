import { useState, useEffect, useCallback } from 'react'
import { useQuery } from '@tanstack/react-query'
import * as api from '@/api'
import type { ExtractionJob } from '@/types'

interface UseJobMonitoringOptions {
  /** Polling interval in ms when a job is running */
  pollingInterval?: number
}

export function useJobMonitoring(options: UseJobMonitoringOptions = {}) {
  const { pollingInterval = 2000 } = options

  const [activeJobId, setActiveJobId] = useState<string | null>(null)
  const [showPanel, setShowPanel] = useState(false)

  // Fetch all jobs
  const {
    data: jobs = [] as ExtractionJob[],
    isLoading: isLoadingJobs,
    refetch: refetchJobs,
  } = useQuery({
    queryKey: ['extraction-jobs'],
    queryFn: api.listExtractionJobs,
    refetchInterval: pollingInterval,
    staleTime: pollingInterval / 2,
  })

  // Get active job status with more frequent polling
  const {
    data: activeJob,
    isLoading: isLoadingActiveJob,
  } = useQuery({
    queryKey: ['extraction-job', activeJobId],
    queryFn: () => api.getExtractionStatus(activeJobId!),
    enabled: !!activeJobId,
    refetchInterval: activeJobId ? 1000 : false,
    staleTime: 500,
  })

  // Get logs for active job
  const {
    data: logsData,
    refetch: refetchLogs,
  } = useQuery({
    queryKey: ['extraction-logs', activeJobId],
    queryFn: () => api.getExtractionLogs(activeJobId!, 0, 500),
    enabled: !!activeJobId,
    refetchInterval: activeJob?.status === 'running' ? 1000 : false,
    staleTime: 500,
  })

  // Auto-select running job if none selected
  useEffect(() => {
    if (!activeJobId && jobs.length > 0) {
      const runningJob = jobs.find((j: ExtractionJob) => j.status === 'running' || j.status === 'pending')
      if (runningJob) {
        setActiveJobId(runningJob.job_id)
        setShowPanel(true)
      }
    }
  }, [jobs, activeJobId])

  // Filter jobs
  const runningJobs = jobs.filter((j: ExtractionJob) => j.status === 'running' || j.status === 'pending')
  const completedJobs = jobs.filter((j: ExtractionJob) => j.status === 'completed')
  const failedJobs = jobs.filter((j: ExtractionJob) => j.status === 'failed')

  const selectJob = useCallback((jobId: string) => {
    setActiveJobId(jobId)
  }, [])

  const openPanel = useCallback(() => {
    setShowPanel(true)
  }, [])

  const closePanel = useCallback(() => {
    setShowPanel(false)
  }, [])

  const togglePanel = useCallback(() => {
    setShowPanel(prev => !prev)
  }, [])

  return {
    // Job data
    jobs,
    activeJob,
    activeJobId,
    logs: logsData?.logs || [],

    // Filtered jobs
    runningJobs,
    completedJobs,
    failedJobs,

    // UI state
    showPanel,
    isLoading: isLoadingJobs || isLoadingActiveJob,

    // Actions
    selectJob,
    openPanel,
    closePanel,
    togglePanel,
    refetchJobs,
    refetchLogs,
  }
}
