import { useState, useCallback } from 'react'
import { useQuery, useMutation, useQueryClient } from '@tanstack/react-query'
import {
  X, Loader2, CheckCircle, AlertCircle, Clock,
  ChevronRight, XCircle, Briefcase,
} from 'lucide-react'
import { cn } from '@/lib/utils'
import { Button } from '@/components/ui/Button'
import { Tooltip } from '@/components/ui/Tooltip'
import * as api from '@/api'
import type { JobInfo } from '@/api'

// ============================================================================
// Job Drawer Trigger (for Layout header)
// ============================================================================

export function JobDrawerTrigger({
  onClick,
  activeCount,
}: {
  onClick: () => void
  activeCount: number
}) {
  return (
    <Tooltip content="Jobs" side="bottom">
      <button
        onClick={onClick}
        className={cn(
          'relative flex items-center gap-1.5 px-2 py-1 text-xs transition-colors',
          'text-muted-foreground hover:text-foreground focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-ring',
          activeCount > 0 && 'text-primary'
        )}
        aria-label={`Jobs${activeCount > 0 ? ` (${activeCount} active)` : ''}`}
      >
        <Briefcase className="w-3.5 h-3.5" />
        <span className="hidden sm:inline">Jobs</span>
        {activeCount > 0 && (
          <span className="flex items-center justify-center min-w-[16px] h-4 px-1 text-[10px] font-bold bg-primary text-primary-foreground rounded-full">
            {activeCount}
          </span>
        )}
      </button>
    </Tooltip>
  )
}

// ============================================================================
// Job Item
// ============================================================================

function JobItem({ job, onCancel }: { job: JobInfo; onCancel: (id: string) => void }) {
  const isActive = job.status === 'running' || job.status === 'pending' || job.status === 'queued'
  const isCompleted = job.status === 'completed'
  const isFailed = job.status === 'failed'
  const isCancelled = job.status === 'cancelled' || job.status === 'cancelling'

  const elapsed = job.started_at
    ? formatDuration(new Date(job.started_at), job.completed_at ? new Date(job.completed_at) : new Date())
    : null

  return (
    <div className="flex items-start gap-2 px-3 py-2.5 border-b border-border/50 last:border-b-0 hover:bg-muted/30 transition-colors">
      {/* Status icon */}
      <div className="flex-shrink-0 mt-0.5">
        {isActive && <Loader2 className="w-3.5 h-3.5 text-primary animate-spin" />}
        {isCompleted && <CheckCircle className="w-3.5 h-3.5 text-green-500" />}
        {isFailed && <AlertCircle className="w-3.5 h-3.5 text-red-500" />}
        {isCancelled && <XCircle className="w-3.5 h-3.5 text-yellow-500" />}
      </div>

      {/* Content */}
      <div className="flex-1 min-w-0">
        <div className="flex items-center gap-1.5">
          <span className="text-xs font-medium capitalize truncate">{job.job_type}</span>
          <span className="text-[10px] text-muted-foreground font-mono">{job.job_id.slice(0, 8)}</span>
        </div>

        {/* Current step */}
        {job.current_step && isActive && (
          <p className="text-[11px] text-muted-foreground truncate mt-0.5">{job.current_step}</p>
        )}

        {/* Progress bar */}
        {isActive && (
          <div className="mt-1.5">
            <div className="h-1 w-full bg-muted rounded-full overflow-hidden">
              <div
                className="h-full bg-primary transition-all duration-300"
                style={{ width: `${Math.min(100, job.progress_percent)}%` }}
              />
            </div>
            <div className="flex items-center justify-between mt-0.5">
              <span className="text-[10px] text-muted-foreground">
                {job.processed_items}/{job.total_items}
              </span>
              <span className="text-[10px] text-muted-foreground">
                {Math.round(job.progress_percent)}%
              </span>
            </div>
          </div>
        )}

        {/* Error */}
        {isFailed && job.error && (
          <p className="text-[11px] text-red-400 truncate mt-0.5">{job.error}</p>
        )}

        {/* Elapsed time */}
        {elapsed && (
          <div className="flex items-center gap-1 mt-0.5">
            <Clock className="w-3 h-3 text-muted-foreground" />
            <span className="text-[10px] text-muted-foreground">{elapsed}</span>
          </div>
        )}
      </div>

      {/* Cancel button */}
      {isActive && (
        <Button
          variant="ghost"
          size="icon"
          className="h-5 w-5 flex-shrink-0"
          onClick={() => onCancel(job.job_id)}
          title="Cancel job"
        >
          <X className="w-3 h-3" />
        </Button>
      )}
    </div>
  )
}

// ============================================================================
// Job Drawer
// ============================================================================

export function JobDrawer({ open, onClose }: { open: boolean; onClose: () => void }) {
  const queryClient = useQueryClient()
  const [filter, setFilter] = useState<'all' | 'active' | 'completed'>('all')

  const { data: jobs = [], isLoading } = useQuery({
    queryKey: ['all-jobs-drawer'],
    queryFn: () => api.listJobs({ limit: 50 }),
    refetchInterval: open ? 2000 : false,
    staleTime: 1000,
    enabled: open,
  })

  const cancelMutation = useMutation({
    mutationFn: api.cancelJob,
    onSuccess: () => queryClient.invalidateQueries({ queryKey: ['all-jobs-drawer'] }),
  })

  const handleCancel = useCallback(
    (jobId: string) => cancelMutation.mutate(jobId),
    [cancelMutation],
  )

  const activeJobs = jobs.filter(
    (j) => j.status === 'running' || j.status === 'pending' || j.status === 'queued',
  )
  const completedJobs = jobs.filter(
    (j) => j.status === 'completed' || j.status === 'failed' || j.status === 'cancelled',
  )

  const filtered =
    filter === 'active' ? activeJobs : filter === 'completed' ? completedJobs : jobs

  return (
    <>
      {/* Backdrop */}
      {open && (
        <div
          className="fixed inset-0 z-40 bg-black/20"
          onClick={onClose}
          aria-hidden="true"
        />
      )}

      {/* Drawer */}
      <div
        className={cn(
          'fixed top-0 right-0 z-50 h-full w-80 bg-card border-l border-border shadow-xl',
          'transform transition-transform duration-200 ease-out',
          open ? 'translate-x-0' : 'translate-x-full',
        )}
        role="dialog"
        aria-label="Job monitor"
        aria-hidden={!open}
      >
        {/* Header */}
        <div className="flex items-center justify-between h-14 px-4 border-b border-border">
          <div className="flex items-center gap-2">
            <Briefcase className="w-4 h-4 text-muted-foreground" />
            <h2 className="text-sm font-semibold">Jobs</h2>
            {activeJobs.length > 0 && (
              <span className="px-1.5 py-0.5 text-[10px] font-bold bg-primary text-primary-foreground rounded-full">
                {activeJobs.length}
              </span>
            )}
          </div>
          <button
            onClick={onClose}
            className="p-1 text-muted-foreground hover:text-foreground transition-colors"
            aria-label="Close job drawer"
          >
            <ChevronRight className="w-4 h-4" />
          </button>
        </div>

        {/* Filters */}
        <div className="flex items-center gap-1 px-3 py-2 border-b border-border">
          {(['all', 'active', 'completed'] as const).map((f) => (
            <button
              key={f}
              onClick={() => setFilter(f)}
              className={cn(
                'px-2 py-1 text-[11px] font-medium capitalize transition-colors',
                filter === f
                  ? 'bg-primary/15 text-primary'
                  : 'text-muted-foreground hover:text-foreground',
              )}
            >
              {f}
              {f === 'active' && activeJobs.length > 0 && ` (${activeJobs.length})`}
            </button>
          ))}
        </div>

        {/* Job list */}
        <div className="flex-1 overflow-y-auto" style={{ height: 'calc(100% - 96px)' }}>
          {isLoading ? (
            <div className="flex items-center justify-center py-8">
              <Loader2 className="w-5 h-5 animate-spin text-muted-foreground" />
            </div>
          ) : filtered.length === 0 ? (
            <div className="flex flex-col items-center justify-center py-8 text-muted-foreground">
              <Briefcase className="w-8 h-8 mb-2 opacity-30" />
              <p className="text-xs">No {filter !== 'all' ? filter : ''} jobs</p>
            </div>
          ) : (
            filtered.map((job) => (
              <JobItem key={job.job_id} job={job} onCancel={handleCancel} />
            ))
          )}
        </div>
      </div>
    </>
  )
}

// ============================================================================
// Hook for active job count (used by Layout)
// ============================================================================

export function useActiveJobCount() {
  const { data: jobs = [] } = useQuery({
    queryKey: ['active-job-count'],
    queryFn: () => api.listJobs({ status: 'running', limit: 100 }),
    refetchInterval: 5000,
    staleTime: 3000,
  })

  // Also count pending
  const { data: pendingJobs = [] } = useQuery({
    queryKey: ['pending-job-count'],
    queryFn: () => api.listJobs({ status: 'pending', limit: 100 }),
    refetchInterval: 5000,
    staleTime: 3000,
  })

  return jobs.length + pendingJobs.length
}

// ============================================================================
// Helpers
// ============================================================================

function formatDuration(start: Date, end: Date): string {
  const ms = end.getTime() - start.getTime()
  const seconds = Math.floor(ms / 1000)
  if (seconds < 60) return `${seconds}s`
  const minutes = Math.floor(seconds / 60)
  const remainingSec = seconds % 60
  if (minutes < 60) return `${minutes}m ${remainingSec}s`
  const hours = Math.floor(minutes / 60)
  const remainingMin = minutes % 60
  return `${hours}h ${remainingMin}m`
}
