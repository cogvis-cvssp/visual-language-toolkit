import { useRef, useState, useEffect } from 'react'
import { useQuery } from '@tanstack/react-query'
import {
  Terminal,
  RefreshCw,
  X,
  Loader2,
  CheckCircle,
  XCircle,
  Square,
} from 'lucide-react'
import { Button } from '@/components/ui/Button'
import { Progress } from '@/components/ui/Progress'
import { cn } from '@/lib/utils'
import * as api from '@/api'
import type { JobMonitorPanelProps } from '../types'
import type { ExtractionJob } from '@/types'

export function JobMonitorPanel({
  jobs,
  activeJobId,
  activeJob,
  onSelectJob,
  onCancelJob,
  onRefresh,
  onClose,
}: JobMonitorPanelProps) {
  const consoleRef = useRef<HTMLDivElement>(null)
  const [autoScroll, setAutoScroll] = useState(true)

  const { data: logsData } = useQuery({
    queryKey: ['extraction-logs', activeJobId],
    queryFn: () => api.getExtractionLogs(activeJobId!, 0, 500),
    enabled: !!activeJobId,
    refetchInterval: activeJob?.status === 'running' ? 1000 : false,
  })

  useEffect(() => {
    if (autoScroll && consoleRef.current) {
      consoleRef.current.scrollTop = consoleRef.current.scrollHeight
    }
  }, [logsData?.logs, autoScroll])

  const getLogStyle = (log: string) => {
    if (log.includes('[ERROR]') || log.includes('ERROR') || log.includes('error:')) {
      return 'text-red-400'
    }
    if (log.includes('[WARN]') || log.includes('WARNING')) {
      return 'text-yellow-400'
    }
    if (log.includes('SUCCESS') || log.includes('Completed') || log.includes('saved')) {
      return 'text-green-400'
    }
    return 'text-foreground'
  }

  return (
    <div className="flex flex-col border-l bg-muted/20">
      {/* Panel Header */}
      <div className="shrink-0 flex items-center justify-between px-4 py-3 border-b bg-background">
        <div className="flex items-center gap-2">
          <Terminal className="w-4 h-4" />
          <span className="font-medium text-sm">Job Monitor</span>
          {jobs.filter(j => j.status === 'running').length > 0 && (
            <span className="px-1.5 py-0.5 bg-primary/20 text-primary text-xs font-medium rounded">
              {jobs.filter(j => j.status === 'running').length} active
            </span>
          )}
        </div>
        <div className="flex items-center gap-1">
          <Button variant="ghost" size="icon" className="h-7 w-7" onClick={onRefresh}>
            <RefreshCw className="w-4 h-4" />
          </Button>
          <Button variant="ghost" size="icon" className="h-7 w-7" onClick={onClose}>
            <X className="w-4 h-4" />
          </Button>
        </div>
      </div>

      {/* Job List */}
      <div className="shrink-0 border-b max-h-[200px] overflow-y-auto">
        {jobs.length > 0 ? (
          <div className="divide-y">
            {jobs.slice(0, 10).map((job) => (
              <JobListItem
                key={job.job_id}
                job={job}
                isActive={job.job_id === activeJobId}
                onClick={() => onSelectJob(job.job_id)}
                onCancel={() => onCancelJob(job.job_id)}
              />
            ))}
          </div>
        ) : (
          <div className="py-6 text-center text-muted-foreground text-sm">
            No extraction jobs
          </div>
        )}
      </div>

      {/* Log Viewer */}
      <div className="flex-1 flex flex-col overflow-hidden">
        {activeJobId ? (
          <>
            <div className="shrink-0 flex items-center justify-between px-4 py-2 border-b bg-zinc-900">
              <span className="font-mono text-xs text-muted-foreground">
                {activeJobId.slice(0, 12)}...
              </span>
              <label className="flex items-center gap-2 text-xs text-muted-foreground cursor-pointer">
                <input
                  type="checkbox"
                  checked={autoScroll}
                  onChange={(e) => setAutoScroll(e.target.checked)}
                  className="w-3 h-3"
                />
                Auto-scroll
              </label>
            </div>
            <div
              ref={consoleRef}
              className="flex-1 overflow-auto bg-zinc-900 p-4 font-mono text-xs leading-relaxed"
            >
              {logsData?.logs && logsData.logs.length > 0 ? (
                <div className="space-y-0.5">
                  {logsData.logs.map((log, i) => (
                    <div key={i} className={cn('whitespace-pre-wrap break-all', getLogStyle(log))}>
                      {log}
                    </div>
                  ))}
                </div>
              ) : (
                <div className="text-muted-foreground">Waiting for output...</div>
              )}
            </div>
          </>
        ) : (
          <div className="flex-1 flex items-center justify-center text-muted-foreground">
            <div className="text-center">
              <Terminal className="w-10 h-10 mx-auto mb-3 opacity-30" />
              <p className="text-sm">Select a job to view logs</p>
            </div>
          </div>
        )}
      </div>
    </div>
  )
}

// Job List Item
function JobListItem({
  job,
  isActive,
  onClick,
  onCancel,
}: {
  job: ExtractionJob
  isActive: boolean
  onClick: () => void
  onCancel: () => void
}) {
  const progress = job.total_videos > 0 ? (job.processed_videos / job.total_videos) * 100 : 0

  const statusConfig = {
    pending: { icon: <Loader2 className="w-3 h-3 animate-spin" />, color: 'text-yellow-500' },
    running: { icon: <Loader2 className="w-3 h-3 animate-spin" />, color: 'text-blue-500' },
    completed: { icon: <CheckCircle className="w-3 h-3" />, color: 'text-green-500' },
    failed: { icon: <XCircle className="w-3 h-3" />, color: 'text-red-500' },
    cancelled: { icon: <X className="w-3 h-3" />, color: 'text-muted-foreground' },
  }

  const status = statusConfig[job.status] || statusConfig.pending

  return (
    <div
      className={cn(
        'px-4 py-3 cursor-pointer hover:bg-muted/50 transition-colors',
        isActive && 'bg-primary/5 border-l-2 border-l-primary'
      )}
      onClick={onClick}
    >
      <div className="flex items-center justify-between mb-2">
        <div className="flex items-center gap-2">
          <span className={status.color}>{status.icon}</span>
          <span className="text-sm font-mono">{job.job_id.slice(0, 8)}</span>
        </div>
        <div className="flex items-center gap-2">
          <span className="text-xs text-muted-foreground capitalize">{job.status}</span>
          {(job.status === 'running' || job.status === 'pending') && (
            <Button
              variant="ghost"
              size="icon"
              className="h-6 w-6"
              onClick={(e) => {
                e.stopPropagation()
                onCancel()
              }}
            >
              <Square className="w-3 h-3" />
            </Button>
          )}
        </div>
      </div>

      {(job.status === 'running' || job.status === 'pending') && (
        <div className="space-y-2">
          <Progress value={progress} className="h-1.5" />
          <div className="flex items-center justify-between text-xs text-muted-foreground">
            <span>{job.current_stage || 'Initializing...'}</span>
            <span>{job.processed_videos}/{job.total_videos}</span>
          </div>
        </div>
      )}

      {job.status === 'completed' && (
        <div className="flex items-center gap-3 text-xs text-muted-foreground">
          <span className="text-green-500">{job.successful?.length || 0} successful</span>
          {job.failed && job.failed.length > 0 && (
            <span className="text-red-500">{job.failed.length} failed</span>
          )}
        </div>
      )}
    </div>
  )
}
