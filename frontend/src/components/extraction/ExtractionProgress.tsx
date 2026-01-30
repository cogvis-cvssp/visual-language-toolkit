import { useMemo } from 'react'
import {
  CheckCircle,
  XCircle,
  Loader2,
  Clock,
  AlertTriangle,
  SkipForward,
} from 'lucide-react'
import { cn } from '@/lib/utils'
import type { ExtractionJob, StageStatus } from '@/types'

// Stage display names and icons
const STAGE_INFO: Record<string, { label: string; description: string }> = {
  mediapipe: {
    label: 'MediaPipe',
    description: '2D pose extraction',
  },
  wilor: {
    label: 'WiLoR',
    description: '3D hand reconstruction',
  },
  features: {
    label: 'Features',
    description: 'Angle & HaMeR features',
  },
  segmentation: {
    label: 'Segmentation',
    description: 'Sign boundary detection',
  },
}

interface ExtractionProgressProps {
  job: ExtractionJob
  compact?: boolean
}

function getStatusIcon(status: StageStatus['status']) {
  switch (status) {
    case 'completed':
      return <CheckCircle className="w-4 h-4 text-green-500" />
    case 'running':
      return <Loader2 className="w-4 h-4 text-blue-500 animate-spin" />
    case 'failed':
      return <XCircle className="w-4 h-4 text-red-500" />
    case 'skipped':
      return <SkipForward className="w-4 h-4 text-yellow-500" />
    case 'pending':
    default:
      return <Clock className="w-4 h-4 text-muted-foreground" />
  }
}

function getStatusColor(status: StageStatus['status']) {
  switch (status) {
    case 'completed':
      return 'border-green-500 bg-green-500/10'
    case 'running':
      return 'border-blue-500 bg-blue-500/10'
    case 'failed':
      return 'border-red-500 bg-red-500/10'
    case 'skipped':
      return 'border-yellow-500 bg-yellow-500/10'
    case 'pending':
    default:
      return 'border-border bg-muted/30'
  }
}

export function ExtractionProgress({ job, compact = false }: ExtractionProgressProps) {
  const stages = useMemo(() => {
    return job.stages.map((stageName) => {
      const status = job.stage_statuses?.[stageName] || { name: stageName, status: 'pending' as const }
      const info = STAGE_INFO[stageName] || { label: stageName, description: '' }
      return {
        ...status,
        ...info,
      }
    })
  }, [job.stages, job.stage_statuses])

  // Calculate overall progress percentage
  const progressPercent = useMemo(() => {
    if (!stages.length) return 0
    const completed = stages.filter(
      (s) => s.status === 'completed' || s.status === 'skipped'
    ).length
    const running = stages.filter((s) => s.status === 'running').length
    return ((completed + running * 0.5) / stages.length) * 100
  }, [stages])

  if (compact) {
    // Compact view - just show stage indicators in a row
    return (
      <div className="flex items-center gap-1">
        {stages.map((stage) => (
          <div
            key={stage.name}
            className={cn(
              'w-6 h-1.5 rounded-full transition-colors',
              stage.status === 'completed' && 'bg-green-500',
              stage.status === 'running' && 'bg-blue-500 animate-pulse',
              stage.status === 'failed' && 'bg-red-500',
              stage.status === 'skipped' && 'bg-yellow-500',
              stage.status === 'pending' && 'bg-muted-foreground/30'
            )}
            title={`${stage.label}: ${stage.status}`}
          />
        ))}
      </div>
    )
  }

  return (
    <div className="space-y-3">
      {/* Stage pipeline */}
      <div className="flex items-center gap-2">
        {stages.map((stage, idx) => (
          <div key={stage.name} className="flex items-center gap-2">
            {/* Stage box */}
            <div
              className={cn(
                'flex items-center gap-2 px-3 py-2 border rounded transition-colors',
                getStatusColor(stage.status)
              )}
            >
              {getStatusIcon(stage.status)}
              <div className="text-xs">
                <div className="font-medium">{stage.label}</div>
                {stage.status === 'failed' && stage.error && (
                  <div className="text-red-500 truncate max-w-[100px]" title={stage.error}>
                    {stage.error}
                  </div>
                )}
              </div>
            </div>
            {/* Arrow between stages */}
            {idx < stages.length - 1 && (
              <div className="text-muted-foreground/50">→</div>
            )}
          </div>
        ))}
      </div>

      {/* Progress summary */}
      <div className="flex items-center justify-between text-xs text-muted-foreground">
        <span>
          Stage {job.stage_index + 1}/{stages.length}: {job.current_stage || 'Initializing'}
        </span>
        <span>{Math.round(progressPercent)}% complete</span>
      </div>

      {/* Frame progress (if available) */}
      {job.total_frames > 0 && job.current_stage && (
        <div className="space-y-1">
          <div className="flex items-center justify-between text-xs text-muted-foreground">
            <span>Frame progress</span>
            <span>
              {job.current_frame}/{job.total_frames}
            </span>
          </div>
          <div className="h-1 bg-muted rounded-full overflow-hidden">
            <div
              className="h-full bg-primary transition-all"
              style={{
                width: `${(job.current_frame / job.total_frames) * 100}%`,
              }}
            />
          </div>
        </div>
      )}

      {/* ETA (if available) */}
      {job.estimated_remaining_sec !== undefined && job.estimated_remaining_sec > 0 && (
        <div className="text-xs text-muted-foreground">
          Estimated time remaining: {formatDuration(job.estimated_remaining_sec)}
        </div>
      )}
    </div>
  )
}

function formatDuration(seconds: number): string {
  if (seconds < 60) {
    return `${Math.round(seconds)}s`
  }
  const mins = Math.floor(seconds / 60)
  const secs = Math.round(seconds % 60)
  if (mins < 60) {
    return `${mins}m ${secs}s`
  }
  const hours = Math.floor(mins / 60)
  const remainingMins = mins % 60
  return `${hours}h ${remainingMins}m`
}

// Export a mini version for inline use
export function StagePipeline({ job }: { job: ExtractionJob }) {
  const stages = job.stages || []
  const currentStageIndex = job.stage_index || 0

  return (
    <div className="flex items-center gap-0.5">
      {stages.map((stageName, index) => {
        const status = job.stage_statuses?.[stageName]?.status || 'pending'
        const isActive = index === currentStageIndex

        return (
          <div
            key={stageName}
            className={cn(
              'h-1 flex-1 rounded-sm transition-colors',
              status === 'completed' && 'bg-green-500',
              status === 'running' && 'bg-blue-500',
              status === 'failed' && 'bg-red-500',
              status === 'skipped' && 'bg-yellow-500/50',
              status === 'pending' && 'bg-muted-foreground/20',
              isActive && status === 'running' && 'animate-pulse'
            )}
            title={`${STAGE_INFO[stageName]?.label || stageName}: ${status}`}
          />
        )
      })}
    </div>
  )
}

// Export stage error display component
export function StageErrors({ job }: { job: ExtractionJob }) {
  const errors = Object.entries(job.stage_errors || {})

  if (errors.length === 0) return null

  return (
    <div className="space-y-1">
      {errors.map(([stage, error]) => (
        <div
          key={stage}
          className="flex items-start gap-2 text-xs text-red-500 bg-red-500/10 px-2 py-1 rounded"
        >
          <AlertTriangle className="w-3 h-3 mt-0.5 shrink-0" />
          <div>
            <span className="font-medium">{STAGE_INFO[stage]?.label || stage}:</span>{' '}
            <span className="text-red-400">{error}</span>
          </div>
        </div>
      ))}
    </div>
  )
}
