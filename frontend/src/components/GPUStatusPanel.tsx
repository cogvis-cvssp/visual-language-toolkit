/**
 * GPUStatusPanel component for displaying GPU status and active job information.
 *
 * Shows:
 * - GPU memory usage
 * - Active job progress
 * - Job cancellation button
 */

import { useState, useEffect, useCallback } from 'react'
import {
  Cpu,
  AlertTriangle,
  XCircle,
  Loader2,
  CheckCircle,
  RefreshCw,
  Trash2,
} from 'lucide-react'
import {
  getSystemStatus,
  cancelJob,
  forceReleaseGPU,
  type SystemStatusResponse,
} from '@/api'

interface GPUStatusPanelProps {
  /** Whether to auto-refresh status */
  autoRefresh?: boolean
  /** Auto-refresh interval in milliseconds */
  refreshInterval?: number
  /** Callback when a job completes or is cancelled */
  onJobComplete?: () => void
  /** Compact mode for smaller display */
  compact?: boolean
}

export function GPUStatusPanel({
  autoRefresh = true,
  refreshInterval = 2000,
  onJobComplete,
  compact = false,
}: GPUStatusPanelProps) {
  const [status, setStatus] = useState<SystemStatusResponse | null>(null)
  const [loading, setLoading] = useState(true)
  const [cancelling, setCancelling] = useState(false)
  const [error, setError] = useState<string | null>(null)

  const fetchStatus = useCallback(async () => {
    try {
      const data = await getSystemStatus()

      // Check if job just completed
      if (status?.has_active_gpu_job && !data.has_active_gpu_job) {
        onJobComplete?.()
      }

      setStatus(data)
      setError(null)
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to get status')
    } finally {
      setLoading(false)
    }
  }, [status?.has_active_gpu_job, onJobComplete])

  useEffect(() => {
    fetchStatus()

    if (autoRefresh) {
      const interval = setInterval(fetchStatus, refreshInterval)
      return () => clearInterval(interval)
    }
  }, [autoRefresh, refreshInterval, fetchStatus])

  const handleCancelJob = async () => {
    if (!status?.current_gpu_job_id) return

    setCancelling(true)
    try {
      await cancelJob(status.current_gpu_job_id)
      // Refresh status after cancellation
      await fetchStatus()
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to cancel job')
    } finally {
      setCancelling(false)
    }
  }

  const handleReleaseGPU = async () => {
    try {
      await forceReleaseGPU()
      await fetchStatus()
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to release GPU')
    }
  }

  if (loading && !status) {
    return (
      <div className="flex items-center gap-2 text-muted-foreground p-2">
        <Loader2 className="w-4 h-4 animate-spin" />
        <span className="text-sm">Loading GPU status...</span>
      </div>
    )
  }

  const gpu = status?.gpus?.[0]
  const job = status?.current_gpu_job

  // Memory usage percentage
  const memoryUsedPercent = gpu
    ? (gpu.used_memory_mb / gpu.total_memory_mb) * 100
    : 0

  // Memory bar color
  const memoryColor =
    memoryUsedPercent > 90
      ? 'bg-red-500'
      : memoryUsedPercent > 70
        ? 'bg-yellow-500'
        : 'bg-green-500'

  if (compact) {
    return (
      <div className="flex items-center gap-3 text-sm">
        {/* GPU Icon with status */}
        <div className="flex items-center gap-1.5">
          <Cpu
            className={`w-4 h-4 ${
              !status?.gpu_available
                ? 'text-muted-foreground'
                : status?.has_active_gpu_job
                  ? 'text-yellow-400'
                  : 'text-green-400'
            }`}
          />
          {gpu && (
            <span className="text-muted-foreground">
              {gpu.used_memory_mb.toFixed(0)} / {gpu.total_memory_mb.toFixed(0)} MB
            </span>
          )}
        </div>

        {/* Active job indicator */}
        {job && (
          <div className="flex items-center gap-2">
            <span className="text-yellow-400">
              {job.job_type}: {job.progress_percent.toFixed(0)}%
            </span>
            <button
              onClick={handleCancelJob}
              disabled={cancelling}
              className="text-red-400 hover:text-red-300"
              title="Cancel job"
            >
              {cancelling ? (
                <Loader2 className="w-3 h-3 animate-spin" />
              ) : (
                <XCircle className="w-3 h-3" />
              )}
            </button>
          </div>
        )}
      </div>
    )
  }

  return (
    <div className="bg-card border border-border rounded-sm p-4 space-y-4">
      {/* Header */}
      <div className="flex items-center justify-between">
        <div className="flex items-center gap-2">
          <Cpu
            className={`w-5 h-5 ${
              !status?.gpu_available
                ? 'text-muted-foreground'
                : status?.has_active_gpu_job
                  ? 'text-yellow-400'
                  : 'text-green-400'
            }`}
          />
          <span className="text-foreground font-medium">GPU Status</span>
        </div>
        <button
          onClick={fetchStatus}
          className="text-muted-foreground hover:text-foreground p-1 rounded"
          title="Refresh"
        >
          <RefreshCw className="w-4 h-4" />
        </button>
      </div>

      {/* Error */}
      {error && (
        <div className="bg-red-900/20 border border-red-500/30 rounded p-2 text-sm text-red-400">
          {error}
        </div>
      )}

      {/* No GPU */}
      {!status?.gpu_available && (
        <div className="flex items-center gap-2 text-muted-foreground">
          <AlertTriangle className="w-4 h-4" />
          <span>No GPU available</span>
        </div>
      )}

      {/* GPU Info */}
      {gpu && (
        <div className="space-y-2">
          <div className="text-sm text-muted-foreground">{gpu.name}</div>

          {/* Memory bar */}
          <div className="space-y-1">
            <div className="flex justify-between text-xs text-muted-foreground">
              <span>Memory</span>
              <span>
                {gpu.used_memory_mb.toFixed(0)} / {gpu.total_memory_mb.toFixed(0)} MB
                ({memoryUsedPercent.toFixed(0)}%)
              </span>
            </div>
            <div className="h-2 bg-muted rounded-full overflow-hidden">
              <div
                className={`h-full ${memoryColor} transition-all`}
                style={{ width: `${memoryUsedPercent}%` }}
              />
            </div>
          </div>

          {/* Utilization */}
          {gpu.utilization_percent > 0 && (
            <div className="flex justify-between text-xs text-muted-foreground">
              <span>Utilization</span>
              <span>{gpu.utilization_percent}%</span>
            </div>
          )}

          {/* Temperature */}
          {gpu.temperature_celsius !== null && (
            <div className="flex justify-between text-xs text-muted-foreground">
              <span>Temperature</span>
              <span>{gpu.temperature_celsius}°C</span>
            </div>
          )}
        </div>
      )}

      {/* Active Job */}
      {job && (
        <div className="border-t border-border pt-4 space-y-3">
          <div className="flex items-center justify-between">
            <div className="flex items-center gap-2">
              <Loader2 className="w-4 h-4 animate-spin text-blue-400" />
              <span className="text-foreground font-medium capitalize">
                {job.job_type} Job
              </span>
            </div>
            <span
              className={`text-xs px-2 py-0.5 rounded ${
                job.status === 'running'
                  ? 'bg-blue-500/20 text-blue-400'
                  : job.status === 'cancelling'
                    ? 'bg-yellow-500/20 text-yellow-400'
                    : 'bg-muted text-muted-foreground'
              }`}
            >
              {job.status}
            </span>
          </div>

          {/* Progress */}
          <div className="space-y-1">
            <div className="flex justify-between text-xs text-muted-foreground">
              <span>{job.current_step || 'Processing...'}</span>
              <span>{job.progress_percent.toFixed(0)}%</span>
            </div>
            <div className="h-2 bg-muted rounded-full overflow-hidden">
              <div
                className="h-full bg-blue-500 transition-all"
                style={{ width: `${job.progress_percent}%` }}
              />
            </div>
            {job.total_items > 0 && (
              <div className="text-xs text-muted-foreground">
                {job.processed_items} / {job.total_items} items
              </div>
            )}
          </div>

          {/* Cancel button */}
          <button
            onClick={handleCancelJob}
            disabled={cancelling || job.status === 'cancelling'}
            className={`w-full flex items-center justify-center gap-2 py-2 rounded text-sm font-medium transition-colors ${
              cancelling || job.status === 'cancelling'
                ? 'bg-muted text-muted-foreground cursor-not-allowed'
                : 'bg-red-600/20 text-red-400 hover:bg-red-600/30 border border-red-500/30'
            }`}
          >
            {cancelling ? (
              <>
                <Loader2 className="w-4 h-4 animate-spin" />
                Cancelling...
              </>
            ) : job.status === 'cancelling' ? (
              <>
                <Loader2 className="w-4 h-4 animate-spin" />
                Stopping at next checkpoint...
              </>
            ) : (
              <>
                <XCircle className="w-4 h-4" />
                Cancel Job
              </>
            )}
          </button>
        </div>
      )}

      {/* No active job */}
      {!job && status?.gpu_available && (
        <div className="flex items-center gap-2 text-muted-foreground">
          <CheckCircle className="w-4 h-4 text-green-400" />
          <span>GPU available for new tasks</span>
        </div>
      )}

      {/* Force release button (when no job but high memory usage) */}
      {!job && gpu && memoryUsedPercent > 50 && (
        <button
          onClick={handleReleaseGPU}
          className="w-full flex items-center justify-center gap-2 py-2 rounded text-sm font-medium bg-muted text-muted-foreground hover:bg-accent transition-colors"
        >
          <Trash2 className="w-4 h-4" />
          Release GPU Memory
        </button>
      )}
    </div>
  )
}

export default GPUStatusPanel
