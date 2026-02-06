/**
 * PrerequisiteChecker component for embedding visualization workflow.
 *
 * Shows users what's available and what's needed before they can visualize embeddings.
 * Provides actionable buttons to resolve missing prerequisites.
 */

import { useState, useEffect } from 'react'
import { useNavigate } from 'react-router-dom'
import { CheckCircle, XCircle, Clock, AlertTriangle, ArrowRight, Loader2, RefreshCw } from 'lucide-react'
import { getDatasetPrerequisites, getSystemStatus, type DatasetPrerequisites, type SystemStatusResponse } from '@/api'

interface PrerequisiteCheckerProps {
  datasetName: string
  onReady?: () => void
  onStartExtraction?: () => void
  onStartSegmentation?: () => void
  onComputeEmbeddings?: () => void
}

interface StepStatus {
  name: string
  description: string
  status: 'complete' | 'missing' | 'optional' | 'loading'
  count?: number
  action?: () => void
  actionLabel?: string
}

export function PrerequisiteChecker({
  datasetName,
  onReady,
  onStartExtraction,
  onStartSegmentation,
  onComputeEmbeddings,
}: PrerequisiteCheckerProps) {
  const navigate = useNavigate()
  const [prerequisites, setPrerequisites] = useState<DatasetPrerequisites | null>(null)
  const [systemStatus, setSystemStatus] = useState<SystemStatusResponse | null>(null)
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState<string | null>(null)

  const fetchStatus = async () => {
    if (!datasetName) return

    setLoading(true)
    setError(null)

    try {
      const [prereqs, system] = await Promise.all([
        getDatasetPrerequisites(datasetName),
        getSystemStatus(),
      ])
      setPrerequisites(prereqs)
      setSystemStatus(system)

      if (prereqs.all_ready && onReady) {
        onReady()
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to check prerequisites')
    } finally {
      setLoading(false)
    }
  }

  useEffect(() => {
    fetchStatus()
  }, [datasetName])

  if (loading) {
    return (
      <div className="flex items-center gap-2 text-muted-foreground p-4">
        <Loader2 className="w-4 h-4 animate-spin" />
        <span>Checking prerequisites...</span>
      </div>
    )
  }

  if (error) {
    return (
      <div className="bg-red-900/20 border border-red-500/30 rounded-sm p-4">
        <div className="flex items-center gap-2 text-red-400">
          <AlertTriangle className="w-5 h-5" />
          <span>{error}</span>
        </div>
        <button
          onClick={fetchStatus}
          className="mt-2 text-sm text-red-300 hover:text-red-200 flex items-center gap-1"
        >
          <RefreshCw className="w-3 h-3" />
          Retry
        </button>
      </div>
    )
  }

  if (!prerequisites) return null

  const steps: StepStatus[] = [
    {
      name: 'Video Files',
      description: prerequisites.has_videos
        ? `${prerequisites.video_count} videos available`
        : 'Connect video files to the dataset',
      status: prerequisites.has_videos ? 'complete' : 'missing',
      count: prerequisites.video_count,
      action: prerequisites.has_videos ? undefined : () => navigate('/data'),
      actionLabel: 'Connect Videos',
    },
    {
      name: 'Pose Features',
      description: prerequisites.has_poses
        ? `${prerequisites.pose_count} pose files extracted`
        : 'Extract body and hand keypoints from videos',
      status: prerequisites.has_poses ? 'complete' : prerequisites.has_videos ? 'missing' : 'missing',
      count: prerequisites.pose_count,
      action: prerequisites.has_videos && !prerequisites.has_poses
        ? (onStartExtraction || (() => navigate('/extract')))
        : undefined,
      actionLabel: 'Extract Poses',
    },
    {
      name: 'Segmentation',
      description: prerequisites.has_segments
        ? `${prerequisites.segment_count} segment files`
        : 'Automatic sign boundary detection (recommended for long videos)',
      status: prerequisites.has_segments ? 'complete' : 'optional',
      count: prerequisites.segment_count,
      action: prerequisites.has_poses && !prerequisites.has_segments
        ? onStartSegmentation
        : undefined,
      actionLabel: 'Run Segmentation',
    },
    {
      name: 'Embeddings',
      description: prerequisites.has_embeddings
        ? `${prerequisites.embedding_count} embeddings cached`
        : 'SignRep neural network representations',
      status: prerequisites.has_embeddings ? 'complete' : prerequisites.has_poses ? 'missing' : 'missing',
      count: prerequisites.embedding_count,
      action: prerequisites.has_poses && !prerequisites.has_embeddings
        ? onComputeEmbeddings
        : undefined,
      actionLabel: 'Compute Embeddings',
    },
  ]

  const getStatusIcon = (status: StepStatus['status']) => {
    switch (status) {
      case 'complete':
        return <CheckCircle className="w-5 h-5 text-green-400" />
      case 'missing':
        return <XCircle className="w-5 h-5 text-red-400" />
      case 'optional':
        return <Clock className="w-5 h-5 text-yellow-400" />
      case 'loading':
        return <Loader2 className="w-5 h-5 text-blue-400 animate-spin" />
    }
  }

  const getStatusColor = (status: StepStatus['status']) => {
    switch (status) {
      case 'complete':
        return 'border-green-500/30 bg-green-900/10'
      case 'missing':
        return 'border-red-500/30 bg-red-900/10'
      case 'optional':
        return 'border-yellow-500/30 bg-yellow-900/10'
      case 'loading':
        return 'border-blue-500/30 bg-blue-900/10'
    }
  }

  const gpuBusy = systemStatus?.has_active_gpu_job

  return (
    <div className="space-y-4">
      {/* Header */}
      <div className="flex items-center justify-between">
        <h3 className="text-lg font-medium text-foreground">Prerequisites</h3>
        <button
          onClick={fetchStatus}
          className="text-muted-foreground hover:text-foreground p-1 rounded"
          title="Refresh status"
        >
          <RefreshCw className="w-4 h-4" />
        </button>
      </div>

      {/* GPU Status Warning */}
      {gpuBusy && (
        <div className="bg-yellow-900/20 border border-yellow-500/30 rounded-sm p-3">
          <div className="flex items-center gap-2 text-yellow-400 text-sm">
            <AlertTriangle className="w-4 h-4" />
            <span>
              GPU busy with {systemStatus?.current_gpu_job?.job_type} job.
              {' '}
              <span className="text-yellow-300">
                {systemStatus?.current_gpu_job?.progress_percent?.toFixed(0)}% complete
              </span>
            </span>
          </div>
        </div>
      )}

      {/* Steps */}
      <div className="space-y-2">
        {steps.map((step) => (
          <div
            key={step.name}
            className={`border rounded-sm p-3 ${getStatusColor(step.status)}`}
          >
            <div className="flex items-center justify-between">
              <div className="flex items-center gap-3">
                {getStatusIcon(step.status)}
                <div>
                  <div className="flex items-center gap-2">
                    <span className="text-white font-medium">{step.name}</span>
                    {step.count !== undefined && step.count > 0 && (
                      <span className="text-xs bg-muted px-2 py-0.5 rounded text-foreground">
                        {step.count}
                      </span>
                    )}
                  </div>
                  <p className="text-sm text-muted-foreground">{step.description}</p>
                </div>
              </div>

              {step.action && (
                <button
                  onClick={step.action}
                  disabled={gpuBusy && (step.name === 'Pose Features' || step.name === 'Segmentation' || step.name === 'Embeddings')}
                  className={`flex items-center gap-1 px-3 py-1.5 rounded text-sm font-medium transition-colors ${
                    gpuBusy && (step.name === 'Pose Features' || step.name === 'Segmentation' || step.name === 'Embeddings')
                      ? 'bg-muted text-muted-foreground cursor-not-allowed'
                      : 'bg-blue-600 hover:bg-blue-500 text-white'
                  }`}
                >
                  {step.actionLabel}
                  <ArrowRight className="w-3 h-3" />
                </button>
              )}
            </div>
          </div>
        ))}
      </div>

      {/* Next Step Guidance */}
      {!prerequisites.all_ready && prerequisites.next_step && (
        <div className="bg-blue-900/20 border border-blue-500/30 rounded-sm p-4">
          <div className="flex items-start gap-3">
            <ArrowRight className="w-5 h-5 text-blue-400 mt-0.5" />
            <div>
              <p className="text-blue-300 font-medium">Next Step</p>
              <p className="text-sm text-muted-foreground">{prerequisites.next_step_description}</p>
            </div>
          </div>
        </div>
      )}

      {/* All Ready */}
      {prerequisites.all_ready && (
        <div className="bg-green-900/20 border border-green-500/30 rounded-sm p-4">
          <div className="flex items-center gap-3">
            <CheckCircle className="w-5 h-5 text-green-400" />
            <div>
              <p className="text-green-300 font-medium">Ready to Visualize</p>
              <p className="text-sm text-muted-foreground">
                All prerequisites are met. Click "Visualize" to see your embeddings.
              </p>
            </div>
          </div>
        </div>
      )}
    </div>
  )
}

export default PrerequisiteChecker
