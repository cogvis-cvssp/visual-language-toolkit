import { useEffect, useRef, useState } from 'react'
import { useNavigate, useParams } from 'react-router-dom'
import { useQuery } from '@tanstack/react-query'
import { useExtractionJobs, useCancelExtraction } from '@/hooks'
import {
  Activity,
  CheckCircle,
  XCircle,
  X,
  Loader2,
  ChevronRight,
  Clock,
  FileVideo,
  FolderOutput,
  RefreshCw,
  Eye,
  FolderOpen,
  Terminal,
  Pause,
  Play,
  Download,
} from 'lucide-react'
import * as api from '@/api'
import { Button } from '@/components/ui/Button'
import { Card, CardContent, CardHeader, CardTitle } from '@/components/ui/Card'
import { Progress } from '@/components/ui/Progress'
import { cn } from '@/lib/utils'
import { useAppStore } from '@/stores/appStore'
import type { ExtractionJob } from '@/types'

export function Jobs() {
  const navigate = useNavigate()
  const { jobId } = useParams<{ jobId?: string }>()
  const { data: jobs, isLoading, refetch } = useExtractionJobs()
  const cancelJob = useCancelExtraction()
  const { addNotification, setOutputPath, loadInViewer, addExtractedFeatures } = useAppStore()

  // Track previous job statuses to detect completion
  const previousStatusesRef = useRef<Record<string, string>>({})

  const selectedJob = jobId ? jobs?.find((j) => j.job_id === jobId) : null

  const runningJobs = jobs?.filter((j) => j.status === 'running' || j.status === 'pending') || []
  const completedJobs = jobs?.filter((j) => j.status === 'completed') || []
  const failedJobs = jobs?.filter((j) => j.status === 'failed' || j.status === 'cancelled') || []

  // Watch for job status changes and notify on completion
  useEffect(() => {
    if (!jobs) return

    jobs.forEach((job) => {
      const previousStatus = previousStatusesRef.current[job.job_id]

      // Detect transition to completed
      if (previousStatus && previousStatus !== 'completed' && job.status === 'completed') {
        addNotification('success', `Extraction completed: ${job.successful.length} videos processed`, {
          title: 'Extraction Complete',
          action: {
            label: 'View Results',
            path: '/data',
          },
          persistent: true,
        })
      }

      // Detect transition to failed
      if (previousStatus && previousStatus !== 'failed' && job.status === 'failed') {
        addNotification('error', `Extraction failed: ${job.failed.length} errors`, {
          title: 'Extraction Failed',
          action: {
            label: 'View Details',
            path: `/jobs/${job.job_id}`,
          },
          persistent: true,
        })
      }

      // Update tracked status
      previousStatusesRef.current[job.job_id] = job.status
    })
  }, [jobs, addNotification])

  const handleCancelJob = async (id: string) => {
    try {
      await cancelJob.mutateAsync(id)
      addNotification('info', 'Job cancellation requested. The job will stop after the current video completes.')
      // Force an immediate refetch to update UI
      refetch()
    } catch (error) {
      console.error('Failed to cancel job:', error)
      addNotification('error', `Failed to cancel job: ${error instanceof Error ? error.message : 'Unknown error'}`)
    }
  }

  // Navigate to view results in the Data browser
  const handleViewResults = (job: ExtractionJob) => {
    setOutputPath(job.output_root)
    navigate('/data')
  }

  // Open first successful video in viewer
  const handleViewInViewer = (job: ExtractionJob) => {
    if (job.successful.length > 0) {
      const firstVideo = job.successful[0]
      // Construct expected feature paths based on output structure
      // Extraction saves to: output_root/poses/{video_stem}_{extractor}.h5
      const videoName = firstVideo.split('/').pop()?.replace(/\.[^/.]+$/, '') || ''
      const posesDir = `${job.output_root}/poses`

      // Try to find available pose files (prefer mediapipe, then wilor, then nlf)
      const mediapipePath = `${posesDir}/${videoName}_mediapipe.h5`
      const wilorPath = `${posesDir}/${videoName}_wilor.h5`
      const nlfPath = `${posesDir}/${videoName}_nlf.h5`

      // Also look for segments
      const segmentsPath = `${job.output_root}/segments/${videoName}.eaf`

      // Use the first video path and let the viewer try available pose files
      loadInViewer(firstVideo, mediapipePath, segmentsPath)

      // Also register extracted features in the store for the viewer to find
      const features: import('@/stores/appStore').ExtractedFeatures = {
        videoPath: firstVideo,
        mediapipe: mediapipePath,
        wilor: wilorPath,
        segments: segmentsPath,
      }
      // Check if NLF was enabled in job config
      if (job.config?.enable_nlf) {
        features.nlf = nlfPath
      }
      addExtractedFeatures(features)

      navigate('/viewer')
    }
  }

  if (isLoading) {
    return (
      <div className="h-full flex items-center justify-center">
        <Loader2 className="w-8 h-8 animate-spin text-muted-foreground" />
      </div>
    )
  }

  return (
    <div className="h-full flex">
      {/* Job List */}
      <div className="w-80 border-r flex flex-col">
        <div className="p-3 border-b flex items-center justify-between">
          <h2 className="font-semibold">Extraction Jobs</h2>
          <Button variant="ghost" size="sm" onClick={() => refetch()} className="h-7">
            <RefreshCw className="w-4 h-4" />
          </Button>
        </div>

        <div className="flex-1 overflow-y-auto">
          {/* Running Jobs */}
          {runningJobs.length > 0 && (
            <div>
              <div className="px-3 py-2 text-xs font-medium text-muted-foreground bg-muted/50">
                RUNNING ({runningJobs.length})
              </div>
              {runningJobs.map((job) => (
                <JobListItem
                  key={job.job_id}
                  job={job}
                  isSelected={job.job_id === jobId}
                  onClick={() => navigate(`/jobs/${job.job_id}`)}
                />
              ))}
            </div>
          )}

          {/* Completed Jobs */}
          {completedJobs.length > 0 && (
            <div>
              <div className="px-3 py-2 text-xs font-medium text-muted-foreground bg-muted/50">
                COMPLETED ({completedJobs.length})
              </div>
              {completedJobs.map((job) => (
                <JobListItem
                  key={job.job_id}
                  job={job}
                  isSelected={job.job_id === jobId}
                  onClick={() => navigate(`/jobs/${job.job_id}`)}
                />
              ))}
            </div>
          )}

          {/* Failed Jobs */}
          {failedJobs.length > 0 && (
            <div>
              <div className="px-3 py-2 text-xs font-medium text-muted-foreground bg-muted/50">
                FAILED / CANCELLED ({failedJobs.length})
              </div>
              {failedJobs.map((job) => (
                <JobListItem
                  key={job.job_id}
                  job={job}
                  isSelected={job.job_id === jobId}
                  onClick={() => navigate(`/jobs/${job.job_id}`)}
                />
              ))}
            </div>
          )}

          {/* Empty State */}
          {jobs?.length === 0 && (
            <div className="p-8 text-center text-muted-foreground">
              <Activity className="w-8 h-8 mx-auto mb-2 opacity-50" />
              <p className="text-sm">No extraction jobs</p>
              <Button
                variant="outline"
                size="sm"
                onClick={() => navigate('/extract')}
                className="mt-3"
              >
                Start Extraction
              </Button>
            </div>
          )}
        </div>
      </div>

      {/* Job Detail */}
      <div className="flex-1 overflow-y-auto">
        {selectedJob ? (
          <JobDetail
            job={selectedJob}
            onCancel={() => handleCancelJob(selectedJob.job_id)}
            onViewResults={() => handleViewResults(selectedJob)}
            onViewInViewer={() => handleViewInViewer(selectedJob)}
            isCancelling={cancelJob.isPending}
          />
        ) : (
          <div className="h-full flex items-center justify-center text-muted-foreground">
            <div className="text-center">
              <Activity className="w-12 h-12 mx-auto mb-4 opacity-50" />
              <p>Select a job to view details</p>
            </div>
          </div>
        )}
      </div>
    </div>
  )
}

function JobListItem({
  job,
  isSelected,
  onClick,
}: {
  job: ExtractionJob
  isSelected: boolean
  onClick: () => void
}) {
  const statusConfig = {
    pending: { icon: Clock, color: 'text-yellow-500' },
    running: { icon: Loader2, color: 'text-blue-500', spin: true },
    completed: { icon: CheckCircle, color: 'text-green-500' },
    failed: { icon: XCircle, color: 'text-red-500' },
    cancelled: { icon: X, color: 'text-muted-foreground' },
  }

  const status = statusConfig[job.status as keyof typeof statusConfig] || statusConfig.pending
  const Icon = status.icon

  return (
    <div
      className={cn(
        'px-3 py-2 border-b cursor-pointer hover:bg-muted/50 transition-colors',
        isSelected && 'bg-primary/10 border-l-2 border-l-primary'
      )}
      onClick={onClick}
    >
      <div className="flex items-center gap-2 mb-1">
        <Icon
          className={cn('w-4 h-4', status.color, (status as any).spin && 'animate-spin')}
        />
        <span className="text-sm font-mono truncate flex-1">
          {job.job_id.slice(0, 8)}
        </span>
        <ChevronRight className="w-4 h-4 text-muted-foreground" />
      </div>
      <div className="text-xs text-muted-foreground truncate">
        {job.input_path.split('/').pop()}
      </div>
      {(job.status === 'running' || job.status === 'pending') && (
        <Progress
          value={(job.processed_videos / job.total_videos) * 100}
          className="h-1 mt-1"
        />
      )}
    </div>
  )
}

function JobDetail({
  job,
  onCancel,
  onViewResults,
  onViewInViewer,
  isCancelling,
}: {
  job: ExtractionJob
  onCancel: () => void
  onViewResults: () => void
  onViewInViewer: () => void
  isCancelling?: boolean
}) {
  const navigate = useNavigate()
  const progress = job.total_videos > 0 ? (job.processed_videos / job.total_videos) * 100 : 0

  return (
    <div className="p-4 space-y-4">
      {/* Header */}
      <div className="flex items-center justify-between">
        <div>
          <h2 className="text-xl font-semibold font-mono">{job.job_id.slice(0, 8)}</h2>
          <p className="text-sm text-muted-foreground">
            Created {new Date(job.created_at).toLocaleString()}
          </p>
        </div>
        <div className="flex items-center gap-2">
          {(job.status === 'running' || job.status === 'pending') && (
            <Button variant="destructive" size="sm" onClick={onCancel} disabled={isCancelling}>
              {isCancelling ? (
                <Loader2 className="w-4 h-4 mr-1 animate-spin" />
              ) : (
                <X className="w-4 h-4 mr-1" />
              )}
              {isCancelling ? 'Cancelling...' : 'Cancel Job'}
            </Button>
          )}
          {job.status === 'completed' && job.successful.length > 0 && (
            <>
              <Button variant="default" size="sm" onClick={onViewInViewer}>
                <Eye className="w-4 h-4 mr-1" />
                View in Viewer
              </Button>
              <Button variant="outline" size="sm" onClick={onViewResults}>
                <FolderOpen className="w-4 h-4 mr-1" />
                Browse Results
              </Button>
            </>
          )}
          <Button
            variant="outline"
            size="sm"
            onClick={() => navigate('/extract', { state: { jobId: job.job_id } })}
          >
            View in Extract
          </Button>
        </div>
      </div>

      {/* Status Card */}
      <Card>
        <CardHeader className="py-3">
          <CardTitle className="text-sm">Status</CardTitle>
        </CardHeader>
        <CardContent className="space-y-3">
          <div className="flex items-center gap-2">
            {job.status === 'running' && <Loader2 className="w-4 h-4 animate-spin text-blue-500" />}
            {job.status === 'completed' && <CheckCircle className="w-4 h-4 text-green-500" />}
            {job.status === 'failed' && <XCircle className="w-4 h-4 text-red-500" />}
            {job.status === 'cancelled' && <X className="w-4 h-4 text-muted-foreground" />}
            {job.status === 'pending' && <Clock className="w-4 h-4 text-yellow-500" />}
            <span className="font-medium capitalize">{job.status}</span>
          </div>

          {(job.status === 'running' || job.status === 'pending') && (
            <>
              <Progress value={progress} className="h-2" />
              <div className="flex justify-between text-sm text-muted-foreground">
                <span>
                  {job.processed_videos} / {job.total_videos} videos
                </span>
                <span>{Math.round(progress)}%</span>
              </div>
              {job.current_video && (
                <div className="text-sm">
                  <span className="text-muted-foreground">Current: </span>
                  <span className="font-mono">{job.current_video}</span>
                </div>
              )}
              {job.current_stage && (
                <div className="text-sm">
                  <span className="text-muted-foreground">Stage: </span>
                  <span>{job.current_stage}</span>
                </div>
              )}
            </>
          )}
        </CardContent>
      </Card>

      {/* Paths */}
      <Card>
        <CardHeader className="py-3">
          <CardTitle className="text-sm">Paths</CardTitle>
        </CardHeader>
        <CardContent className="space-y-2">
          <div className="flex items-start gap-2">
            <FileVideo className="w-4 h-4 mt-0.5 text-muted-foreground" />
            <div>
              <div className="text-xs text-muted-foreground">Input</div>
              <div className="text-sm font-mono break-all">{job.input_path}</div>
            </div>
          </div>
          <div className="flex items-start gap-2">
            <FolderOutput className="w-4 h-4 mt-0.5 text-muted-foreground" />
            <div>
              <div className="text-xs text-muted-foreground">Output</div>
              <div className="text-sm font-mono break-all">{job.output_root}</div>
            </div>
          </div>
        </CardContent>
      </Card>

      {/* Results */}
      {(job.successful.length > 0 || job.failed.length > 0) && (
        <Card>
          <CardHeader className="py-3">
            <CardTitle className="text-sm">Results</CardTitle>
          </CardHeader>
          <CardContent className="space-y-3">
            {job.successful.length > 0 && (
              <div>
                <div className="flex items-center gap-2 mb-2">
                  <CheckCircle className="w-4 h-4 text-green-500" />
                  <span className="text-sm font-medium">
                    Successful ({job.successful.length})
                  </span>
                </div>
                <div className="max-h-40 overflow-y-auto bg-muted/50 rounded p-2">
                  {job.successful.slice(0, 20).map((path, i) => (
                    <div key={i} className="text-xs font-mono truncate">
                      {path.split('/').pop()}
                    </div>
                  ))}
                  {job.successful.length > 20 && (
                    <div className="text-xs text-muted-foreground">
                      ... and {job.successful.length - 20} more
                    </div>
                  )}
                </div>
              </div>
            )}

            {job.failed.length > 0 && (
              <div>
                <div className="flex items-center gap-2 mb-2">
                  <XCircle className="w-4 h-4 text-red-500" />
                  <span className="text-sm font-medium">Failed ({job.failed.length})</span>
                </div>
                <div className="max-h-40 overflow-y-auto bg-red-500/10 rounded p-2">
                  {job.failed.map((item, i) => (
                    <div key={i} className="text-xs mb-1">
                      <div className="font-mono truncate">{item.path.split('/').pop()}</div>
                      <div className="text-red-500">{item.error}</div>
                    </div>
                  ))}
                </div>
              </div>
            )}
          </CardContent>
        </Card>
      )}

      {/* Stage Errors */}
      {job.stage_errors && Object.keys(job.stage_errors).length > 0 && (
        <Card className="border-red-500/50">
          <CardHeader className="py-3">
            <CardTitle className="text-sm text-red-500">Stage Errors</CardTitle>
          </CardHeader>
          <CardContent>
            {Object.entries(job.stage_errors).map(([stage, error]) => (
              <div key={stage} className="text-sm mb-2">
                <span className="font-medium">{stage}: </span>
                <span className="text-red-500">{error}</span>
              </div>
            ))}
          </CardContent>
        </Card>
      )}

      {/* Job Logs */}
      <JobLogs jobId={job.job_id} isRunning={job.status === 'running' || job.status === 'pending'} />
    </div>
  )
}

function JobLogs({ jobId, isRunning }: { jobId: string; isRunning: boolean }) {
  const [isPaused, setIsPaused] = useState(false)
  const logsRef = useRef<HTMLDivElement>(null)
  const [autoScroll, setAutoScroll] = useState(true)

  const { data: logsData, isLoading, refetch } = useQuery({
    queryKey: ['job-logs', jobId],
    queryFn: () => api.getExtractionLogs(jobId, 0, 500),
    refetchInterval: isRunning && !isPaused ? 2000 : false,
    enabled: !!jobId,
  })

  // Auto-scroll to bottom when new logs arrive
  useEffect(() => {
    if (autoScroll && logsRef.current && !isPaused) {
      logsRef.current.scrollTop = logsRef.current.scrollHeight
    }
  }, [logsData, autoScroll, isPaused])

  const handleDownload = () => {
    if (!logsData?.logs) return
    const content = logsData.logs.join('\n')
    const blob = new Blob([content], { type: 'text/plain' })
    const url = URL.createObjectURL(blob)
    const a = document.createElement('a')
    a.href = url
    a.download = `job-${jobId.slice(0, 8)}-logs.txt`
    a.click()
    URL.revokeObjectURL(url)
  }

  const getLogColor = (log: string) => {
    if (log.includes('[ERROR]')) return 'text-red-400'
    if (log.includes('[WARNING]')) return 'text-yellow-400'
    if (log.includes('[INFO]')) return 'text-blue-400'
    return 'text-muted-foreground'
  }

  return (
    <Card>
      <CardHeader className="py-3">
        <div className="flex items-center justify-between">
          <CardTitle className="text-sm flex items-center gap-2">
            <Terminal className="w-4 h-4" />
            Job Logs
          </CardTitle>
          <div className="flex items-center gap-1">
            <Button
              variant="ghost"
              size="icon"
              className="h-6 w-6"
              onClick={() => refetch()}
              title="Refresh"
            >
              <RefreshCw className={cn('w-3 h-3', isLoading && 'animate-spin')} />
            </Button>
            {isRunning && (
              <Button
                variant="ghost"
                size="icon"
                className="h-6 w-6"
                onClick={() => setIsPaused(!isPaused)}
                title={isPaused ? 'Resume' : 'Pause'}
              >
                {isPaused ? <Play className="w-3 h-3" /> : <Pause className="w-3 h-3" />}
              </Button>
            )}
            <Button
              variant="ghost"
              size="icon"
              className="h-6 w-6"
              onClick={handleDownload}
              title="Download logs"
              disabled={!logsData?.logs?.length}
            >
              <Download className="w-3 h-3" />
            </Button>
          </div>
        </div>
      </CardHeader>
      <CardContent>
        <div
          ref={logsRef}
          className="bg-zinc-900 rounded p-3 font-mono text-xs h-64 overflow-y-auto"
        >
          {isLoading && !logsData ? (
            <div className="flex items-center justify-center h-full text-muted-foreground">
              <Loader2 className="w-5 h-5 animate-spin mr-2" />
              Loading logs...
            </div>
          ) : logsData?.logs?.length === 0 ? (
            <div className="flex items-center justify-center h-full text-muted-foreground">
              No logs available yet
            </div>
          ) : (
            logsData?.logs?.map((log, i) => (
              <div key={i} className={cn('py-0.5', getLogColor(log))}>
                {log}
              </div>
            ))
          )}
        </div>
        <div className="flex items-center justify-between mt-2 text-xs text-muted-foreground">
          <span>
            {logsData?.total || 0} entries
            {isPaused && ' (paused)'}
          </span>
          <label className="flex items-center gap-1 cursor-pointer">
            <input
              type="checkbox"
              checked={autoScroll}
              onChange={(e) => setAutoScroll(e.target.checked)}
              className="w-3 h-3"
            />
            Auto-scroll
          </label>
        </div>
      </CardContent>
    </Card>
  )
}

export default Jobs
