import { useEffect, useState, useMemo, Component, ReactNode } from 'react'
import { useNavigate } from 'react-router-dom'
import { useQuery, useQueryClient } from '@tanstack/react-query'
import {
  Upload,
  Database,
  Search,
  Fingerprint,
  BarChart3,
  Download,
  Activity,
  Cpu,
  Wifi,
  WifiOff,
  Clock,
  X,
  ChevronRight,
  AlertCircle,
  CheckCircle,
  Loader2,
  Eye,
  FileVideo,
  History,
  Layers,
  RefreshCw,
  Link2,
  CheckCircle2,
} from 'lucide-react'
import { Card, CardContent, CardHeader, CardTitle } from '@/components/ui/Card'
import { Button } from '@/components/ui/Button'
import { Progress } from '@/components/ui/Progress'
import { Tooltip } from '@/components/ui/Tooltip'
import { Dialog, DialogContent, DialogHeader, DialogTitle } from '@/components/ui/Dialog'
import { useExtractionJobs, useCancelExtraction } from '@/hooks'
import { DatasetConnectionWizard } from '@/components/DatasetConnectionWizard'
import { useAppStore } from '@/stores/appStore'
import { formatFileSize } from '@/lib/utils'
import * as api from '@/api'

// Error Boundary Component
interface ErrorBoundaryProps {
  children: ReactNode
  fallback?: ReactNode
}

interface ErrorBoundaryState {
  hasError: boolean
  error?: Error
}

class ErrorBoundary extends Component<ErrorBoundaryProps, ErrorBoundaryState> {
  constructor(props: ErrorBoundaryProps) {
    super(props)
    this.state = { hasError: false }
  }

  static getDerivedStateFromError(error: Error): ErrorBoundaryState {
    return { hasError: true, error }
  }

  render() {
    if (this.state.hasError) {
      return this.props.fallback || (
        <Card className="border-destructive">
          <CardContent className="py-8 text-center">
            <AlertCircle className="w-12 h-12 mx-auto mb-4 text-destructive" />
            <h3 className="font-semibold text-lg mb-2">Component Error</h3>
            <p className="text-muted-foreground text-sm mb-4 font-mono">
              {this.state.error?.message || 'An unexpected error occurred'}
            </p>
            <Button onClick={() => this.setState({ hasError: false })}>
              Retry
            </Button>
          </CardContent>
        </Card>
      )
    }

    return this.props.children
  }
}

// Recent activity storage
interface RecentItem {
  id: string
  type: 'dataset' | 'sample' | 'search'
  title: string
  subtitle?: string
  timestamp: number
  path?: string
}

function getRecentActivity(): RecentItem[] {
  try {
    const stored = localStorage.getItem('vltk-recent-activity')
    return stored ? JSON.parse(stored) : []
  } catch {
    return []
  }
}

export function addRecentActivity(item: Omit<RecentItem, 'timestamp'>) {
  const recent = getRecentActivity()
  const updated = [
    { ...item, timestamp: Date.now() },
    ...recent.filter(r => r.id !== item.id),
  ].slice(0, 20)
  localStorage.setItem('vltk-recent-activity', JSON.stringify(updated))
}

// Type for API info response
interface ApiInfoResponse {
  cuda_available?: boolean
  cuda_device?: string
  version?: string
  [key: string]: unknown
}

export function Dashboard() {
  const navigate = useNavigate()
  const queryClient = useQueryClient()
  const { data: jobs, isLoading: jobsLoading, refetch: refetchJobs } = useExtractionJobs()
  const cancelJob = useCancelExtraction()

  const [recentActivity, setRecentActivity] = useState<RecentItem[]>([])
  const [showConnectionWizard, setShowConnectionWizard] = useState(false)
  const [datasetToConnect, setDatasetToConnect] = useState<string | null>(null)

  // Get workspace data from app store
  const { dataSource, clearDataSource } = useAppStore()

  // Load recent activity on mount
  useEffect(() => {
    setRecentActivity(getRecentActivity())
  }, [])

  // API health check with latency measurement
  const [apiLatency, setApiLatency] = useState<number | null>(null)
  const { isError: apiError, isLoading: apiLoading, refetch: refetchHealth } = useQuery({
    queryKey: ['api-health'],
    queryFn: async () => {
      const start = performance.now()
      const result = await api.healthCheck()
      setApiLatency(Math.round(performance.now() - start))
      return result
    },
    refetchInterval: 30000,
    staleTime: 25000,
    retry: 1,
  })

  // GPU availability check
  const { data: gpuStatus } = useQuery<ApiInfoResponse>({
    queryKey: ['gpu-status'],
    queryFn: api.getApiInfo as () => Promise<ApiInfoResponse>,
    staleTime: 60000,
    retry: false,
  })

  // Dataset list
  const { data: datasets, isLoading: datasetsLoading, refetch: refetchDatasets } = useQuery({
    queryKey: ['datasets'],
    queryFn: api.listDatasets,
    staleTime: 5 * 60 * 1000,
  })

  // User-connected datasets
  const { data: connections, refetch: refetchConnections } = useQuery({
    queryKey: ['dataset-connections'],
    queryFn: api.listDatasetConnections,
    staleTime: 5 * 60 * 1000,
  })

  const runningJobs = jobs?.filter(j => j.status === 'running' || j.status === 'pending') || []
  const completedJobs = jobs?.filter(j => j.status === 'completed') || []

  // Stats calculation
  const indexedDatasets = datasets?.filter(d => d.total_samples > 0).length || 0
  const totalSamples = datasets?.reduce((sum, d) => sum + d.total_samples, 0) || 0

  const handleCancelJob = async (jobId: string) => {
    try {
      await cancelJob.mutateAsync(jobId)
    } catch (error) {
      console.error('Failed to cancel job:', error)
    }
  }

  return (
    <ErrorBoundary>
      <div className="p-4 max-w-[1600px] mx-auto space-y-4">
        {/* Header */}
        <div className="flex items-center justify-between mb-6 pb-4 border-b border-border">
          <div>
            <h1 className="text-2xl font-bold tracking-tight">VLT Dashboard</h1>
            <p className="text-sm text-muted-foreground">
              Visual Language Toolkit - Research Workspace
            </p>
          </div>
          <Button
            variant="outline"
            size="sm"
            onClick={() => {
              refetchHealth()
              refetchJobs()
              queryClient.invalidateQueries({ queryKey: ['datasets'] })
            }}
            className="rounded-none"
          >
            <RefreshCw className="w-4 h-4 mr-2" />
            Refresh
          </Button>
        </div>

        {/* System Status Panel */}
        <Card className="rounded-none border-2">
          <CardHeader className="py-3 px-4 border-b">
            <CardTitle className="text-sm font-semibold flex items-center gap-2">
              <Activity className="w-4 h-4" />
              SYSTEM STATUS
            </CardTitle>
          </CardHeader>
          <CardContent className="p-0">
            <div className="grid grid-cols-2 md:grid-cols-4 divide-x">
              <StatusItem
                icon={apiError ? WifiOff : Wifi}
                label="API Connection"
                value={apiLoading ? 'Checking...' : apiError ? 'Disconnected' : 'Connected'}
                subvalue={apiLatency ? `${apiLatency}ms` : undefined}
                status={apiLoading ? 'loading' : apiError ? 'error' : 'success'}
              />
              <StatusItem
                icon={Cpu}
                label="GPU"
                value={gpuStatus?.cuda_available ? 'Available' : 'CPU Only'}
                subvalue={gpuStatus?.cuda_device || undefined}
                status={gpuStatus?.cuda_available ? 'success' : 'warning'}
              />
              <StatusItem
                icon={Database}
                label="Indexed Datasets"
                value={datasetsLoading ? '...' : String(indexedDatasets)}
                subvalue={`${totalSamples.toLocaleString()} samples`}
                status="neutral"
              />
              <StatusItem
                icon={Loader2}
                label="Active Jobs"
                value={jobsLoading ? '...' : String(runningJobs.length)}
                subvalue={runningJobs.length > 0 ? 'Running' : 'Idle'}
                status={runningJobs.length > 0 ? 'active' : 'neutral'}
              />
            </div>
          </CardContent>
        </Card>

        {/* Quick Actions Grid */}
        <div>
          <h2 className="text-sm font-semibold text-muted-foreground mb-3 tracking-wide">
            QUICK ACTIONS
          </h2>
          <div className="grid grid-cols-2 sm:grid-cols-3 md:grid-cols-4 lg:grid-cols-6 gap-3 md:gap-4">
            <QuickAction
              icon={Upload}
              label="Start Extraction"
              description="Extract poses from videos"
              onClick={() => navigate('/extract')}
              badge={runningJobs.length > 0 ? runningJobs.length : undefined}
            />
            <QuickAction
              icon={Database}
              label="Browse Dataset"
              description="Explore dataset samples"
              onClick={() => navigate('/datasets')}
            />
            <QuickAction
              icon={Search}
              label="Search Concordance"
              description="KWIC gloss search"
              onClick={() => navigate('/analysis?tab=concordance')}
            />
            <QuickAction
              icon={Fingerprint}
              label="Find Similar"
              description="Similarity search"
              onClick={() => navigate('/analysis?tab=similarity')}
            />
            <QuickAction
              icon={BarChart3}
              label="N-gram Analysis"
              description="Sequence patterns"
              onClick={() => navigate('/analysis?tab=ngrams')}
            />
            <QuickAction
              icon={Download}
              label="Export Data"
              description="Export annotations"
              onClick={() => navigate('/export')}
            />
          </div>
        </div>

        {/* Workspace Videos Section - Show when there are uploaded videos */}
        {dataSource.type === 'uploaded' && dataSource.videos.length > 0 && (
          <div>
            <h2 className="text-sm font-semibold text-muted-foreground mb-2 tracking-wide flex items-center justify-between">
              <span className="flex items-center gap-2">
                <FileVideo className="w-4 h-4" />
                WORKSPACE ({dataSource.videos.length} videos)
              </span>
              <div className="flex items-center gap-2">
                <Button
                  variant="ghost"
                  size="sm"
                  onClick={() => navigate('/extract')}
                  className="h-6 text-xs rounded-none"
                >
                  Extract Features <ChevronRight className="w-3 h-3 ml-1" />
                </Button>
                <Button
                  variant="ghost"
                  size="sm"
                  onClick={() => clearDataSource()}
                  className="h-6 text-xs rounded-none text-red-500 hover:text-red-600"
                >
                  Clear
                </Button>
              </div>
            </h2>
            <div className="grid grid-cols-4 gap-2">
              {dataSource.videos.slice(0, 8).map((video) => (
                <Card
                  key={video.path}
                  className="rounded-none border hover:border-primary/50 transition-colors cursor-pointer"
                  onClick={() => navigate(`/viewer?video=${encodeURIComponent(video.path)}`)}
                >
                  <CardContent className="p-3">
                    <div className="flex items-center gap-2 mb-2">
                      <div className="w-8 h-8 bg-blue-500/10 flex items-center justify-center">
                        <FileVideo className="w-4 h-4 text-blue-500" />
                      </div>
                      <div className="flex-1 min-w-0">
                        <p className="text-sm font-mono truncate">{video.name}</p>
                        <p className="text-xs text-muted-foreground">
                          {video.size_mb ? formatFileSize(video.size_mb * 1024 * 1024) : 'Unknown size'}
                        </p>
                      </div>
                    </div>
                    <div className="flex gap-1">
                      <Button
                        variant="outline"
                        size="sm"
                        onClick={(e) => {
                          e.stopPropagation()
                          navigate(`/viewer?video=${encodeURIComponent(video.path)}`)
                        }}
                        className="flex-1 h-6 text-xs rounded-none"
                      >
                        <Eye className="w-3 h-3 mr-1" />
                        View
                      </Button>
                      <Button
                        variant="outline"
                        size="sm"
                        onClick={(e) => {
                          e.stopPropagation()
                          navigate('/extract')
                        }}
                        className="flex-1 h-6 text-xs rounded-none"
                      >
                        <Fingerprint className="w-3 h-3 mr-1" />
                        Extract
                      </Button>
                    </div>
                  </CardContent>
                </Card>
              ))}
              {dataSource.videos.length > 8 && (
                <Card
                  className="rounded-none border border-dashed hover:border-primary/50 transition-colors cursor-pointer flex items-center justify-center"
                  onClick={() => navigate('/extract')}
                >
                  <CardContent className="p-3 text-center">
                    <p className="text-sm text-muted-foreground">
                      +{dataSource.videos.length - 8} more videos
                    </p>
                    <p className="text-xs text-primary">View all</p>
                  </CardContent>
                </Card>
              )}
            </div>
          </div>
        )}

        {/* Main Content Grid */}
        <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
          {/* Active Jobs Panel */}
          <Card className="col-span-2 rounded-none border-2">
            <CardHeader className="py-3 px-4 border-b flex flex-row items-center justify-between">
              <CardTitle className="text-sm font-semibold flex items-center gap-2">
                <Layers className="w-4 h-4" />
                ACTIVE JOBS
              </CardTitle>
              <Button
                variant="ghost"
                size="sm"
                onClick={() => navigate('/jobs')}
                className="h-6 text-xs rounded-none"
              >
                View All <ChevronRight className="w-3 h-3 ml-1" />
              </Button>
            </CardHeader>
            <CardContent className="p-0">
              {jobsLoading ? (
                <div className="p-8 text-center text-muted-foreground">
                  <Loader2 className="w-6 h-6 mx-auto mb-2 animate-spin" />
                  Loading jobs...
                </div>
              ) : runningJobs.length === 0 ? (
                <div className="p-8 text-center text-muted-foreground">
                  <Activity className="w-8 h-8 mx-auto mb-2 opacity-50" />
                  <p className="text-sm">No active jobs</p>
                  <Button
                    variant="outline"
                    size="sm"
                    onClick={() => navigate('/extract')}
                    className="mt-3 rounded-none"
                  >
                    Start Extraction
                  </Button>
                </div>
              ) : (
                <div className="divide-y">
                  {runningJobs.map((job) => (
                    <JobRow
                      key={job.job_id}
                      job={job}
                      onCancel={() => handleCancelJob(job.job_id)}
                      onViewDetails={() => navigate(`/jobs/${job.job_id}`)}
                    />
                  ))}
                </div>
              )}
            </CardContent>
          </Card>

          {/* Recent Activity Panel */}
          <Card className="rounded-none border-2">
            <CardHeader className="py-3 px-4 border-b">
              <CardTitle className="text-sm font-semibold flex items-center gap-2">
                <History className="w-4 h-4" />
                RECENT ACTIVITY
              </CardTitle>
            </CardHeader>
            <CardContent className="p-0 max-h-[300px] overflow-y-auto">
              {recentActivity.length === 0 ? (
                <div className="p-6 text-center text-muted-foreground">
                  <Clock className="w-6 h-6 mx-auto mb-2 opacity-50" />
                  <p className="text-sm">No recent activity</p>
                </div>
              ) : (
                <div className="divide-y">
                  {recentActivity.slice(0, 10).map((item) => (
                    <RecentActivityRow
                      key={item.id}
                      item={item}
                      onClick={() => {
                        if (item.path) navigate(item.path)
                      }}
                    />
                  ))}
                </div>
              )}
            </CardContent>
          </Card>
        </div>

        {/* Dataset Overview */}
        <div>
          <h2 className="text-sm font-semibold text-muted-foreground mb-2 tracking-wide flex items-center justify-between">
            DATASET OVERVIEW
            <Button
              variant="ghost"
              size="sm"
              onClick={() => navigate('/datasets')}
              className="h-6 text-xs rounded-none"
            >
              Browse All <ChevronRight className="w-3 h-3 ml-1" />
            </Button>
          </h2>
          {datasetsLoading ? (
            <div className="grid grid-cols-4 gap-2">
              {[1, 2, 3, 4].map((i) => (
                <Card key={i} className="rounded-none border animate-pulse">
                  <CardContent className="p-4">
                    <div className="h-4 bg-muted w-24 mb-2" />
                    <div className="h-3 bg-muted w-16" />
                  </CardContent>
                </Card>
              ))}
            </div>
          ) : datasets && datasets.length > 0 ? (
            <div className="grid grid-cols-4 gap-2">
              {datasets.slice(0, 8).map((dataset) => {
                // Check if this dataset has a connection configured
                const isUserDataset = dataset.name.startsWith('user:')
                const baseName = isUserDataset ? dataset.name.replace('user:', '') : dataset.name
                const isConnected = isUserDataset || !!(connections && connections[baseName] !== undefined)

                return (
                  <DatasetCard
                    key={dataset.name}
                    dataset={dataset}
                    isConnected={isConnected}
                    onBrowse={() => {
                      addRecentActivity({
                        id: `dataset-${dataset.name}`,
                        type: 'dataset',
                        title: baseName,
                        subtitle: `${dataset.total_samples.toLocaleString()} samples`,
                        path: `/datasets/${dataset.name}`,
                      })
                      navigate(`/datasets/${dataset.name}`)
                    }}
                    onAnalyze={() => {
                      navigate(`/analysis?dataset=${dataset.name}`)
                    }}
                    onConnect={() => {
                      setDatasetToConnect(baseName)
                      setShowConnectionWizard(true)
                    }}
                  />
                )
              })}
            </div>
          ) : (
            <Card className="rounded-none border-dashed">
              <CardContent className="py-8 text-center">
                <Database className="w-10 h-10 mx-auto mb-3 text-muted-foreground opacity-50" />
                <p className="text-sm text-muted-foreground mb-3">
                  No datasets configured
                </p>
                <Button
                  variant="outline"
                  size="sm"
                  onClick={() => navigate('/data')}
                  className="rounded-none"
                >
                  Configure Data Source
                </Button>
              </CardContent>
            </Card>
          )}
        </div>

        {/* Completed Jobs (if any recent) */}
        {completedJobs.length > 0 && (
          <div>
            <h2 className="text-sm font-semibold text-muted-foreground mb-2 tracking-wide">
              COMPLETED JOBS
            </h2>
            <Card className="rounded-none border">
              <CardContent className="p-0">
                <div className="divide-y">
                  {completedJobs.slice(0, 3).map((job) => (
                    <div
                      key={job.job_id}
                      className="px-4 py-3 flex items-center justify-between hover:bg-muted/50 cursor-pointer"
                      onClick={() => navigate(`/jobs/${job.job_id}`)}
                    >
                      <div className="flex items-center gap-3">
                        <CheckCircle className="w-4 h-4 text-green-500" />
                        <div>
                          <p className="text-sm font-medium font-mono">
                            {job.input_path.split('/').pop()}
                          </p>
                          <p className="text-xs text-muted-foreground">
                            {job.successful.length} videos processed
                          </p>
                        </div>
                      </div>
                      <div className="text-xs text-muted-foreground font-mono">
                        {job.completed_at
                          ? new Date(job.completed_at).toLocaleString()
                          : ''}
                      </div>
                    </div>
                  ))}
                </div>
              </CardContent>
            </Card>
          </div>
        )}
      </div>

      {/* Dataset Connection Wizard Modal */}
      <Dialog open={showConnectionWizard} onOpenChange={setShowConnectionWizard}>
        <DialogContent className="max-w-lg">
          <DialogHeader>
            <DialogTitle>
              Connect Dataset{datasetToConnect ? `: ${datasetToConnect}` : ''}
            </DialogTitle>
          </DialogHeader>
          <DatasetConnectionWizard
            initialName={datasetToConnect || undefined}
            onComplete={() => {
              setShowConnectionWizard(false)
              setDatasetToConnect(null)
              // Refresh both queries
              refetchConnections()
              refetchDatasets()
            }}
            onCancel={() => {
              setShowConnectionWizard(false)
              setDatasetToConnect(null)
            }}
          />
        </DialogContent>
      </Dialog>
    </ErrorBoundary>
  )
}

// Status Item Component
function StatusItem({
  icon: Icon,
  label,
  value,
  subvalue,
  status,
}: {
  icon: React.ComponentType<{ className?: string }>
  label: string
  value: string
  subvalue?: string
  status: 'success' | 'error' | 'warning' | 'loading' | 'neutral' | 'active'
}) {
  const statusColors = {
    success: 'text-green-500',
    error: 'text-red-500',
    warning: 'text-yellow-500',
    loading: 'text-muted-foreground animate-pulse',
    neutral: 'text-muted-foreground',
    active: 'text-blue-500',
  }

  const dotColors = {
    success: 'bg-green-500',
    error: 'bg-red-500',
    warning: 'bg-yellow-500',
    loading: 'bg-muted-foreground animate-pulse',
    neutral: 'bg-muted-foreground',
    active: 'bg-blue-500 animate-pulse',
  }

  return (
    <div className="px-5 py-4 flex items-center gap-3">
      <Icon className={`w-5 h-5 ${statusColors[status]}`} />
      <div className="flex-1 min-w-0">
        <p className="text-xs text-muted-foreground uppercase tracking-wide">
          {label}
        </p>
        <div className="flex items-center gap-2">
          <span className={`w-2 h-2 rounded-full ${dotColors[status]}`} />
          <span className="text-sm font-semibold font-mono truncate">
            {value}
          </span>
          {subvalue && (
            <span className="text-xs text-muted-foreground font-mono">
              {subvalue}
            </span>
          )}
        </div>
      </div>
    </div>
  )
}

// Quick Action Component
function QuickAction({
  icon: Icon,
  label,
  description,
  onClick,
  badge,
}: {
  icon: React.ComponentType<{ className?: string }>
  label: string
  description: string
  onClick: () => void
  badge?: number
}) {
  return (
    <Card
      className="rounded-none border cursor-pointer hover:bg-muted/50 hover:border-primary/50 transition-colors"
      onClick={onClick}
    >
      <CardContent className="p-4">
        <div className="flex items-start justify-between mb-3">
          <Icon className="w-5 h-5 text-primary" />
          {badge !== undefined && badge > 0 && (
            <span className="px-1.5 py-0.5 text-[10px] font-mono bg-blue-500/20 text-blue-400 border border-blue-500/30">
              {badge}
            </span>
          )}
        </div>
        <p className="text-sm font-semibold truncate">{label}</p>
        <p className="text-xs text-muted-foreground truncate">{description}</p>
      </CardContent>
    </Card>
  )
}

// Job Row Component
function JobRow({
  job,
  onCancel,
  onViewDetails,
}: {
  job: {
    job_id: string
    status: string
    total_videos: number
    processed_videos: number
    current_video?: string
    current_stage?: string
    input_path: string
  }
  onCancel: () => void
  onViewDetails: () => void
}) {
  const progress = (job.processed_videos / job.total_videos) * 100

  return (
    <div className="px-4 py-3">
      <div className="flex items-center justify-between mb-2">
        <div className="flex items-center gap-2">
          <div className="w-2 h-2 rounded-full bg-blue-500 animate-pulse" />
          <span className="text-sm font-medium font-mono truncate max-w-[300px]">
            {job.input_path.split('/').pop()}
          </span>
          <span className="text-xs px-1.5 py-0.5 bg-muted font-mono">
            {job.status}
          </span>
        </div>
        <div className="flex items-center gap-2">
          <span className="text-xs text-muted-foreground font-mono">
            {job.processed_videos}/{job.total_videos}
          </span>
          <Tooltip content="View details">
            <Button
              variant="ghost"
              size="sm"
              onClick={(e) => {
                e.stopPropagation()
                onViewDetails()
              }}
              className="h-6 w-6 p-0 rounded-none"
            >
              <Eye className="w-3 h-3" />
            </Button>
          </Tooltip>
          <Tooltip content="Cancel job">
            <Button
              variant="ghost"
              size="sm"
              onClick={(e) => {
                e.stopPropagation()
                onCancel()
              }}
              className="h-6 w-6 p-0 rounded-none text-red-500 hover:text-red-600"
            >
              <X className="w-3 h-3" />
            </Button>
          </Tooltip>
        </div>
      </div>
      <Progress value={progress} className="h-1 rounded-none" />
      <div className="flex items-center justify-between mt-1">
        <span className="text-xs text-muted-foreground font-mono truncate max-w-[400px]">
          {job.current_stage || 'Initializing...'} - {job.current_video || ''}
        </span>
        <span className="text-xs text-muted-foreground font-mono">
          {Math.round(progress)}%
        </span>
      </div>
    </div>
  )
}

// Recent Activity Row Component
function RecentActivityRow({
  item,
  onClick,
}: {
  item: RecentItem
  onClick: () => void
}) {
  const icons = {
    dataset: Database,
    sample: FileVideo,
    search: Search,
  }
  const Icon = icons[item.type]

  const timeAgo = useMemo(() => {
    const diff = Date.now() - item.timestamp
    const minutes = Math.floor(diff / 60000)
    if (minutes < 1) return 'Just now'
    if (minutes < 60) return `${minutes}m ago`
    const hours = Math.floor(minutes / 60)
    if (hours < 24) return `${hours}h ago`
    const days = Math.floor(hours / 24)
    return `${days}d ago`
  }, [item.timestamp])

  return (
    <div
      className="px-3 py-2 flex items-center gap-3 hover:bg-muted/50 cursor-pointer"
      onClick={onClick}
    >
      <Icon className="w-4 h-4 text-muted-foreground flex-shrink-0" />
      <div className="flex-1 min-w-0">
        <p className="text-sm font-medium truncate">{item.title}</p>
        {item.subtitle && (
          <p className="text-xs text-muted-foreground truncate">{item.subtitle}</p>
        )}
      </div>
      <span className="text-[10px] text-muted-foreground font-mono flex-shrink-0">
        {timeAgo}
      </span>
    </div>
  )
}

// Dataset Card Component
function DatasetCard({
  dataset,
  isConnected,
  onBrowse,
  onAnalyze,
  onConnect,
}: {
  dataset: {
    name: string
    total_samples: number
    languages: string[]
    tasks: string[]
    splits: string[]
  }
  isConnected: boolean
  onBrowse: () => void
  onAnalyze: () => void
  onConnect: () => void
}) {
  // Check if this is a user-connected dataset (prefixed with "user:")
  const isUserDataset = dataset.name.startsWith('user:')
  const displayName = isUserDataset ? dataset.name.replace('user:', '') : dataset.name

  return (
    <Card className="rounded-none border hover:border-primary/50 transition-colors">
      <CardContent className="p-3">
        <div className="flex items-start justify-between mb-2">
          <div className="flex items-center gap-1.5 min-w-0">
            <h3 className="font-semibold text-sm truncate">{displayName}</h3>
            {(isConnected || isUserDataset) && (
              <Tooltip content="Connected">
                <CheckCircle2 className="w-3.5 h-3.5 text-green-500 flex-shrink-0" />
              </Tooltip>
            )}
          </div>
          <span className="text-[10px] px-1.5 py-0.5 bg-muted font-mono flex-shrink-0">
            {dataset.languages.join(', ') || 'SL'}
          </span>
        </div>
        <div className="space-y-1 mb-3">
          <div className="flex items-center justify-between text-xs">
            <span className="text-muted-foreground">Samples</span>
            <span className="font-mono">{dataset.total_samples.toLocaleString()}</span>
          </div>
          <div className="flex items-center justify-between text-xs">
            <span className="text-muted-foreground">Splits</span>
            <span className="font-mono">{dataset.splits.length}</span>
          </div>
        </div>
        <div className="flex gap-1">
          {isConnected || isUserDataset ? (
            <>
              <Button
                variant="outline"
                size="sm"
                onClick={(e) => {
                  e.stopPropagation()
                  onBrowse()
                }}
                className="flex-1 h-7 text-xs rounded-none"
              >
                Browse
              </Button>
              <Button
                variant="outline"
                size="sm"
                onClick={(e) => {
                  e.stopPropagation()
                  onAnalyze()
                }}
                className="flex-1 h-7 text-xs rounded-none"
              >
                Analyze
              </Button>
            </>
          ) : (
            <Button
              variant="outline"
              size="sm"
              onClick={(e) => {
                e.stopPropagation()
                onConnect()
              }}
              className="flex-1 h-7 text-xs rounded-none"
            >
              <Link2 className="w-3 h-3 mr-1" />
              Connect
            </Button>
          )}
        </div>
      </CardContent>
    </Card>
  )
}
