import { useState, useMemo, memo, Component, ReactNode } from 'react'
import { useNavigate, Link } from 'react-router-dom'
import { useQuery, useQueryClient } from '@tanstack/react-query'
import {
  Upload,
  Database,
  BarChart3,
  Activity,
  Cpu,
  Wifi,
  WifiOff,
  Clock,
  ChevronRight,
  AlertCircle,
  CheckCircle,
  Loader2,
  Eye,
  FileVideo,
  Layers,
  RefreshCw,
  BookOpen,
  FileSearch,
  Hash,
  Link2,
  GitCompare,
  Scissors,
  FolderOpen,
  ListChecks,
  LayoutGrid,
  type LucideIcon,
} from 'lucide-react'
import { Card, CardContent, CardHeader, CardTitle } from '@/components/ui/Card'
import { Button } from '@/components/ui/Button'
import { Tooltip } from '@/components/ui/Tooltip'
import { DatasetConnectionStatus } from '@/components/DatasetConnectionStatus'
import { GlossSearch } from '@/components/GlossSearch'
import { useExtractionJobs } from '@/hooks'
import { useAppStore } from '@/stores/appStore'
import * as api from '@/api'
import { queryKeys } from '@/api/queryKeys'
import { cn } from '@/lib/utils'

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

// Type for API info response
interface ApiInfoResponse {
  cuda_available?: boolean
  cuda_device?: string
  version?: string
  [key: string]: unknown
}

// ============================================================================
// Tool Card Component (from Tools.tsx pattern)
// ============================================================================

interface ToolCardProps {
  icon: LucideIcon
  title: string
  description: string
  href: string
  status?: 'available' | 'beta' | 'soon'
  badge?: string | number
  color?: string
}

const ToolCard = memo(function ToolCard({ icon: Icon, title, description, href, status = 'available', badge, color = 'text-primary' }: ToolCardProps) {
  const navigate = useNavigate()
  const isAvailable = status === 'available' || status === 'beta'

  return (
    <Card
      className={cn(
        'group transition-all rounded-none',
        isAvailable && 'cursor-pointer hover:border-primary/50',
        !isAvailable && 'opacity-60 cursor-not-allowed'
      )}
      onClick={() => isAvailable && navigate(href)}
    >
      <CardContent className="p-4">
        <div className="flex items-start justify-between mb-3">
          <div className={cn(
            'p-2.5 transition-colors',
            isAvailable ? 'bg-primary/10 group-hover:bg-primary/20' : 'bg-muted'
          )}>
            <Icon className={cn(
              'w-5 h-5',
              isAvailable ? color : 'text-muted-foreground'
            )} />
          </div>
          <div className="flex items-center gap-2">
            {badge !== undefined && (
              <span className="px-1.5 py-0.5 text-[10px] font-mono bg-blue-500/20 text-blue-400 border border-blue-500/30">
                {badge}
              </span>
            )}
            {status === 'beta' && (
              <span className="text-[10px] font-medium bg-amber-500/20 text-amber-500 px-2 py-0.5">
                BETA
              </span>
            )}
            {status === 'soon' && (
              <span className="text-[10px] font-medium bg-muted text-muted-foreground px-2 py-0.5">
                SOON
              </span>
            )}
          </div>
        </div>
        <h3 className="font-semibold text-sm mb-1">{title}</h3>
        <p className="text-xs text-muted-foreground line-clamp-2">{description}</p>
      </CardContent>
    </Card>
  )
})

// ============================================================================
// Section Header Component
// ============================================================================

const SectionHeader = memo(function SectionHeader({ title, action }: { title: string; action?: { label: string; href: string } }) {
  return (
    <div className="flex items-center justify-between mb-3">
      <h2 className="text-sm font-semibold text-muted-foreground tracking-wide uppercase">{title}</h2>
      {action && (
        <Link
          to={action.href}
          className="text-xs text-primary hover:underline flex items-center gap-1"
        >
          {action.label}
          <ChevronRight className="w-3 h-3" />
        </Link>
      )}
    </div>
  )
})

// ============================================================================
// Compact Status Panel
// ============================================================================

const CompactStatusPanel = memo(function CompactStatusPanel({
  apiStatus,
  gpuStatus,
  runningJobs,
}: {
  apiStatus: { loading: boolean; error: boolean; latency: number | null }
  gpuStatus: ApiInfoResponse | undefined
  runningJobs: number
}) {
  return (
    <div className="flex items-center gap-4 text-xs">
      <Tooltip content={apiStatus.loading ? 'Checking...' : apiStatus.error ? 'Disconnected' : `Connected (${apiStatus.latency}ms)`}>
        <div className="flex items-center gap-1.5">
          {apiStatus.loading ? (
            <Loader2 className="w-3.5 h-3.5 animate-spin text-muted-foreground" />
          ) : apiStatus.error ? (
            <WifiOff className="w-3.5 h-3.5 text-red-500" />
          ) : (
            <Wifi className="w-3.5 h-3.5 text-green-500" />
          )}
          <span className="text-muted-foreground">API</span>
        </div>
      </Tooltip>

      <div className="w-px h-4 bg-border" />

      <Tooltip content={gpuStatus?.cuda_available ? gpuStatus.cuda_device || 'GPU Available' : 'CPU Only'}>
        <div className="flex items-center gap-1.5">
          <Cpu className={cn('w-3.5 h-3.5', gpuStatus?.cuda_available ? 'text-green-500' : 'text-yellow-500')} />
          <span className="text-muted-foreground">
            {gpuStatus?.cuda_available ? 'GPU' : 'CPU'}
          </span>
        </div>
      </Tooltip>

      {runningJobs > 0 && (
        <>
          <div className="w-px h-4 bg-border" />
          <Link to="/jobs" className="flex items-center gap-1.5 text-orange-500 hover:text-orange-400">
            <Activity className="w-3.5 h-3.5 animate-pulse" />
            <span>{runningJobs} running</span>
          </Link>
        </>
      )}
    </div>
  )
})

// ============================================================================
// Main Dashboard Component
// ============================================================================

export function Dashboard() {
  const navigate = useNavigate()
  const queryClient = useQueryClient()
  const { data: jobs, isLoading: jobsLoading, refetch: refetchJobs } = useExtractionJobs()

  // Get workspace data from app store
  const { dataSource, recentItems } = useAppStore()

  // API health check with latency measurement (using standardized query key)
  const [apiLatency, setApiLatency] = useState<number | null>(null)
  const { isError: apiError, isLoading: apiLoading, refetch: refetchHealth } = useQuery({
    queryKey: queryKeys.health.api,
    queryFn: async () => {
      const start = performance.now()
      const result = await api.healthCheck()
      setApiLatency(Math.round(performance.now() - start))
      return result
    },
    refetchInterval: 60000,  // Increased from 30s - health checks don't need to be frequent
    staleTime: 55000,
    retry: 1,
  })

  // GPU availability check (using standardized query key)
  const { data: gpuStatus } = useQuery<ApiInfoResponse>({
    queryKey: queryKeys.health.gpu,
    queryFn: api.getApiInfo as () => Promise<ApiInfoResponse>,
    staleTime: 5 * 60 * 1000,  // GPU rarely changes - 5 min
    retry: false,
  })

  // Dataset list (using standardized query key)
  const { data: datasets, isLoading: datasetsLoading } = useQuery({
    queryKey: queryKeys.datasets.list(),
    queryFn: api.listDatasets,
    staleTime: 10 * 60 * 1000,  // Dataset metadata is very stable - 10 min
  })

  // Memoize computed values to prevent unnecessary re-renders
  const runningJobs = useMemo(
    () => jobs?.filter(j => j.status === 'running' || j.status === 'pending') || [],
    [jobs]
  )

  const completedJobs = useMemo(
    () => jobs?.filter(j => j.status === 'completed') || [],
    [jobs]
  )

  // Stats calculation - memoized
  const indexedDatasets = useMemo(
    () => datasets?.filter(d => d.total_samples > 0).length || 0,
    [datasets]
  )

  const totalSamples = useMemo(
    () => datasets?.reduce((sum, d) => sum + d.total_samples, 0) || 0,
    [datasets]
  )

  // Recent videos from workspace - memoized
  const recentVideos = useMemo(
    () => recentItems.filter(i => i.type === 'video').slice(0, 4),
    [recentItems]
  )

  return (
    <ErrorBoundary>
      <div className="p-6 max-w-[1400px] mx-auto space-y-6">
        {/* Header */}
        <div className="flex items-center justify-between pb-4 border-b border-border">
          <div>
            <h1 className="text-2xl font-bold tracking-tight">VLTK Dashboard</h1>
            <p className="text-sm text-muted-foreground">
              Visual Language Toolkit - Sign Language Research Platform
            </p>
          </div>
          <div className="flex items-center gap-4">
            <CompactStatusPanel
              apiStatus={{ loading: apiLoading, error: apiError, latency: apiLatency }}
              gpuStatus={gpuStatus}
              runningJobs={runningJobs.length}
            />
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
              <RefreshCw className="w-4 h-4" />
            </Button>
          </div>
        </div>

        {/* Workspace Context Banner (if connected) */}
        {dataSource.type !== 'none' && (
          <Card className="rounded-none border-primary/30 bg-primary/5">
            <CardContent className="py-3 px-4 flex items-center justify-between">
              <div className="flex items-center gap-3">
                {dataSource.type === 'dataset' ? (
                  <Database className="w-5 h-5 text-primary" />
                ) : (
                  <FolderOpen className="w-5 h-5 text-primary" />
                )}
                <div>
                  <p className="font-semibold text-sm">
                    Working with: {dataSource.datasetName || dataSource.rootPath?.split('/').pop()}
                  </p>
                  <p className="text-xs text-muted-foreground">
                    {dataSource.videos.length} videos available
                  </p>
                </div>
              </div>
              <div className="flex items-center gap-2">
                <Button size="sm" variant="outline" className="rounded-none" onClick={() => navigate('/viewer')}>
                  <Eye className="w-4 h-4 mr-1" />
                  View
                </Button>
                <Button size="sm" variant="outline" className="rounded-none" onClick={() => navigate('/extract')}>
                  <Upload className="w-4 h-4 mr-1" />
                  Extract
                </Button>
              </div>
            </CardContent>
          </Card>
        )}

        {/* Browse & Explore Section */}
        <section>
          <SectionHeader title="Browse & Explore" action={{ label: 'View All Datasets', href: '/datasets' }} />
          <div className="grid grid-cols-2 sm:grid-cols-3 md:grid-cols-4 lg:grid-cols-6 gap-3">
            <ToolCard
              icon={Database}
              title="Datasets"
              description="Browse available corpora"
              href="/datasets"
              badge={datasetsLoading ? undefined : indexedDatasets}
              color="text-blue-500"
            />
            <ToolCard
              icon={Eye}
              title="Viewer"
              description="Pose + video player"
              href="/viewer"
              color="text-green-500"
            />
            <ToolCard
              icon={Layers}
              title="Annotations"
              description="Browse ELAN files"
              href="/datasets"
              color="text-purple-500"
            />
            <ToolCard
              icon={FolderOpen}
              title="Local Files"
              description="Manage data files"
              href="/data"
              color="text-amber-500"
            />
            <ToolCard
              icon={FileVideo}
              title="Samples"
              description={`${totalSamples.toLocaleString()} total`}
              href="/datasets"
              color="text-cyan-500"
            />
            <ToolCard
              icon={BookOpen}
              title="Vocabulary"
              description="Explore glosses"
              href="/analysis/vocabulary"
              color="text-indigo-500"
            />
          </div>
        </section>

        {/* Process & Extract Section */}
        <section>
          <SectionHeader title="Process & Extract" action={{ label: 'View Jobs', href: '/jobs' }} />
          <div className="grid grid-cols-2 sm:grid-cols-3 md:grid-cols-4 lg:grid-cols-6 gap-3">
            <ToolCard
              icon={Upload}
              title="Extract Features"
              description="MediaPipe, WiLoR, NLF"
              href="/extract"
              badge={runningJobs.length > 0 ? runningJobs.length : undefined}
              color="text-orange-500"
            />
            <ToolCard
              icon={ListChecks}
              title="Jobs"
              description={jobsLoading ? 'Loading...' : `${runningJobs.length} active`}
              href="/jobs"
              color="text-blue-500"
            />
            <ToolCard
              icon={Scissors}
              title="Segmenter"
              description="AI-powered segmentation"
              href="/segmenter"
              status="beta"
              color="text-pink-500"
            />
          </div>
        </section>

        {/* Analysis & Tools Section */}
        <section>
          <SectionHeader title="Analysis & Tools" action={{ label: 'All Tools', href: '/tools' }} />
          <div className="grid grid-cols-2 sm:grid-cols-3 md:grid-cols-4 lg:grid-cols-6 gap-3">
            <ToolCard
              icon={LayoutGrid}
              title="All Tools"
              description="Full tools catalog"
              href="/tools"
              color="text-primary"
            />
            <ToolCard
              icon={FileSearch}
              title="Concordance"
              description="KWIC search"
              href="/analysis/concordance"
              color="text-green-500"
            />
            <ToolCard
              icon={Hash}
              title="N-grams"
              description="Sequence patterns"
              href="/analysis/ngrams"
              color="text-purple-500"
            />
            <ToolCard
              icon={Link2}
              title="Collocations"
              description="Co-occurrence analysis"
              href="/analysis/cooccurrence"
              color="text-orange-500"
            />
            <ToolCard
              icon={Clock}
              title="Durations"
              description="Timing patterns"
              href="/analysis?tool=duration"
              color="text-cyan-500"
            />
            <ToolCard
              icon={GitCompare}
              title="Minimal Pairs"
              description="Similar signs"
              href="/analysis?tool=minimal-pairs"
              color="text-pink-500"
            />
          </div>
        </section>

        {/* Gloss Search Section */}
        <section>
          <SectionHeader title="Search" />
          <GlossSearch />
        </section>

        {/* Active Work Section */}
        <div className="grid grid-cols-1 lg:grid-cols-4 gap-6">
          {/* Running Jobs */}
          <Card className="col-span-2 rounded-none">
            <CardHeader className="py-3 px-4 border-b flex flex-row items-center justify-between">
              <CardTitle className="text-sm font-semibold flex items-center gap-2">
                <Activity className="w-4 h-4" />
                Active Jobs
              </CardTitle>
              <Link to="/jobs" className="text-xs text-primary hover:underline flex items-center gap-1">
                View All <ChevronRight className="w-3 h-3" />
              </Link>
            </CardHeader>
            <CardContent className="p-0">
              {jobsLoading ? (
                <div className="p-6 text-center text-muted-foreground">
                  <Loader2 className="w-5 h-5 mx-auto mb-2 animate-spin" />
                  Loading jobs...
                </div>
              ) : runningJobs.length === 0 ? (
                <div className="p-6 text-center text-muted-foreground">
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
                <div className="divide-y max-h-[250px] overflow-auto">
                  {runningJobs.slice(0, 5).map((job) => {
                    const progress = job.total_videos > 0 ? (job.processed_videos / job.total_videos) * 100 : 0
                    return (
                      <div
                        key={job.job_id}
                        className="px-4 py-3 hover:bg-muted/50 cursor-pointer"
                        onClick={() => navigate(`/jobs/${job.job_id}`)}
                      >
                        <div className="flex items-center justify-between mb-1">
                          <div className="flex items-center gap-2">
                            <div className="w-2 h-2 rounded-full bg-blue-500 animate-pulse" />
                            <span className="text-sm font-mono truncate max-w-[200px]">
                              {job.input_path.split('/').pop()}
                            </span>
                          </div>
                          <span className="text-xs text-muted-foreground font-mono">
                            {job.processed_videos}/{job.total_videos}
                          </span>
                        </div>
                        <div className="w-full h-1 bg-muted rounded-full overflow-hidden">
                          <div
                            className="h-full bg-primary transition-all"
                            style={{ width: `${progress}%` }}
                          />
                        </div>
                        <p className="text-xs text-muted-foreground mt-1 truncate">
                          {job.current_stage || 'Processing...'} {job.current_video && `- ${job.current_video}`}
                        </p>
                      </div>
                    )
                  })}
                </div>
              )}
            </CardContent>
          </Card>

          {/* Quick Stats */}
          <Card className="rounded-none">
            <CardHeader className="py-3 px-4 border-b">
              <CardTitle className="text-sm font-semibold flex items-center gap-2">
                <BarChart3 className="w-4 h-4" />
                Quick Stats
              </CardTitle>
            </CardHeader>
            <CardContent className="p-0">
              <div className="divide-y">
                <div className="px-4 py-3 flex items-center justify-between">
                  <span className="text-sm text-muted-foreground">Indexed Datasets</span>
                  <span className="text-sm font-semibold font-mono">{datasetsLoading ? '...' : indexedDatasets}</span>
                </div>
                <div className="px-4 py-3 flex items-center justify-between">
                  <span className="text-sm text-muted-foreground">Total Samples</span>
                  <span className="text-sm font-semibold font-mono">{datasetsLoading ? '...' : totalSamples.toLocaleString()}</span>
                </div>
                <div className="px-4 py-3 flex items-center justify-between">
                  <span className="text-sm text-muted-foreground">Active Jobs</span>
                  <span className="text-sm font-semibold font-mono">{jobsLoading ? '...' : runningJobs.length}</span>
                </div>
                <div className="px-4 py-3 flex items-center justify-between">
                  <span className="text-sm text-muted-foreground">Completed Today</span>
                  <span className="text-sm font-semibold font-mono">{completedJobs.length}</span>
                </div>
              </div>

              {/* Recent completed jobs */}
              {completedJobs.length > 0 && (
                <div className="border-t p-3">
                  <p className="text-xs font-medium text-muted-foreground mb-2">Recently Completed</p>
                  <div className="space-y-2">
                    {completedJobs.slice(0, 2).map((job) => (
                      <div
                        key={job.job_id}
                        className="flex items-center gap-2 text-xs cursor-pointer hover:bg-muted/50 p-1.5 -mx-1.5 rounded"
                        onClick={() => navigate(`/jobs/${job.job_id}`)}
                      >
                        <CheckCircle className="w-3.5 h-3.5 text-green-500" />
                        <span className="font-mono truncate">{job.input_path.split('/').pop()}</span>
                      </div>
                    ))}
                  </div>
                </div>
              )}
            </CardContent>
          </Card>

          {/* Dataset Connection Status */}
          <DatasetConnectionStatus showDetails={true} />
        </div>

        {/* Recent Videos (if any) */}
        {recentVideos.length > 0 && (
          <section>
            <SectionHeader title="Recent Videos" />
            <div className="grid grid-cols-2 sm:grid-cols-3 md:grid-cols-4 gap-3">
              {recentVideos.map((video) => (
                <Card
                  key={video.path}
                  className="rounded-none cursor-pointer hover:border-primary/50 transition-colors"
                  onClick={() => navigate(`/viewer?video=${encodeURIComponent(video.path)}`)}
                >
                  <CardContent className="p-3 flex items-center gap-3">
                    <div className="w-10 h-10 bg-blue-500/10 flex items-center justify-center flex-shrink-0">
                      <FileVideo className="w-5 h-5 text-blue-500" />
                    </div>
                    <div className="flex-1 min-w-0">
                      <p className="text-sm font-medium truncate">{video.name}</p>
                      <p className="text-xs text-muted-foreground">
                        {new Date(video.timestamp).toLocaleDateString()}
                      </p>
                    </div>
                  </CardContent>
                </Card>
              ))}
            </div>
          </section>
        )}
      </div>
    </ErrorBoundary>
  )
}

export default Dashboard
