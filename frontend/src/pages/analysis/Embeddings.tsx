import { useState, useMemo, useCallback } from 'react'
import { useQuery, useQueryClient } from '@tanstack/react-query'
import { useSearchParams, Link, useNavigate } from 'react-router-dom'
import {
  ScatterChart as ScatterIcon,
  Database,
  Loader2,
  Download,
  ArrowLeft,
  Info,
  Play,
  Palette,
  Layers,
  ZoomIn,
  X,
  Cpu,
  AlertTriangle,
} from 'lucide-react'
import {
  ScatterChart,
  Scatter,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  ResponsiveContainer,
  Legend,
  Cell,
} from 'recharts'
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/Card'
import { Button } from '@/components/ui/Button'
import { EmptyState } from '@/components/common/EmptyState'
import { ErrorState } from '@/components/common/ErrorState'
import { Spinner } from '@/components/common/LoadingState'
import { PrerequisiteChecker } from '@/components/PrerequisiteChecker'
import * as api from '@/api'

// ============================================================================
// Types
// ============================================================================

type ProjectionMethod = 'pca' | 'tsne' | 'umap'
type ColorBy = 'gloss' | 'signer' | 'cluster'
type ClusterMethod = 'none' | 'hdbscan' | 'kmeans'

interface SelectedPoint {
  sample_id: string
  x: number
  y: number
  z?: number
  gloss: string | null
  signer_id: string | null
  video_path: string | null
  cluster_id: number
  label: string
}

// ============================================================================
// Color Palette (tab20 equivalent)
// ============================================================================

const COLOR_PALETTE = [
  '#1f77b4', '#aec7e8', '#ff7f0e', '#ffbb78', '#2ca02c',
  '#98df8a', '#d62728', '#ff9896', '#9467bd', '#c5b0d5',
  '#8c564b', '#c49c94', '#e377c2', '#f7b6d2', '#7f7f7f',
  '#c7c7c7', '#bcbd22', '#dbdb8d', '#17becf', '#9edae5',
  '#393b79', '#5254a3', '#6b6ecf', '#9c9ede', '#637939',
  '#8ca252', '#b5cf6b', '#cedb9c', '#8c6d31', '#bd9e39',
]

function getColorForLabel(label: string, uniqueLabels: string[]): string {
  const index = uniqueLabels.indexOf(label)
  return COLOR_PALETTE[index % COLOR_PALETTE.length]
}

// ============================================================================
// Main Component
// ============================================================================

export function EmbeddingsAnalysis() {
  const [searchParams] = useSearchParams()
  const navigate = useNavigate()
  const queryClient = useQueryClient()

  // State
  const [selectedDataset, setSelectedDataset] = useState<string | null>(
    searchParams.get('dataset')
  )
  const [projectionMethod, setProjectionMethod] = useState<ProjectionMethod>('pca')
  const [colorBy, setColorBy] = useState<ColorBy>('gloss')
  const [clusterMethod, setClusterMethod] = useState<ClusterMethod>('none')
  const [maxSamples, setMaxSamples] = useState(200)
  const [selectedPoint, setSelectedPoint] = useState<SelectedPoint | null>(null)
  const [shouldFetch, setShouldFetch] = useState(false)
  const [showPrerequisites, setShowPrerequisites] = useState(true)

  // Fetch available datasets
  const { data: datasets, isLoading: isLoadingDatasets } = useQuery({
    queryKey: ['datasets-list'],
    queryFn: api.listDatasets,
  })

  // Check system status for GPU
  const { data: systemStatus } = useQuery({
    queryKey: ['system-status'],
    queryFn: api.getSystemStatus,
    refetchInterval: 3000, // Poll every 3 seconds when job is running
  })

  const gpuBusy = systemStatus?.has_active_gpu_job

  // Track computation state
  const [isComputing, setIsComputing] = useState(false)
  const [computeError, setComputeError] = useState<string | null>(null)

  // Fetch embedding visualization data (only after compute)
  const {
    data: visualizationData,
    isLoading: isLoadingVisualization,
    isError,
    error,
  } = useQuery({
    queryKey: ['embedding-visualization', selectedDataset, projectionMethod, colorBy, clusterMethod, maxSamples],
    queryFn: () =>
      api.getEmbeddingVisualization(selectedDataset!, {
        projectionMethod,
        clusterMethod,
        maxSamples,
      }),
    enabled: !!selectedDataset && shouldFetch && !isComputing,
    staleTime: 5 * 60 * 1000, // 5 minutes
  })

  // Prepare scatter plot data grouped by label
  const { scatterData, uniqueLabels } = useMemo(() => {
    if (!visualizationData?.points) {
      return { scatterData: {}, uniqueLabels: [] }
    }

    const labels = visualizationData.unique_labels || []
    const grouped: Record<string, SelectedPoint[]> = {}

    visualizationData.points.forEach((point) => {
      const label = point.label || 'Unknown'
      if (!grouped[label]) {
        grouped[label] = []
      }
      grouped[label].push(point)
    })

    return { scatterData: grouped, uniqueLabels: labels }
  }, [visualizationData])

  // Handle visualize button click - computes embeddings first, then fetches visualization
  const handleVisualize = useCallback(async () => {
    if (!selectedDataset) return

    setIsComputing(true)
    setComputeError(null)
    setShouldFetch(false)

    try {
      // Step 1: Compute embeddings (or use cached)
      await api.computeEmbeddings(selectedDataset, {
        maxSamples,
      })

      // Step 2: Now fetch visualization
      setShouldFetch(true)
    } catch (err) {
      setComputeError((err as Error)?.message || 'Failed to compute embeddings')
    } finally {
      setIsComputing(false)
    }
  }, [selectedDataset, maxSamples])

  // Export to CSV
  const exportToCSV = useCallback(() => {
    if (!visualizationData?.points) return

    const headers = ['sample_id', 'x', 'y', 'gloss', 'signer_id', 'cluster_id', 'label']
    const rows = visualizationData.points.map((p) =>
      [p.sample_id, p.x, p.y, p.gloss || '', p.signer_id || '', p.cluster_id, p.label].join(',')
    )
    const csv = [headers.join(','), ...rows].join('\n')

    const blob = new Blob([csv], { type: 'text/csv' })
    const url = URL.createObjectURL(blob)
    const a = document.createElement('a')
    a.href = url
    a.download = `embeddings_${selectedDataset}_${projectionMethod}.csv`
    a.click()
    URL.revokeObjectURL(url)
  }, [visualizationData, selectedDataset, projectionMethod])

  // Custom tooltip component
  const CustomTooltip = ({ active, payload }: { active?: boolean; payload?: Array<{ payload: SelectedPoint }> }) => {
    if (!active || !payload || !payload.length) return null

    const point = payload[0].payload
    return (
      <div className="bg-background border border-border rounded-md shadow-lg p-3 text-sm">
        <p className="font-semibold text-foreground">{point.sample_id}</p>
        <div className="mt-1 space-y-0.5 text-muted-foreground">
          {point.gloss && <p>Gloss: <span className="text-foreground font-mono">{point.gloss}</span></p>}
          {point.signer_id && <p>Signer: <span className="text-foreground">{point.signer_id}</span></p>}
          {clusterMethod !== 'none' && <p>Cluster: <span className="text-foreground">{point.cluster_id}</span></p>}
          <p className="text-xs">
            ({point.x.toFixed(3)}, {point.y.toFixed(3)})
          </p>
        </div>
      </div>
    )
  }

  return (
    <div className="p-6 max-w-full mx-auto h-full overflow-auto">
      {/* Header */}
      <div className="mb-6">
        <Link
          to="/analysis"
          className="inline-flex items-center gap-2 text-muted-foreground hover:text-foreground mb-4"
        >
          <ArrowLeft className="w-4 h-4" />
          Back to Analysis Hub
        </Link>
        <div className="flex items-center justify-between">
          <div>
            <h1 className="text-3xl font-bold flex items-center gap-3">
              <ScatterIcon className="w-8 h-8 text-violet-500" />
              Embedding Visualization
            </h1>
            <p className="text-muted-foreground mt-2">
              Project high-dimensional embeddings to 2D for visualization and exploration
            </p>
          </div>
          {visualizationData && (
            <Button onClick={exportToCSV} variant="outline">
              <Download className="w-4 h-4 mr-2" />
              Export CSV
            </Button>
          )}
        </div>
      </div>

      {/* Main Layout */}
      <div className="flex gap-6 h-[calc(100vh-240px)] min-h-[500px]">
        {/* Controls Sidebar */}
        <Card className="w-80 flex-shrink-0 overflow-auto">
          <CardHeader className="pb-3">
            <CardTitle className="text-sm">Configuration</CardTitle>
            <CardDescription>Set parameters for visualization</CardDescription>
          </CardHeader>
          <CardContent className="space-y-6">
            {/* GPU Status (Compact) */}
            <div className="bg-muted/50 border border-border rounded-lg p-3">
              <div className="flex items-center gap-2 mb-2">
                <Cpu className={`w-4 h-4 ${gpuBusy ? 'text-yellow-400' : 'text-green-400'}`} />
                <span className="text-sm font-medium text-foreground">GPU Status</span>
              </div>
              {systemStatus?.gpus?.[0] ? (
                <div className="text-xs text-muted-foreground space-y-1">
                  <p>{systemStatus.gpus[0].name}</p>
                  <p>
                    {systemStatus.gpus[0].used_memory_mb.toFixed(0)} / {systemStatus.gpus[0].total_memory_mb.toFixed(0)} MB
                  </p>
                  {gpuBusy && systemStatus.current_gpu_job && (
                    <div className="mt-2 pt-2 border-t border-border">
                      <div className="flex items-center justify-between text-yellow-400">
                        <span className="capitalize">{systemStatus.current_gpu_job.job_type}</span>
                        <span>{systemStatus.current_gpu_job.progress_percent.toFixed(0)}%</span>
                      </div>
                      <button
                        onClick={async () => {
                          if (systemStatus.current_gpu_job_id) {
                            await api.cancelJob(systemStatus.current_gpu_job_id)
                            queryClient.invalidateQueries({ queryKey: ['system-status'] })
                          }
                        }}
                        className="mt-1 text-xs text-red-400 hover:text-red-300"
                      >
                        Cancel Job
                      </button>
                    </div>
                  )}
                </div>
              ) : (
                <p className="text-xs text-muted-foreground">No GPU available</p>
              )}
            </div>

            {/* Dataset Selector */}
            <div>
              <label className="text-xs font-medium text-muted-foreground uppercase tracking-wide mb-2 block flex items-center gap-1">
                <Database className="w-3 h-3" />
                Dataset
              </label>
              {isLoadingDatasets ? (
                <div className="flex items-center gap-2 text-muted-foreground">
                  <Loader2 className="w-4 h-4 animate-spin" />
                  Loading...
                </div>
              ) : datasets && datasets.length > 0 ? (
                <div className="space-y-1 max-h-40 overflow-y-auto">
                  {datasets.map((dataset) => (
                    <button
                      key={dataset.name}
                      onClick={() => {
                        setSelectedDataset(dataset.name)
                        setShouldFetch(false)
                        setSelectedPoint(null)
                        setShowPrerequisites(true)
                      }}
                      className={`w-full px-3 py-2 text-sm text-left border transition-colors ${
                        selectedDataset === dataset.name
                          ? 'bg-primary text-primary-foreground border-primary'
                          : 'bg-background hover:bg-muted border-border'
                      }`}
                    >
                      {dataset.name.toUpperCase()}
                    </button>
                  ))}
                </div>
              ) : (
                <p className="text-sm text-muted-foreground">No datasets available</p>
              )}
            </div>

            {/* Prerequisites Checker (when dataset selected) */}
            {selectedDataset && showPrerequisites && (
              <div className="border-t border-border pt-4">
                <PrerequisiteChecker
                  datasetName={selectedDataset}
                  onReady={() => setShowPrerequisites(false)}
                  onStartExtraction={() => navigate('/extract')}
                  onComputeEmbeddings={handleVisualize}
                />
              </div>
            )}

            {/* Projection Method */}
            <div>
              <label className="text-xs font-medium text-muted-foreground uppercase tracking-wide mb-2 block flex items-center gap-1">
                <Layers className="w-3 h-3" />
                Projection Method
              </label>
              <div className="space-y-1">
                {(['pca', 'tsne', 'umap'] as ProjectionMethod[]).map((method) => (
                  <label key={method} className="flex items-center gap-2 cursor-pointer">
                    <input
                      type="radio"
                      name="projection"
                      value={method}
                      checked={projectionMethod === method}
                      onChange={(e) => setProjectionMethod(e.target.value as ProjectionMethod)}
                      className="w-4 h-4 text-primary"
                    />
                    <span className="text-sm font-mono uppercase">{method}</span>
                  </label>
                ))}
              </div>
            </div>

            {/* Color By */}
            <div>
              <label className="text-xs font-medium text-muted-foreground uppercase tracking-wide mb-2 block flex items-center gap-1">
                <Palette className="w-3 h-3" />
                Color By
              </label>
              <select
                value={colorBy}
                onChange={(e) => setColorBy(e.target.value as ColorBy)}
                className="w-full px-3 py-2 text-sm border border-border bg-background rounded-none"
              >
                <option value="gloss">Gloss</option>
                <option value="signer">Signer</option>
                <option value="cluster">Cluster</option>
              </select>
            </div>

            {/* Cluster Method */}
            <div>
              <label className="text-xs font-medium text-muted-foreground uppercase tracking-wide mb-2 block flex items-center gap-1">
                <ZoomIn className="w-3 h-3" />
                Cluster Method
              </label>
              <select
                value={clusterMethod}
                onChange={(e) => setClusterMethod(e.target.value as ClusterMethod)}
                className="w-full px-3 py-2 text-sm border border-border bg-background rounded-none"
              >
                <option value="none">None</option>
                <option value="hdbscan">HDBSCAN</option>
                <option value="kmeans">K-Means</option>
              </select>
            </div>

            {/* Max Samples */}
            <div>
              <label className="text-xs font-medium text-muted-foreground uppercase tracking-wide mb-2 block">
                Max Samples: {maxSamples}
              </label>
              <input
                type="range"
                min="50"
                max="500"
                step="50"
                value={maxSamples}
                onChange={(e) => setMaxSamples(parseInt(e.target.value))}
                className="w-full h-2 bg-muted cursor-pointer"
              />
              <div className="flex justify-between text-xs text-muted-foreground mt-1">
                <span>50</span>
                <span>500</span>
              </div>
            </div>

            {/* GPU Busy Warning */}
            {gpuBusy && (
              <div className="bg-yellow-500/10 border border-yellow-500/30 rounded p-3">
                <div className="flex items-center gap-2 text-yellow-400 text-sm">
                  <AlertTriangle className="w-4 h-4" />
                  <span>GPU busy - wait for current job to complete</span>
                </div>
              </div>
            )}

            {/* Visualize Button */}
            <Button
              onClick={handleVisualize}
              disabled={!selectedDataset || isComputing || isLoadingVisualization || gpuBusy}
              className="w-full"
            >
              {isComputing ? (
                <>
                  <Loader2 className="w-4 h-4 mr-2 animate-spin" />
                  Computing Embeddings...
                </>
              ) : isLoadingVisualization ? (
                <>
                  <Loader2 className="w-4 h-4 mr-2 animate-spin" />
                  Projecting...
                </>
              ) : gpuBusy ? (
                <>
                  <AlertTriangle className="w-4 h-4 mr-2" />
                  GPU Busy
                </>
              ) : (
                <>
                  <Play className="w-4 h-4 mr-2" />
                  Visualize
                </>
              )}
            </Button>

            {/* Statistics */}
            {visualizationData && (
              <div className="pt-4 border-t border-border space-y-2">
                <div className="flex items-center gap-2 text-xs text-muted-foreground">
                  <Info className="w-3 h-3" />
                  <span>Visualization Stats</span>
                </div>
                <div className="grid grid-cols-2 gap-2 text-sm">
                  <div className="p-2 bg-muted/50">
                    <p className="font-bold">{visualizationData.num_points}</p>
                    <p className="text-xs text-muted-foreground">Points</p>
                  </div>
                  <div className="p-2 bg-muted/50">
                    <p className="font-bold">{uniqueLabels.length}</p>
                    <p className="text-xs text-muted-foreground">Labels</p>
                  </div>
                </div>
                {visualizationData.explained_variance && projectionMethod === 'pca' && (
                  <div className="p-2 bg-muted/50 text-sm">
                    <p className="text-xs text-muted-foreground mb-1">Explained Variance</p>
                    <p className="font-mono text-xs">
                      PC1: {(visualizationData.explained_variance[0] * 100).toFixed(1)}%
                    </p>
                    <p className="font-mono text-xs">
                      PC2: {(visualizationData.explained_variance[1] * 100).toFixed(1)}%
                    </p>
                  </div>
                )}
              </div>
            )}
          </CardContent>
        </Card>

        {/* Main Chart Area */}
        <Card className="flex-1 min-w-0 flex flex-col">
          <CardHeader className="pb-2 flex-shrink-0">
            <div className="flex items-center justify-between">
              <div>
                <CardTitle className="text-sm">
                  {selectedDataset ? (
                    <>
                      {selectedDataset.toUpperCase()} - {projectionMethod.toUpperCase()} Projection
                    </>
                  ) : (
                    'Embedding Space'
                  )}
                </CardTitle>
                <CardDescription>
                  {visualizationData
                    ? `${visualizationData.num_points} samples visualized`
                    : 'Configure settings and click Visualize to start'}
                </CardDescription>
              </div>
            </div>
          </CardHeader>
          <CardContent className="flex-1 min-h-0 pb-4">
            {!selectedDataset ? (
              <EmptyState
                icon={Database}
                title="Select a Dataset"
                description="Choose a dataset from the sidebar to visualize its embeddings"
              />
            ) : !shouldFetch ? (
              <EmptyState
                icon={ScatterIcon}
                title="Ready to Visualize"
                description="Configure your parameters and click Visualize to generate the embedding plot"
                action={{
                  label: 'Visualize',
                  onClick: handleVisualize,
                }}
              />
            ) : isComputing ? (
              <div className="h-full flex flex-col items-center justify-center">
                <Spinner size="lg" />
                <p className="mt-4 text-muted-foreground">
                  Computing SignRep embeddings...
                </p>
                <p className="text-sm text-muted-foreground mt-1">
                  This may take a few minutes for larger datasets
                </p>
              </div>
            ) : isLoadingVisualization ? (
              <div className="h-full flex flex-col items-center justify-center">
                <Spinner size="lg" />
                <p className="mt-4 text-muted-foreground">
                  Computing {projectionMethod.toUpperCase()} projection...
                </p>
                <p className="text-sm text-muted-foreground mt-1">
                  Reducing dimensions for visualization
                </p>
              </div>
            ) : computeError ? (
              <ErrorState
                title="Embedding Computation Failed"
                message={computeError}
                onRetry={handleVisualize}
              />
            ) : isError ? (
              <ErrorState
                title="Visualization Failed"
                message={(error as Error)?.message || 'Failed to compute embedding visualization'}
                onRetry={handleVisualize}
              />
            ) : visualizationData && visualizationData.points.length > 0 ? (
              <ResponsiveContainer width="100%" height="100%">
                <ScatterChart margin={{ top: 20, right: 20, bottom: 60, left: 60 }}>
                  <CartesianGrid strokeDasharray="3 3" className="stroke-muted" />
                  <XAxis
                    dataKey="x"
                    type="number"
                    name="Dimension 1"
                    domain={['auto', 'auto']}
                    tick={{ fontSize: 11 }}
                    label={{
                      value: projectionMethod === 'pca' ? 'PC1' : 'Dimension 1',
                      position: 'bottom',
                      offset: 40,
                      style: { fontSize: 12 },
                    }}
                  />
                  <YAxis
                    dataKey="y"
                    type="number"
                    name="Dimension 2"
                    domain={['auto', 'auto']}
                    tick={{ fontSize: 11 }}
                    label={{
                      value: projectionMethod === 'pca' ? 'PC2' : 'Dimension 2',
                      angle: -90,
                      position: 'insideLeft',
                      offset: 10,
                      style: { fontSize: 12 },
                    }}
                  />
                  <Tooltip content={<CustomTooltip />} />
                  <Legend
                    wrapperStyle={{ paddingTop: 20 }}
                    formatter={(value) => (
                      <span className="text-xs font-mono">
                        {String(value).length > 15 ? `${String(value).slice(0, 15)}...` : value}
                      </span>
                    )}
                  />
                  {Object.entries(scatterData).map(([label, points]) => (
                    <Scatter
                      key={label}
                      name={label}
                      data={points}
                      fill={getColorForLabel(label, uniqueLabels)}
                      onClick={(data) => setSelectedPoint(data as SelectedPoint)}
                    >
                      {points.map((entry, index) => (
                        <Cell
                          key={`cell-${index}`}
                          fill={getColorForLabel(label, uniqueLabels)}
                          opacity={selectedPoint?.sample_id === entry.sample_id ? 1 : 0.7}
                          stroke={selectedPoint?.sample_id === entry.sample_id ? '#000' : 'none'}
                          strokeWidth={selectedPoint?.sample_id === entry.sample_id ? 2 : 0}
                          cursor="pointer"
                        />
                      ))}
                    </Scatter>
                  ))}
                </ScatterChart>
              </ResponsiveContainer>
            ) : (
              <EmptyState
                icon={ScatterIcon}
                title="No Data"
                description="No embedding data available for the selected configuration"
              />
            )}
          </CardContent>
        </Card>

        {/* Details Panel */}
        {selectedPoint && (
          <Card className="w-72 flex-shrink-0 overflow-auto">
            <CardHeader className="pb-3">
              <div className="flex items-center justify-between">
                <CardTitle className="text-sm">Sample Details</CardTitle>
                <button
                  onClick={() => setSelectedPoint(null)}
                  className="p-1 hover:bg-muted rounded"
                >
                  <X className="w-4 h-4" />
                </button>
              </div>
            </CardHeader>
            <CardContent className="space-y-4">
              {/* Sample ID */}
              <div>
                <p className="text-xs text-muted-foreground uppercase tracking-wide mb-1">
                  Sample ID
                </p>
                <p className="font-mono text-sm break-all">{selectedPoint.sample_id}</p>
              </div>

              {/* Gloss */}
              {selectedPoint.gloss && (
                <div>
                  <p className="text-xs text-muted-foreground uppercase tracking-wide mb-1">
                    Gloss
                  </p>
                  <p className="font-mono text-sm bg-primary/10 px-2 py-1 inline-block">
                    {selectedPoint.gloss}
                  </p>
                </div>
              )}

              {/* Signer */}
              {selectedPoint.signer_id && (
                <div>
                  <p className="text-xs text-muted-foreground uppercase tracking-wide mb-1">
                    Signer
                  </p>
                  <p className="text-sm">{selectedPoint.signer_id}</p>
                </div>
              )}

              {/* Cluster */}
              {clusterMethod !== 'none' && (
                <div>
                  <p className="text-xs text-muted-foreground uppercase tracking-wide mb-1">
                    Cluster
                  </p>
                  <p className="text-sm font-mono">{selectedPoint.cluster_id}</p>
                </div>
              )}

              {/* Coordinates */}
              <div>
                <p className="text-xs text-muted-foreground uppercase tracking-wide mb-1">
                  Coordinates
                </p>
                <div className="text-sm font-mono space-y-1">
                  <p>x: {selectedPoint.x.toFixed(4)}</p>
                  <p>y: {selectedPoint.y.toFixed(4)}</p>
                  {selectedPoint.z !== undefined && <p>z: {selectedPoint.z.toFixed(4)}</p>}
                </div>
              </div>

              {/* Video Preview Placeholder */}
              {selectedPoint.video_path && (
                <div>
                  <p className="text-xs text-muted-foreground uppercase tracking-wide mb-1">
                    Video
                  </p>
                  <div className="aspect-video bg-muted flex items-center justify-center text-sm text-muted-foreground">
                    <Link
                      to={`/viewer?path=${encodeURIComponent(selectedPoint.video_path)}`}
                      className="text-primary hover:underline"
                    >
                      Open in Viewer
                    </Link>
                  </div>
                </div>
              )}

              {/* Action Buttons */}
              <div className="pt-4 border-t border-border space-y-2">
                <Button
                  variant="outline"
                  size="sm"
                  className="w-full"
                  onClick={() => {
                    // Find similar points (same label)
                    const similarPoints = visualizationData?.points.filter(
                      (p) => p.label === selectedPoint.label && p.sample_id !== selectedPoint.sample_id
                    )
                    if (similarPoints && similarPoints.length > 0) {
                      alert(`Found ${similarPoints.length} similar samples with label "${selectedPoint.label}"`)
                    }
                  }}
                >
                  Find Similar
                </Button>
              </div>
            </CardContent>
          </Card>
        )}
      </div>
    </div>
  )
}

export default EmbeddingsAnalysis
