import { useState, useEffect, useMemo, useCallback } from 'react'
import { useQuery } from '@tanstack/react-query'
import { useSearchParams, useNavigate } from 'react-router-dom'
import {
  BookOpen,
  Search,
  Hash,
  Grid3X3,
  Clock,
  GitCompare,
  Database,
  Loader2,
  Download,
  FileJson,
  ChevronRight,
  Activity,
  Briefcase,
  Link,
} from 'lucide-react'
import { Button } from '@/components/ui/Button'
import { Input } from '@/components/ui/Input'
import * as api from '@/api'
import { useAppStore } from '@/stores/appStore'
import type { VocabularyStats } from '@/types'
import {
  useNgrams,
  useMinimalPairs,
  useDurationAnalysis,
  useCooccurrenceMatrix,
  useConcordanceMutation,
} from '@/hooks/useLinguistic'

// ============================================================================
// Tool Definitions
// ============================================================================

type ToolId = 'vocabulary' | 'concordance' | 'ngrams' | 'cooccurrence' | 'duration' | 'minimal-pairs'

interface ToolDefinition {
  id: ToolId
  name: string
  description: string
  icon: React.ComponentType<{ className?: string }>
  color: string
}

const TOOLS: ToolDefinition[] = [
  {
    id: 'vocabulary',
    name: 'Vocabulary',
    description: 'Gloss frequencies, distributions, Zipf\'s law',
    icon: BookOpen,
    color: 'text-blue-500',
  },
  {
    id: 'concordance',
    name: 'Concordance (KWIC)',
    description: 'Keyword-in-context search',
    icon: Search,
    color: 'text-green-500',
  },
  {
    id: 'ngrams',
    name: 'N-grams',
    description: 'Frequent gloss sequences',
    icon: Hash,
    color: 'text-purple-500',
  },
  {
    id: 'cooccurrence',
    name: 'Co-occurrence',
    description: 'Collocation patterns and PMI',
    icon: Grid3X3,
    color: 'text-orange-500',
  },
  {
    id: 'duration',
    name: 'Duration Analysis',
    description: 'Sign timing patterns',
    icon: Clock,
    color: 'text-cyan-500',
  },
  {
    id: 'minimal-pairs',
    name: 'Minimal Pairs',
    description: 'Phonologically similar glosses',
    icon: GitCompare,
    color: 'text-pink-500',
  },
]

// ============================================================================
// Main Component
// ============================================================================

export function AnalysisHub() {
  const [searchParams, setSearchParams] = useSearchParams()
  const navigate = useNavigate()
  const { selectedAnalysisDataset, setSelectedAnalysisDataset, dataSource } = useAppStore()

  // State - initialize with priority: URL param > workspace > global store
  const [activeTool, setActiveTool] = useState<ToolId>(
    (searchParams.get('tool') as ToolId) || 'vocabulary'
  )

  // Determine initial dataset with priority: URL param > workspace dataset > stored selection
  const initialDataset = useMemo(() => {
    const urlDataset = searchParams.get('dataset')
    if (urlDataset) return urlDataset
    if (dataSource.type !== 'none' && dataSource.datasetName) {
      return dataSource.datasetName
    }
    return selectedAnalysisDataset
  }, []) // eslint-disable-line react-hooks/exhaustive-deps

  const [selectedDataset, setSelectedDataset] = useState<string | null>(initialDataset)

  // Sync URL with state
  useEffect(() => {
    const params = new URLSearchParams()
    if (selectedDataset) params.set('dataset', selectedDataset)
    params.set('tool', activeTool)
    setSearchParams(params, { replace: true })
  }, [selectedDataset, activeTool, setSearchParams])

  // Sync global store
  useEffect(() => {
    if (selectedDataset) {
      setSelectedAnalysisDataset(selectedDataset)
    }
  }, [selectedDataset, setSelectedAnalysisDataset])

  // Fetch datasets
  const { data: datasets, isLoading: isLoadingDatasets } = useQuery({
    queryKey: ['datasets-list'],
    queryFn: api.listDatasets,
  })

  // Validate dataset accessibility (this actually checks if paths exist)
  const { data: validationResult } = useQuery({
    queryKey: ['dataset-validation'],
    queryFn: api.validateDatasetConnections,
    staleTime: 2 * 60 * 1000, // Cache for 2 minutes
    retry: 1,
  })

  // Check if a dataset is actually accessible
  const isDatasetAccessible = useCallback((datasetId: string): boolean => {
    if (!validationResult) return false
    const id = datasetId.toLowerCase()
    const builtinStatus = validationResult.builtin?.[id]
    const userStatus = validationResult.user?.[id]
    return builtinStatus?.accessible === true || userStatus?.accessible === true
  }, [validationResult])

  // Filter to show only connected datasets, but fall back to all if none connected
  const availableDatasets = useMemo(() => {
    if (!datasets) return []
    // Filter to only accessible datasets using validation result
    const accessible = datasets.filter(d => isDatasetAccessible(d.name))
    return accessible.length > 0 ? accessible : datasets
  }, [datasets, isDatasetAccessible])

  // Check if a dataset is connected (use validation result)
  const isDatasetConnected = useCallback((name: string) => {
    return isDatasetAccessible(name)
  }, [isDatasetAccessible])

  // Check if workspace has a dataset
  const hasWorkspaceDataset = dataSource.type !== 'none' && dataSource.datasetName

  // Use workspace dataset
  const handleUseWorkspace = useCallback(() => {
    if (dataSource.datasetName) {
      setSelectedDataset(dataSource.datasetName)
      setSelectedAnalysisDataset(dataSource.datasetName)
    }
  }, [dataSource.datasetName, setSelectedAnalysisDataset])

  // Fetch vocabulary for stats
  const { data: vocabulary, isLoading: isLoadingVocab } = useQuery({
    queryKey: ['dataset-vocabulary', selectedDataset, 500],
    queryFn: () => api.getDatasetVocabulary(selectedDataset!, 500),
    enabled: !!selectedDataset,
  })

  // Fetch samples count
  const { data: samplesData } = useQuery({
    queryKey: ['dataset-samples', selectedDataset],
    queryFn: () => api.getDatasetSamples(selectedDataset!, 'all', 1, 0),
    enabled: !!selectedDataset,
  })

  // Handle dataset change
  const handleDatasetChange = useCallback((dataset: string) => {
    setSelectedDataset(dataset)
    setSelectedAnalysisDataset(dataset)
  }, [setSelectedAnalysisDataset])

  // Handle tool change via tabs
  const handleToolChange = useCallback((tool: string) => {
    setActiveTool(tool as ToolId)
  }, [])

  // Navigate to dedicated page
  const handleOpenFullPage = useCallback((toolId: ToolId) => {
    const pathMap: Record<ToolId, string> = {
      vocabulary: '/analysis/vocabulary',
      concordance: '/analysis/concordance',
      ngrams: '/analysis/ngrams',
      cooccurrence: '/analysis/cooccurrence',
      duration: '/analysis', // Stay on hub with tool selected
      'minimal-pairs': '/analysis', // Stay on hub with tool selected
    }
    const baseParams = new URLSearchParams()
    if (selectedDataset) baseParams.set('dataset', selectedDataset)
    // For tools without dedicated pages, keep them on the hub with the tool selected
    if (toolId === 'duration' || toolId === 'minimal-pairs') {
      baseParams.set('tool', toolId)
    }
    const params = baseParams.toString() ? `?${baseParams.toString()}` : ''
    navigate(`${pathMap[toolId]}${params}`)
  }, [navigate, selectedDataset])

  // Stats for tool cards
  const toolStats = useMemo(() => {
    if (!vocabulary) return {}
    return {
      vocabulary: `${vocabulary.vocabulary_size?.toLocaleString() || '0'} glosses`,
      concordance: `${vocabulary.total_tokens?.toLocaleString() || '0'} tokens`,
      ngrams: 'Ready',
      cooccurrence: 'Ready',
      duration: 'Ready',
      'minimal-pairs': 'Ready',
    }
  }, [vocabulary])

  // Export functions
  const exportToCSV = useCallback(() => {
    if (!vocabulary?.frequencies) return
    const csv = [
      ['Gloss', 'Frequency'].join(','),
      ...Object.entries(vocabulary.frequencies).map(([g, c]) => `${g},${c}`),
    ].join('\n')
    const blob = new Blob([csv], { type: 'text/csv' })
    const url = URL.createObjectURL(blob)
    const a = document.createElement('a')
    a.href = url
    a.download = `analysis_${selectedDataset}_${activeTool}.csv`
    a.click()
    URL.revokeObjectURL(url)
  }, [vocabulary, selectedDataset, activeTool])

  const exportToJSON = useCallback(() => {
    if (!vocabulary) return
    const blob = new Blob([JSON.stringify(vocabulary, null, 2)], { type: 'application/json' })
    const url = URL.createObjectURL(blob)
    const a = document.createElement('a')
    a.href = url
    a.download = `analysis_${selectedDataset}_${activeTool}.json`
    a.click()
    URL.revokeObjectURL(url)
  }, [vocabulary, selectedDataset, activeTool])

  return (
    <div className="h-full flex flex-col bg-background">
      {/* Header */}
      <div className="border-b px-4 py-3 flex items-center justify-between">
        <div className="flex items-center gap-3">
          <Activity className="w-5 h-5 text-primary" />
          <h1 className="text-lg font-semibold font-mono">Analysis Hub</h1>
          {selectedDataset && (
            <span className="text-sm text-muted-foreground font-mono">
              / {selectedDataset.toUpperCase()}
            </span>
          )}
        </div>
        <div className="flex items-center gap-2">
          <Button
            variant="outline"
            size="sm"
            onClick={exportToCSV}
            disabled={!vocabulary}
            className="rounded-none"
          >
            <Download className="w-4 h-4 mr-1" />
            CSV
          </Button>
          <Button
            variant="outline"
            size="sm"
            onClick={exportToJSON}
            disabled={!vocabulary}
            className="rounded-none"
          >
            <FileJson className="w-4 h-4 mr-1" />
            JSON
          </Button>
        </div>
      </div>

      {/* Workspace Banner - show if workspace has a different dataset than selected */}
      {hasWorkspaceDataset && dataSource.datasetName !== selectedDataset && (
        <div className="border-b px-4 py-2 bg-primary/5">
          <div className="flex items-center justify-between">
            <div className="flex items-center gap-2">
              <Briefcase className="w-4 h-4 text-primary" />
              <span className="text-sm font-medium">
                Workspace: <span className="font-mono">{dataSource.datasetName?.toUpperCase()}</span>
              </span>
              <span className="text-xs text-muted-foreground">
                ({dataSource.videos.length} videos)
              </span>
            </div>
            <Button
              variant="outline"
              size="sm"
              onClick={handleUseWorkspace}
              className="h-7 text-xs"
            >
              Use Workspace Dataset
            </Button>
          </div>
        </div>
      )}

      {/* Dataset Selector */}
      <div className="border-b px-4 py-2 bg-muted/30">
        <div className="flex items-center gap-3">
          <Database className="w-4 h-4 text-muted-foreground" />
          <span className="text-sm font-medium text-muted-foreground">Dataset:</span>
          {isLoadingDatasets ? (
            <Loader2 className="w-4 h-4 animate-spin" />
          ) : availableDatasets && availableDatasets.length > 0 ? (
            <div className="flex gap-1 flex-wrap items-center">
              {availableDatasets.map((ds) => {
                const isConnected = isDatasetConnected(ds.name)
                return (
                  <button
                    key={ds.name}
                    onClick={() => handleDatasetChange(ds.name)}
                    className={`px-2 py-1 text-xs font-mono border transition-colors flex items-center gap-1 ${
                      selectedDataset === ds.name
                        ? 'bg-primary text-primary-foreground border-primary'
                        : 'bg-background hover:bg-muted border-border'
                    }`}
                    title={isConnected ? 'Connected' : 'Not connected - may have limited functionality'}
                  >
                    {isConnected && <Link className="w-2.5 h-2.5" />}
                    {ds.name.toUpperCase()}
                  </button>
                )
              })}
              <button
                onClick={() => navigate('/datasets')}
                className="px-2 py-1 text-xs font-mono border border-dashed text-muted-foreground hover:text-foreground hover:border-foreground transition-colors"
              >
                + Connect More
              </button>
            </div>
          ) : (
            <span className="text-sm text-muted-foreground">No datasets available</span>
          )}
        </div>
      </div>

      {/* Main Content */}
      <div className="flex-1 overflow-hidden flex">
        {/* Tool Cards Sidebar */}
        <div className="w-64 border-r p-3 space-y-2 overflow-y-auto">
          <div className="text-xs font-semibold text-muted-foreground uppercase tracking-wider mb-3">
            Analysis Tools
          </div>
          {TOOLS.map((tool) => {
            const Icon = tool.icon
            const isActive = activeTool === tool.id
            return (
              <div
                key={tool.id}
                onClick={() => handleToolChange(tool.id)}
                className={`p-3 border cursor-pointer transition-colors group ${
                  isActive
                    ? 'bg-primary/10 border-primary'
                    : 'bg-background hover:bg-muted border-border'
                }`}
              >
                <div className="flex items-start justify-between">
                  <div className="flex items-center gap-2">
                    <Icon className={`w-4 h-4 ${tool.color}`} />
                    <span className="text-sm font-medium">{tool.name}</span>
                  </div>
                  <button
                    onClick={(e) => {
                      e.stopPropagation()
                      handleOpenFullPage(tool.id)
                    }}
                    className="opacity-0 group-hover:opacity-100 p-1 hover:bg-primary/20 transition-opacity"
                    title="Open full page"
                  >
                    <ChevronRight className="w-3 h-3" />
                  </button>
                </div>
                <p className="text-xs text-muted-foreground mt-1">{tool.description}</p>
                {selectedDataset && toolStats[tool.id] && (
                  <div className="mt-2 text-xs font-mono text-primary">
                    {isLoadingVocab ? (
                      <Loader2 className="w-3 h-3 animate-spin" />
                    ) : (
                      toolStats[tool.id]
                    )}
                  </div>
                )}
              </div>
            )
          })}
        </div>

        {/* Results Area */}
        <div className="flex-1 overflow-hidden flex flex-col">
          {/* Tabs */}
          <div className="border-b bg-muted/20">
            <div className="flex overflow-x-auto">
              {TOOLS.map((tool) => {
                const Icon = tool.icon
                const isActive = activeTool === tool.id
                return (
                  <button
                    key={tool.id}
                    onClick={() => handleToolChange(tool.id)}
                    className={`px-4 py-2 text-sm font-medium flex items-center gap-2 border-b-2 transition-colors whitespace-nowrap ${
                      isActive
                        ? 'border-primary text-foreground'
                        : 'border-transparent text-muted-foreground hover:text-foreground hover:border-muted-foreground'
                    }`}
                  >
                    <Icon className={`w-4 h-4 ${isActive ? tool.color : ''}`} />
                    {tool.name}
                  </button>
                )
              })}
            </div>
          </div>

          {/* Tool Content */}
          <div className="flex-1 overflow-auto p-4">
            {!selectedDataset ? (
              <div className="h-full flex items-center justify-center">
                <div className="text-center text-muted-foreground">
                  <Database className="w-12 h-12 mx-auto mb-4 opacity-50" />
                  <p className="font-medium">No Dataset Selected</p>
                  <p className="text-sm mt-1">Select a dataset above to begin analysis</p>
                </div>
              </div>
            ) : (
              <ToolContent
                tool={activeTool}
                dataset={selectedDataset}
                vocabulary={vocabulary}
                isLoading={isLoadingVocab}
                samplesCount={samplesData?.total}
              />
            )}
          </div>
        </div>
      </div>
    </div>
  )
}

// ============================================================================
// Tool Content Component
// ============================================================================

interface ToolContentProps {
  tool: ToolId
  dataset: string
  vocabulary: VocabularyStats | undefined
  isLoading: boolean
  samplesCount?: number
}

function ToolContent({ tool, dataset, vocabulary, isLoading, samplesCount }: ToolContentProps) {
  if (isLoading) {
    return (
      <div className="h-full flex items-center justify-center">
        <Loader2 className="w-8 h-8 animate-spin text-muted-foreground" />
      </div>
    )
  }

  switch (tool) {
    case 'vocabulary':
      return <VocabularyContent vocabulary={vocabulary} samplesCount={samplesCount} />
    case 'concordance':
      return <ConcordanceContent dataset={dataset} />
    case 'ngrams':
      return <NgramsContent dataset={dataset} />
    case 'cooccurrence':
      return <CooccurrenceContent dataset={dataset} />
    case 'duration':
      return <DurationContent dataset={dataset} />
    case 'minimal-pairs':
      return <MinimalPairsContent dataset={dataset} />
    default:
      return <div>Unknown tool</div>
  }
}

// ============================================================================
// Vocabulary Content
// ============================================================================

function VocabularyContent({
  vocabulary,
  samplesCount,
}: {
  vocabulary: VocabularyStats | undefined
  samplesCount?: number
}) {
  if (!vocabulary) {
    return <div className="text-muted-foreground">No vocabulary data</div>
  }

  const stats = useMemo(() => {
    const freqs = Object.values(vocabulary.frequencies || {})
    const hapax = freqs.filter((f) => f === 1).length
    const ttr = vocabulary.vocabulary_size / vocabulary.total_tokens
    return { hapax, ttr, hapaxPct: (hapax / vocabulary.vocabulary_size) * 100 }
  }, [vocabulary])

  const topGlosses = useMemo((): [string, number][] => {
    return Object.entries(vocabulary.frequencies || {}).slice(0, 30) as [string, number][]
  }, [vocabulary.frequencies])

  return (
    <div className="space-y-4">
      {/* Stats Row */}
      <div className="grid grid-cols-2 md:grid-cols-4 lg:grid-cols-6 gap-3">
        <StatCard label="Samples" value={samplesCount?.toLocaleString() || '-'} />
        <StatCard label="Vocabulary Size" value={vocabulary.vocabulary_size.toLocaleString()} />
        <StatCard label="Total Tokens" value={vocabulary.total_tokens.toLocaleString()} />
        <StatCard label="Type-Token Ratio" value={stats.ttr.toFixed(4)} />
        <StatCard label="Hapax Legomena" value={stats.hapax.toLocaleString()} />
        <StatCard label="Hapax %" value={`${stats.hapaxPct.toFixed(1)}%`} />
      </div>

      {/* Top Glosses Table */}
      <div className="border">
        <div className="px-3 py-2 bg-muted/50 border-b">
          <span className="text-sm font-semibold">Top 30 Most Frequent Glosses</span>
        </div>
        <div className="max-h-[400px] overflow-auto">
          <table className="w-full text-sm">
            <thead className="bg-muted/30 sticky top-0">
              <tr>
                <th className="text-left px-3 py-2 font-medium">#</th>
                <th className="text-left px-3 py-2 font-medium">Gloss</th>
                <th className="text-right px-3 py-2 font-medium">Frequency</th>
                <th className="text-right px-3 py-2 font-medium">%</th>
              </tr>
            </thead>
            <tbody>
              {topGlosses.map(([gloss, count], i) => (
                <tr key={gloss} className="border-t hover:bg-muted/20">
                  <td className="px-3 py-1.5 text-muted-foreground font-mono text-xs">{i + 1}</td>
                  <td className="px-3 py-1.5 font-mono">{gloss}</td>
                  <td className="px-3 py-1.5 text-right font-mono">{count.toLocaleString()}</td>
                  <td className="px-3 py-1.5 text-right font-mono text-muted-foreground">
                    {((count / vocabulary.total_tokens) * 100).toFixed(2)}%
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  )
}

// ============================================================================
// Concordance Content
// ============================================================================

function ConcordanceContent({ dataset }: { dataset: string }) {
  const [searchGloss, setSearchGloss] = useState('')
  const [contextSize, setContextSize] = useState(5)
  const concordanceMutation = useConcordanceMutation()

  const handleSearch = () => {
    if (!searchGloss.trim()) return
    concordanceMutation.mutate({
      dataset,
      gloss: searchGloss.trim(),
      contextWindow: contextSize,
    })
  }

  return (
    <div className="space-y-4">
      {/* Search Controls */}
      <div className="flex gap-3 items-end">
        <div className="flex-1 max-w-md">
          <label className="text-xs font-medium text-muted-foreground mb-1 block">
            Search Gloss
          </label>
          <Input
            value={searchGloss}
            onChange={(e) => setSearchGloss(e.target.value)}
            onKeyDown={(e) => e.key === 'Enter' && handleSearch()}
            placeholder="e.g., HELLO, THANK-YOU"
            className="rounded-none font-mono"
          />
        </div>
        <div className="w-32">
          <label className="text-xs font-medium text-muted-foreground mb-1 block">
            Context: {contextSize}
          </label>
          <input
            type="range"
            min="1"
            max="10"
            value={contextSize}
            onChange={(e) => setContextSize(parseInt(e.target.value))}
            className="w-full h-2 bg-muted cursor-pointer"
          />
        </div>
        <Button
          onClick={handleSearch}
          disabled={!searchGloss.trim() || concordanceMutation.isPending}
          className="rounded-none"
        >
          {concordanceMutation.isPending ? (
            <Loader2 className="w-4 h-4 animate-spin" />
          ) : (
            <Search className="w-4 h-4" />
          )}
          <span className="ml-2">Search</span>
        </Button>
      </div>

      {/* Results */}
      {concordanceMutation.data ? (
        <div className="border">
          <div className="px-3 py-2 bg-muted/50 border-b flex justify-between items-center">
            <span className="text-sm font-semibold">
              Results for "{concordanceMutation.data.gloss}"
            </span>
            <span className="text-xs text-muted-foreground">
              {concordanceMutation.data.total_occurrences} occurrences
            </span>
          </div>
          <div className="max-h-[400px] overflow-auto">
            {concordanceMutation.data.entries.length > 0 ? (
              concordanceMutation.data.entries.map((entry, i) => (
                <div
                  key={i}
                  className="flex items-center border-b last:border-b-0 hover:bg-muted/20 group"
                >
                  <div className="flex-1 text-right px-2 py-1.5 text-sm font-mono text-muted-foreground truncate">
                    {entry.left_context.join(' ')}
                  </div>
                  <div className="px-2 py-1 bg-primary text-primary-foreground text-sm font-mono font-bold">
                    {entry.target}
                  </div>
                  <div className="flex-1 text-left px-2 py-1.5 text-sm font-mono text-muted-foreground truncate">
                    {entry.right_context.join(' ')}
                  </div>
                  <div className="px-2 text-xs text-muted-foreground opacity-0 group-hover:opacity-100">
                    {entry.sample_id}
                  </div>
                </div>
              ))
            ) : (
              <div className="p-8 text-center text-muted-foreground">No results found</div>
            )}
          </div>
        </div>
      ) : concordanceMutation.isError ? (
        <div className="border border-destructive/50 bg-destructive/10 p-4 text-destructive">
          Error: {(concordanceMutation.error as Error).message}
        </div>
      ) : (
        <div className="border p-8 text-center text-muted-foreground">
          <Search className="w-8 h-8 mx-auto mb-2 opacity-50" />
          <p>Enter a gloss to search for concordance lines</p>
        </div>
      )}
    </div>
  )
}

// ============================================================================
// N-grams Content
// ============================================================================

function NgramsContent({ dataset }: { dataset: string }) {
  const [ngramSize, setNgramSize] = useState(2)
  const [minFreq, setMinFreq] = useState(2)

  const { data, isLoading, isError, error } = useNgrams(dataset, ngramSize, minFreq)

  return (
    <div className="space-y-4">
      {/* Controls */}
      <div className="flex gap-4 items-end">
        <div>
          <label className="text-xs font-medium text-muted-foreground mb-1 block">N-gram Size</label>
          <div className="flex gap-1">
            {[2, 3, 4, 5].map((n) => (
              <button
                key={n}
                onClick={() => setNgramSize(n)}
                className={`px-3 py-1 text-sm font-mono border ${
                  ngramSize === n
                    ? 'bg-primary text-primary-foreground border-primary'
                    : 'bg-background hover:bg-muted border-border'
                }`}
              >
                {n}
              </button>
            ))}
          </div>
        </div>
        <div className="w-40">
          <label className="text-xs font-medium text-muted-foreground mb-1 block">
            Min Frequency: {minFreq}
          </label>
          <input
            type="range"
            min="1"
            max="20"
            value={minFreq}
            onChange={(e) => setMinFreq(parseInt(e.target.value))}
            className="w-full h-2 bg-muted cursor-pointer"
          />
        </div>
      </div>

      {/* Results */}
      {isLoading ? (
        <div className="border p-8 text-center">
          <Loader2 className="w-6 h-6 animate-spin mx-auto" />
        </div>
      ) : isError ? (
        <div className="border border-destructive/50 bg-destructive/10 p-4 text-destructive">
          Error: {(error as Error).message}
        </div>
      ) : data ? (
        <div className="space-y-3">
          {/* Stats */}
          <div className="grid grid-cols-3 gap-3">
            <StatCard label={`Total ${ngramSize}-grams`} value={data.total_ngrams.toLocaleString()} />
            <StatCard label="Unique (filtered)" value={data.ngrams.length.toLocaleString()} />
            <StatCard
              label="Max Frequency"
              value={data.ngrams[0]?.frequency.toLocaleString() || '0'}
            />
          </div>

          {/* Table */}
          <div className="border">
            <div className="px-3 py-2 bg-muted/50 border-b">
              <span className="text-sm font-semibold">{ngramSize}-grams (freq &gt;= {minFreq})</span>
            </div>
            <div className="max-h-[350px] overflow-auto">
              <table className="w-full text-sm">
                <thead className="bg-muted/30 sticky top-0">
                  <tr>
                    <th className="text-left px-3 py-2 font-medium w-12">#</th>
                    <th className="text-left px-3 py-2 font-medium">N-gram</th>
                    <th className="text-right px-3 py-2 font-medium w-24">Frequency</th>
                  </tr>
                </thead>
                <tbody>
                  {data.ngrams.slice(0, 100).map((entry, i) => (
                    <tr key={i} className="border-t hover:bg-muted/20">
                      <td className="px-3 py-1.5 text-muted-foreground font-mono text-xs">
                        {i + 1}
                      </td>
                      <td className="px-3 py-1.5 font-mono">
                        {entry.ngram.map((g, j) => (
                          <span key={j}>
                            {j > 0 && <span className="text-muted-foreground mx-1">+</span>}
                            <span className="px-1 py-0.5 bg-primary/10 text-primary">{g}</span>
                          </span>
                        ))}
                      </td>
                      <td className="px-3 py-1.5 text-right font-mono">
                        {entry.frequency.toLocaleString()}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        </div>
      ) : null}
    </div>
  )
}

// ============================================================================
// Co-occurrence Content
// ============================================================================

function CooccurrenceContent({ dataset }: { dataset: string }) {
  const [topN, setTopN] = useState(20)
  const [windowSize, setWindowSize] = useState(2)

  const { data, isLoading, isError, error } = useCooccurrenceMatrix(dataset, topN, windowSize)

  const maxValue = useMemo(() => {
    if (!data?.matrix) return 1
    return Math.max(...data.matrix.flat()) || 1
  }, [data?.matrix])

  const getCellColor = (value: number) => {
    if (value === 0) return 'bg-muted/30'
    const intensity = Math.min(value / (maxValue * 0.5), 1)
    if (intensity < 0.25) return 'bg-orange-100 dark:bg-orange-900/30'
    if (intensity < 0.5) return 'bg-orange-300 dark:bg-orange-700/50'
    if (intensity < 0.75) return 'bg-orange-500 dark:bg-orange-600 text-white'
    return 'bg-orange-700 dark:bg-orange-500 text-white'
  }

  return (
    <div className="space-y-4">
      {/* Controls */}
      <div className="flex gap-4 items-end">
        <div className="w-40">
          <label className="text-xs font-medium text-muted-foreground mb-1 block">
            Top N Glosses: {topN}
          </label>
          <input
            type="range"
            min="10"
            max="40"
            value={topN}
            onChange={(e) => setTopN(parseInt(e.target.value))}
            className="w-full h-2 bg-muted cursor-pointer"
          />
        </div>
        <div className="w-40">
          <label className="text-xs font-medium text-muted-foreground mb-1 block">
            Window Size: {windowSize}
          </label>
          <input
            type="range"
            min="1"
            max="5"
            value={windowSize}
            onChange={(e) => setWindowSize(parseInt(e.target.value))}
            className="w-full h-2 bg-muted cursor-pointer"
          />
        </div>
      </div>

      {/* Matrix */}
      {isLoading ? (
        <div className="border p-8 text-center">
          <Loader2 className="w-6 h-6 animate-spin mx-auto" />
        </div>
      ) : isError ? (
        <div className="border border-destructive/50 bg-destructive/10 p-4 text-destructive">
          Error: {(error as Error).message}
        </div>
      ) : data ? (
        <div className="border overflow-auto">
          <div className="px-3 py-2 bg-muted/50 border-b">
            <span className="text-sm font-semibold">
              Co-occurrence Matrix ({data.glosses.length} glosses)
            </span>
          </div>
          <div className="p-2 overflow-auto max-h-[400px]">
            <div className="inline-block">
              {/* Header row */}
              <div className="flex">
                <div className="w-20 flex-shrink-0" />
                {data.glosses.map((g) => (
                  <div
                    key={g}
                    className="w-6 h-20 flex items-end justify-center"
                    title={g}
                  >
                    <span className="text-[8px] font-mono transform -rotate-90 origin-bottom-left whitespace-nowrap truncate max-w-[70px]">
                      {g}
                    </span>
                  </div>
                ))}
              </div>
              {/* Matrix rows */}
              {data.matrix.map((row, i) => (
                <div key={i} className="flex">
                  <div
                    className="w-20 flex-shrink-0 text-[9px] font-mono flex items-center justify-end pr-1 truncate"
                    title={data.glosses[i]}
                  >
                    {data.glosses[i]}
                  </div>
                  {row.map((value, j) => (
                    <div
                      key={j}
                      className={`w-6 h-6 flex items-center justify-center text-[8px] font-mono ${getCellColor(value)} border border-background/50`}
                      title={`${data.glosses[i]} + ${data.glosses[j]}: ${value}`}
                    >
                      {value > 0 && value}
                    </div>
                  ))}
                </div>
              ))}
            </div>
          </div>
        </div>
      ) : null}
    </div>
  )
}

// ============================================================================
// Duration Content
// ============================================================================

function DurationContent({ dataset }: { dataset: string }) {
  const { data, isLoading, isError, error } = useDurationAnalysis(dataset)

  return (
    <div className="space-y-4">
      {isLoading ? (
        <div className="border p-8 text-center">
          <Loader2 className="w-6 h-6 animate-spin mx-auto" />
        </div>
      ) : isError ? (
        <div className="border border-destructive/50 bg-destructive/10 p-4 text-destructive">
          Error: {(error as Error).message}
        </div>
      ) : data ? (
        <div className="space-y-3">
          <StatCard label="Glosses with Timing" value={data.total_glosses.toLocaleString()} />

          <div className="border">
            <div className="px-3 py-2 bg-muted/50 border-b">
              <span className="text-sm font-semibold">Duration Statistics by Gloss</span>
            </div>
            <div className="max-h-[400px] overflow-auto">
              <table className="w-full text-sm">
                <thead className="bg-muted/30 sticky top-0">
                  <tr>
                    <th className="text-left px-3 py-2 font-medium">Gloss</th>
                    <th className="text-right px-3 py-2 font-medium">Count</th>
                    <th className="text-right px-3 py-2 font-medium">Mean (s)</th>
                    <th className="text-right px-3 py-2 font-medium">Std</th>
                    <th className="text-right px-3 py-2 font-medium">Min</th>
                    <th className="text-right px-3 py-2 font-medium">Max</th>
                  </tr>
                </thead>
                <tbody>
                  {data.stats.slice(0, 50).map((stat) => (
                    <tr key={stat.gloss} className="border-t hover:bg-muted/20">
                      <td className="px-3 py-1.5 font-mono">{stat.gloss}</td>
                      <td className="px-3 py-1.5 text-right font-mono">{stat.count}</td>
                      <td className="px-3 py-1.5 text-right font-mono">
                        {stat.mean_duration.toFixed(3)}
                      </td>
                      <td className="px-3 py-1.5 text-right font-mono text-muted-foreground">
                        {stat.std_duration.toFixed(3)}
                      </td>
                      <td className="px-3 py-1.5 text-right font-mono text-muted-foreground">
                        {stat.min_duration.toFixed(3)}
                      </td>
                      <td className="px-3 py-1.5 text-right font-mono text-muted-foreground">
                        {stat.max_duration.toFixed(3)}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        </div>
      ) : null}
    </div>
  )
}

// ============================================================================
// Minimal Pairs Content
// ============================================================================

function MinimalPairsContent({ dataset }: { dataset: string }) {
  const [threshold, setThreshold] = useState(0.7)

  const { data, isLoading, isError, error } = useMinimalPairs(dataset, threshold, 100)

  return (
    <div className="space-y-4">
      {/* Controls */}
      <div className="w-48">
        <label className="text-xs font-medium text-muted-foreground mb-1 block">
          Similarity Threshold: {threshold.toFixed(2)}
        </label>
        <input
          type="range"
          min="0.5"
          max="0.95"
          step="0.05"
          value={threshold}
          onChange={(e) => setThreshold(parseFloat(e.target.value))}
          className="w-full h-2 bg-muted cursor-pointer"
        />
      </div>

      {/* Results */}
      {isLoading ? (
        <div className="border p-8 text-center">
          <Loader2 className="w-6 h-6 animate-spin mx-auto" />
        </div>
      ) : isError ? (
        <div className="border border-destructive/50 bg-destructive/10 p-4 text-destructive">
          Error: {(error as Error).message}
        </div>
      ) : data ? (
        <div className="space-y-3">
          {/* Stats */}
          <div className="grid grid-cols-3 gap-3">
            <StatCard label="Vocabulary Size" value={data.vocabulary_size.toLocaleString()} />
            <StatCard label="Pairs Found" value={data.total_pairs.toLocaleString()} />
            <StatCard label="Threshold" value={data.similarity_threshold.toFixed(2)} />
          </div>

          {/* Table */}
          <div className="border">
            <div className="px-3 py-2 bg-muted/50 border-b">
              <span className="text-sm font-semibold">Minimal Pairs</span>
            </div>
            <div className="max-h-[350px] overflow-auto">
              <table className="w-full text-sm">
                <thead className="bg-muted/30 sticky top-0">
                  <tr>
                    <th className="text-left px-3 py-2 font-medium">Gloss 1</th>
                    <th className="text-left px-3 py-2 font-medium">Gloss 2</th>
                    <th className="text-right px-3 py-2 font-medium">Similarity</th>
                    <th className="text-left px-3 py-2 font-medium">Difference</th>
                  </tr>
                </thead>
                <tbody>
                  {data.pairs.map((pair, i) => (
                    <tr key={i} className="border-t hover:bg-muted/20">
                      <td className="px-3 py-1.5 font-mono">{pair.gloss1}</td>
                      <td className="px-3 py-1.5 font-mono">{pair.gloss2}</td>
                      <td className="px-3 py-1.5 text-right font-mono">
                        {pair.similarity.toFixed(2)}
                      </td>
                      <td className="px-3 py-1.5 text-xs text-muted-foreground">
                        {pair.difference_type}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        </div>
      ) : null}
    </div>
  )
}

// ============================================================================
// Stat Card Component
// ============================================================================

function StatCard({ label, value }: { label: string; value: string }) {
  return (
    <div className="border p-3">
      <div className="text-xl font-bold font-mono">{value}</div>
      <div className="text-xs text-muted-foreground">{label}</div>
    </div>
  )
}

export default AnalysisHub

// Re-export all analysis components
export { AnalysisLayout } from './AnalysisLayout'
export { VocabularyAnalysis as Vocabulary } from './Vocabulary'
export { ConcordanceAnalysis as Concordance } from './Concordance'
export { NgramsAnalysis as Ngrams } from './Ngrams'
export { CooccurrenceAnalysis as Cooccurrence } from './Cooccurrence'
export { QualityAnalysis as Quality } from './Quality'
export { ReliabilityAnalysis as Reliability } from './Reliability'
export { NonManualAnalysis as NonManual } from './NonManual'
export { PhonologyAnalysis as Phonology } from './Phonology'
export { CrossDatasetAnalysis as CrossDataset } from './CrossDataset'
export { EmbeddingsAnalysis as Embeddings } from './Embeddings'
