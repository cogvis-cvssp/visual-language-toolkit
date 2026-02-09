import { useState, useMemo, useCallback } from 'react'
import { Link, useNavigate } from 'react-router-dom'
import { useQuery, useMutation } from '@tanstack/react-query'
import {
  Search,
  Database,
  Loader2,
  ArrowLeft,
  Play,
  ChevronDown,
  ChevronUp,
  BarChart3,
  Clock,
  Layers,
  Table,
  GitCompare,
  ExternalLink,
  Settings2,
  AlertCircle,
  CheckCircle,
} from 'lucide-react'
import { Card, CardContent, CardDescription, CardHeader, CardTitle, CardStat } from '@/components/ui/Card'
import { Button } from '@/components/ui/Button'
import { Input } from '@/components/ui/Input'
import * as api from '@/api'
import type { ConcordanceEntry, ConcordanceResponse } from '@/api'
import { cn, formatTime } from '@/lib/utils'

// ============================================================================
// Types
// ============================================================================

interface CrossDatasetSearchResult {
  gloss: string
  datasets: string[]
  totalMatches: number
  resultsByDataset: Record<string, ConcordanceResponse>
}

interface DatasetDurationStats {
  dataset: string
  count: number
  mean: number
  median: number
  std: number
  min: number
  max: number
}

// ============================================================================
// Main Component
// ============================================================================

export function CrossDatasetAnalysis() {
  const navigate = useNavigate()

  // State
  const [searchGloss, setSearchGloss] = useState('')
  const [contextSize, setContextSize] = useState(3)
  const [caseSensitive, setCaseSensitive] = useState(false)
  const [selectedDatasets, setSelectedDatasets] = useState<string[]>([])
  const [expandedDatasets, setExpandedDatasets] = useState<Set<string>>(new Set())
  const [searchResult, setSearchResult] = useState<CrossDatasetSearchResult | null>(null)
  const [activeTab, setActiveTab] = useState<'results' | 'duration' | 'context' | 'parallel'>('results')

  // Fetch available datasets
  const { data: datasets, isLoading: isLoadingDatasets } = useQuery({
    queryKey: ['datasets-list'],
    queryFn: api.listDatasets,
  })

  // Validate dataset accessibility
  const { data: validationResult } = useQuery({
    queryKey: ['dataset-validation'],
    queryFn: () => api.validateDatasetConnections(),
    staleTime: 5 * 60 * 1000,
    retry: 0,
  })

  // Filter to only accessible datasets
  const accessibleDatasets = useMemo(() => {
    if (!datasets || !validationResult) return []
    return datasets.filter(d => {
      const id = d.name.toLowerCase()
      const builtinStatus = validationResult.builtin?.[id]
      const userStatus = validationResult.user?.[id]
      return builtinStatus?.accessible === true || userStatus?.accessible === true
    })
  }, [datasets, validationResult])

  // Auto-select all accessible datasets when loaded
  useMemo(() => {
    if (accessibleDatasets.length > 0 && selectedDatasets.length === 0) {
      setSelectedDatasets(accessibleDatasets.map(d => d.name))
    }
  }, [accessibleDatasets, selectedDatasets.length])

  // Mutation for cross-dataset search
  const searchMutation = useMutation({
    mutationFn: async ({ gloss, datasets: targetDatasets, contextWindow }: {
      gloss: string
      datasets: string[]
      contextWindow: number
    }) => {
      // Search across all selected datasets in parallel
      const results = await Promise.all(
        targetDatasets.map(async (dataset) => {
          try {
            const result = await api.buildConcordance(dataset, gloss, contextWindow)
            return { dataset, result, error: null }
          } catch (error) {
            return { dataset, result: null, error }
          }
        })
      )

      const resultsByDataset: Record<string, ConcordanceResponse> = {}
      let totalMatches = 0

      for (const { dataset, result } of results) {
        if (result && result.total_occurrences > 0) {
          resultsByDataset[dataset] = result
          totalMatches += result.total_occurrences
        }
      }

      return {
        gloss,
        datasets: Object.keys(resultsByDataset),
        totalMatches,
        resultsByDataset,
      }
    },
    onSuccess: (data) => {
      setSearchResult(data)
      // Expand first dataset by default
      if (data.datasets.length > 0) {
        setExpandedDatasets(new Set([data.datasets[0]]))
      }
    },
  })

  // Handlers
  const handleSearch = useCallback(() => {
    if (!searchGloss.trim() || selectedDatasets.length === 0) return
    const gloss = caseSensitive ? searchGloss.trim() : searchGloss.trim().toUpperCase()
    searchMutation.mutate({
      gloss,
      datasets: selectedDatasets,
      contextWindow: contextSize,
    })
  }, [searchGloss, selectedDatasets, contextSize, caseSensitive, searchMutation])

  const handleKeyDown = (e: React.KeyboardEvent) => {
    if (e.key === 'Enter') {
      handleSearch()
    }
  }

  const toggleDatasetSelection = (dataset: string) => {
    setSelectedDatasets(prev =>
      prev.includes(dataset)
        ? prev.filter(d => d !== dataset)
        : [...prev, dataset]
    )
  }

  const toggleDatasetExpanded = (dataset: string) => {
    setExpandedDatasets(prev => {
      const next = new Set(prev)
      if (next.has(dataset)) {
        next.delete(dataset)
      } else {
        next.add(dataset)
      }
      return next
    })
  }

  const selectAllDatasets = () => {
    if (accessibleDatasets.length > 0) {
      setSelectedDatasets(accessibleDatasets.map(d => d.name))
    }
  }

  const deselectAllDatasets = () => {
    setSelectedDatasets([])
  }

  // Computed stats
  const durationStats = useMemo((): DatasetDurationStats[] => {
    if (!searchResult) return []

    return Object.entries(searchResult.resultsByDataset).map(([dataset, result]) => {
      const durations = result.entries
        .filter(e => e.duration !== undefined && e.duration !== null)
        .map(e => e.duration!)

      if (durations.length === 0) {
        return {
          dataset,
          count: result.total_occurrences,
          mean: 0,
          median: 0,
          std: 0,
          min: 0,
          max: 0,
        }
      }

      const sorted = [...durations].sort((a, b) => a - b)
      const mean = durations.reduce((a, b) => a + b, 0) / durations.length
      const median = sorted[Math.floor(sorted.length / 2)]
      const variance = durations.reduce((sum, d) => sum + Math.pow(d - mean, 2), 0) / durations.length
      const std = Math.sqrt(variance)

      return {
        dataset,
        count: result.total_occurrences,
        mean,
        median,
        std,
        min: sorted[0],
        max: sorted[sorted.length - 1],
      }
    })
  }, [searchResult])

  // Context patterns (common preceding/following glosses)
  const contextPatterns = useMemo(() => {
    if (!searchResult) return { before: {}, after: {} }

    const before: Record<string, Record<string, number>> = {}
    const after: Record<string, Record<string, number>> = {}

    for (const [dataset, result] of Object.entries(searchResult.resultsByDataset)) {
      before[dataset] = {}
      after[dataset] = {}

      for (const entry of result.entries) {
        // Count preceding glosses
        if (entry.left_context.length > 0) {
          const prevGloss = entry.left_context[entry.left_context.length - 1]
          before[dataset][prevGloss] = (before[dataset][prevGloss] || 0) + 1
        }

        // Count following glosses
        if (entry.right_context.length > 0) {
          const nextGloss = entry.right_context[0]
          after[dataset][nextGloss] = (after[dataset][nextGloss] || 0) + 1
        }
      }
    }

    return { before, after }
  }, [searchResult])

  return (
    <div className="p-6 max-w-7xl mx-auto">
      {/* Header */}
      <div className="mb-8">
        <Link
          to="/analysis"
          className="inline-flex items-center gap-2 text-muted-foreground hover:text-foreground mb-4"
        >
          <ArrowLeft className="w-4 h-4" />
          Back to Analysis Hub
        </Link>
        <h1 className="text-3xl font-bold flex items-center gap-3">
          <GitCompare className="w-8 h-8 text-indigo-500" />
          Cross-Dataset Comparison
        </h1>
        <p className="text-muted-foreground mt-2">
          Find the same gloss across different datasets - compare dictionary examples with corpus productions
        </p>
      </div>

      {/* Search Section */}
      <Card className="mb-6">
        <CardHeader className="pb-3">
          <CardTitle className="text-sm flex items-center gap-2">
            <Search className="w-4 h-4" />
            Search Configuration
          </CardTitle>
        </CardHeader>
        <CardContent>
          {/* Dataset Selection */}
          <div className="mb-4">
            <div className="flex items-center justify-between mb-2">
              <label className="text-sm font-medium flex items-center gap-2">
                <Database className="w-4 h-4" />
                Datasets to Search
              </label>
              <div className="flex gap-2">
                <Button variant="ghost" size="sm" onClick={selectAllDatasets}>
                  Select All
                </Button>
                <Button variant="ghost" size="sm" onClick={deselectAllDatasets}>
                  Clear
                </Button>
              </div>
            </div>
            {isLoadingDatasets ? (
              <div className="flex items-center gap-2 text-muted-foreground">
                <Loader2 className="w-4 h-4 animate-spin" />
                Loading datasets...
              </div>
            ) : accessibleDatasets.length > 0 ? (
              <div className="flex flex-wrap gap-2">
                {accessibleDatasets.map((dataset) => (
                  <button
                    key={dataset.name}
                    onClick={() => toggleDatasetSelection(dataset.name)}
                    className={cn(
                      'px-3 py-1.5 text-sm font-mono border transition-colors',
                      selectedDatasets.includes(dataset.name)
                        ? 'bg-primary text-primary-foreground border-primary'
                        : 'bg-background hover:bg-muted border-border'
                    )}
                  >
                    {selectedDatasets.includes(dataset.name) && (
                      <CheckCircle className="w-3 h-3 inline mr-1" />
                    )}
                    {dataset.name.toUpperCase()}
                  </button>
                ))}
              </div>
            ) : (
              <div className="text-muted-foreground">No datasets available</div>
            )}
          </div>

          {/* Search Input */}
          <div className="flex flex-col md:flex-row gap-4">
            <div className="flex-1">
              <label className="text-sm font-medium mb-2 block">Gloss to Search</label>
              <div className="relative">
                <Search className="absolute left-3 top-1/2 -translate-y-1/2 w-4 h-4 text-muted-foreground" />
                <Input
                  placeholder="Enter a gloss (e.g., HELLO, THANK-YOU)"
                  value={searchGloss}
                  onChange={(e) => setSearchGloss(e.target.value)}
                  onKeyDown={handleKeyDown}
                  className="pl-10"
                />
              </div>
            </div>

            <div className="w-full md:w-40">
              <label className="text-sm font-medium mb-2 block flex items-center gap-2">
                <Settings2 className="w-4 h-4" />
                Context: {contextSize}
              </label>
              <input
                type="range"
                min="1"
                max="10"
                value={contextSize}
                onChange={(e) => setContextSize(parseInt(e.target.value))}
                className="w-full h-2 bg-muted rounded-sm appearance-none cursor-pointer"
              />
            </div>

            <div className="flex items-end gap-4">
              <label className="flex items-center gap-2 text-sm pb-2">
                <input
                  type="checkbox"
                  checked={caseSensitive}
                  onChange={(e) => setCaseSensitive(e.target.checked)}
                  className="rounded border-border"
                />
                Case Sensitive
              </label>

              <Button
                onClick={handleSearch}
                disabled={!searchGloss.trim() || selectedDatasets.length === 0 || searchMutation.isPending}
              >
                {searchMutation.isPending ? (
                  <>
                    <Loader2 className="w-4 h-4 mr-2 animate-spin" />
                    Searching...
                  </>
                ) : (
                  <>
                    <Search className="w-4 h-4 mr-2" />
                    Search All
                  </>
                )}
              </Button>
            </div>
          </div>
        </CardContent>
      </Card>

      {/* Results */}
      {searchResult ? (
        <>
          {/* Results Overview */}
          <Card className="mb-6">
            <CardHeader className="pb-3">
              <CardTitle className="flex items-center gap-2">
                <BarChart3 className="w-5 h-5" />
                Results for "{searchResult.gloss}"
              </CardTitle>
              <CardDescription>
                Found {searchResult.totalMatches.toLocaleString()} matches across {searchResult.datasets.length} datasets
              </CardDescription>
            </CardHeader>
            <CardContent>
              {/* Stats Grid */}
              <div className="grid grid-cols-2 md:grid-cols-4 gap-4 mb-6">
                <CardStat
                  label="Total Matches"
                  value={searchResult.totalMatches.toLocaleString()}
                  mono
                />
                <CardStat
                  label="Datasets with Matches"
                  value={`${searchResult.datasets.length} / ${selectedDatasets.length}`}
                  mono
                />
                <CardStat
                  label="Avg per Dataset"
                  value={(searchResult.totalMatches / searchResult.datasets.length || 0).toFixed(1)}
                  mono
                />
                <CardStat
                  label="Most Matches"
                  value={searchResult.datasets.length > 0
                    ? `${Object.values(searchResult.resultsByDataset).reduce((max, r) =>
                        r.total_occurrences > max ? r.total_occurrences : max, 0
                      )}`
                    : '-'
                  }
                  description={searchResult.datasets.length > 0
                    ? Object.entries(searchResult.resultsByDataset).reduce((maxD, [d, r]) =>
                        r.total_occurrences > (searchResult.resultsByDataset[maxD]?.total_occurrences || 0) ? d : maxD
                      , searchResult.datasets[0]).toUpperCase()
                    : undefined
                  }
                  mono
                />
              </div>

              {/* Distribution Bar Chart */}
              <div className="border p-4">
                <h4 className="text-sm font-medium mb-3">Distribution by Dataset</h4>
                <div className="space-y-2">
                  {Object.entries(searchResult.resultsByDataset)
                    .sort((a, b) => b[1].total_occurrences - a[1].total_occurrences)
                    .map(([dataset, result]) => {
                      const percentage = (result.total_occurrences / searchResult.totalMatches) * 100
                      return (
                        <div key={dataset} className="flex items-center gap-3">
                          <div className="w-24 text-sm font-mono text-right">
                            {dataset.toUpperCase()}
                          </div>
                          <div className="flex-1 h-6 bg-muted relative">
                            <div
                              className="h-full bg-primary transition-all"
                              style={{ width: `${percentage}%` }}
                            />
                            <span className="absolute right-2 top-1/2 -translate-y-1/2 text-xs font-mono">
                              {result.total_occurrences}
                            </span>
                          </div>
                          <div className="w-16 text-sm text-muted-foreground text-right">
                            {percentage.toFixed(1)}%
                          </div>
                        </div>
                      )
                    })}
                </div>
              </div>
            </CardContent>
          </Card>

          {/* Tabs */}
          <div className="border-b mb-6">
            <div className="flex gap-1">
              {[
                { id: 'results', label: 'Matches by Dataset', icon: Layers },
                { id: 'duration', label: 'Duration Analysis', icon: Clock },
                { id: 'context', label: 'Context Patterns', icon: Table },
                { id: 'parallel', label: 'Parallel View', icon: GitCompare },
              ].map((tab) => {
                const Icon = tab.icon
                return (
                  <button
                    key={tab.id}
                    onClick={() => setActiveTab(tab.id as typeof activeTab)}
                    className={cn(
                      'flex items-center gap-2 px-4 py-2 text-sm font-medium border-b-2 transition-colors',
                      activeTab === tab.id
                        ? 'border-primary text-foreground'
                        : 'border-transparent text-muted-foreground hover:text-foreground'
                    )}
                  >
                    <Icon className="w-4 h-4" />
                    {tab.label}
                  </button>
                )
              })}
            </div>
          </div>

          {/* Tab Content */}
          {activeTab === 'results' && (
            <MatchesByDataset
              searchResult={searchResult}
              expandedDatasets={expandedDatasets}
              toggleExpanded={toggleDatasetExpanded}
              navigate={navigate}
            />
          )}

          {activeTab === 'duration' && (
            <DurationAnalysis
              durationStats={durationStats}
              searchResult={searchResult}
            />
          )}

          {activeTab === 'context' && (
            <ContextPatterns
              contextPatterns={contextPatterns}
              searchResult={searchResult}
            />
          )}

          {activeTab === 'parallel' && (
            <ParallelView
              searchResult={searchResult}
              navigate={navigate}
            />
          )}
        </>
      ) : searchMutation.isError ? (
        <Card>
          <CardContent className="py-8 text-center">
            <AlertCircle className="w-12 h-12 mx-auto mb-4 text-destructive" />
            <p className="text-destructive">
              Error: {(searchMutation.error as Error).message}
            </p>
          </CardContent>
        </Card>
      ) : selectedDatasets.length === 0 ? (
        <Card className="h-64 flex items-center justify-center">
          <div className="text-center text-muted-foreground">
            <Database className="w-12 h-12 mx-auto mb-4 opacity-50" />
            <p>Select at least one dataset to search</p>
          </div>
        </Card>
      ) : (
        <Card className="h-64 flex items-center justify-center">
          <div className="text-center text-muted-foreground">
            <Search className="w-12 h-12 mx-auto mb-4 opacity-50" />
            <p>Enter a gloss and click "Search All" to compare across datasets</p>
          </div>
        </Card>
      )}
    </div>
  )
}

// ============================================================================
// Matches by Dataset Panel
// ============================================================================

interface MatchesByDatasetProps {
  searchResult: CrossDatasetSearchResult
  expandedDatasets: Set<string>
  toggleExpanded: (dataset: string) => void
  navigate: ReturnType<typeof useNavigate>
}

function MatchesByDataset({ searchResult, expandedDatasets, toggleExpanded, navigate }: MatchesByDatasetProps) {
  return (
    <div className="space-y-4">
      {Object.entries(searchResult.resultsByDataset)
        .sort((a, b) => b[1].total_occurrences - a[1].total_occurrences)
        .map(([dataset, result]) => {
          const isExpanded = expandedDatasets.has(dataset)
          return (
            <Card key={dataset}>
              <CardHeader
                className="cursor-pointer hover:bg-muted/50 transition-colors"
                onClick={() => toggleExpanded(dataset)}
              >
                <div className="flex items-center justify-between">
                  <CardTitle className="flex items-center gap-2">
                    <Database className="w-4 h-4" />
                    {dataset.toUpperCase()}
                    <span className="text-sm font-normal text-muted-foreground">
                      ({result.total_occurrences} matches)
                    </span>
                  </CardTitle>
                  {isExpanded ? (
                    <ChevronUp className="w-5 h-5" />
                  ) : (
                    <ChevronDown className="w-5 h-5" />
                  )}
                </div>
              </CardHeader>
              {isExpanded && (
                <CardContent>
                  <div className="max-h-96 overflow-auto space-y-2">
                    {result.entries.map((entry, i) => (
                      <MatchEntry
                        key={i}
                        entry={entry}
                        dataset={dataset}
                        navigate={navigate}
                      />
                    ))}
                  </div>
                </CardContent>
              )}
            </Card>
          )
        })}
    </div>
  )
}

interface MatchEntryProps {
  entry: ConcordanceEntry
  dataset: string
  navigate: ReturnType<typeof useNavigate>
}

function MatchEntry({ entry, dataset, navigate }: MatchEntryProps) {
  const hasStartTime = entry.start_time !== undefined

  return (
    <div className="flex items-center gap-2 p-3 bg-muted/50 hover:bg-muted rounded-sm transition-colors group">
      {/* Sample Info */}
      <div className="w-32 flex-shrink-0">
        <div className="text-xs font-mono text-muted-foreground truncate" title={entry.sample_id}>
          {entry.sample_id}
        </div>
        {hasStartTime && entry.end_time && (
          <div className="text-xs text-muted-foreground">
            {formatTime(entry.start_time!)} - {formatTime(entry.end_time)}
          </div>
        )}
        {entry.duration && (
          <div className="text-xs text-muted-foreground">
            Duration: {(entry.duration * 1000).toFixed(0)}ms
          </div>
        )}
        {entry.signer_id && (
          <div className="text-xs text-muted-foreground">
            Signer: {entry.signer_id}
          </div>
        )}
      </div>

      {/* Context */}
      <div className="flex-1 flex items-center">
        <div className="flex-1 text-right text-sm text-muted-foreground font-mono truncate">
          {entry.left_context.join(' ')}
        </div>
        <div className="px-3 py-1 mx-2 bg-primary text-primary-foreground text-sm font-mono font-bold whitespace-nowrap">
          {entry.target}
        </div>
        <div className="flex-1 text-left text-sm text-muted-foreground font-mono truncate">
          {entry.right_context.join(' ')}
        </div>
      </div>

      {/* Actions */}
      <div className="flex items-center gap-2 opacity-0 group-hover:opacity-100 transition-opacity">
        {hasStartTime ? (
          <Button
            size="sm"
            variant="ghost"
            onClick={() => navigate(`/viewer?dataset=${dataset}&sample=${entry.sample_id}&start=${entry.start_time}`)}
            title="View in Viewer"
          >
            <Play className="w-4 h-4" />
          </Button>
        ) : (
          <Button
            size="sm"
            variant="ghost"
            onClick={() => navigate(`/viewer?dataset=${dataset}&sample=${entry.sample_id}`)}
            title="View sample"
          >
            <ExternalLink className="w-4 h-4" />
          </Button>
        )}
      </div>
    </div>
  )
}

// ============================================================================
// Duration Analysis Panel
// ============================================================================

interface DurationAnalysisProps {
  durationStats: DatasetDurationStats[]
  searchResult: CrossDatasetSearchResult
}

function DurationAnalysis({ durationStats, searchResult: _searchResult }: DurationAnalysisProps) {
  // Note: searchResult is available for future use but currently unused
  void _searchResult
  // Find datasets with timing data
  const datasetsWithTiming = durationStats.filter(d => d.mean > 0)

  // Calculate insights
  const insights = useMemo(() => {
    if (datasetsWithTiming.length < 2) return []

    const sortedByMean = [...datasetsWithTiming].sort((a, b) => b.mean - a.mean)
    const longest = sortedByMean[0]
    const shortest = sortedByMean[sortedByMean.length - 1]

    const results: string[] = []

    if (longest && shortest && longest.mean > 0 && shortest.mean > 0) {
      const diff = ((longest.mean - shortest.mean) / shortest.mean * 100).toFixed(0)
      results.push(
        `Signs in ${longest.dataset.toUpperCase()} are ${diff}% longer on average than in ${shortest.dataset.toUpperCase()}`
      )
    }

    // Check for dictionary-like datasets (typically have longer durations)
    const dictDatasets = datasetsWithTiming.filter(d =>
      d.dataset.toLowerCase().includes('dict') ||
      d.dataset.toLowerCase().includes('lexicon')
    )
    const corpusDatasets = datasetsWithTiming.filter(d => !dictDatasets.includes(d))

    if (dictDatasets.length > 0 && corpusDatasets.length > 0) {
      const dictAvg = dictDatasets.reduce((sum, d) => sum + d.mean, 0) / dictDatasets.length
      const corpusAvg = corpusDatasets.reduce((sum, d) => sum + d.mean, 0) / corpusDatasets.length

      if (dictAvg > corpusAvg) {
        const diff = ((dictAvg - corpusAvg) / corpusAvg * 100).toFixed(0)
        results.push(
          `Dictionary forms are ${diff}% longer than corpus productions`
        )
      }
    }

    return results
  }, [datasetsWithTiming])

  return (
    <div className="space-y-6">
      {/* Stats Table */}
      <Card>
        <CardHeader>
          <CardTitle className="flex items-center gap-2">
            <Clock className="w-5 h-5" />
            Duration Statistics by Dataset
          </CardTitle>
          <CardDescription>
            Comparing sign duration (in seconds) across datasets
          </CardDescription>
        </CardHeader>
        <CardContent>
          {datasetsWithTiming.length > 0 ? (
            <div className="overflow-auto">
              <table className="w-full text-sm">
                <thead className="bg-muted/50">
                  <tr>
                    <th className="text-left px-3 py-2 font-medium">Dataset</th>
                    <th className="text-right px-3 py-2 font-medium">Count</th>
                    <th className="text-right px-3 py-2 font-medium">Mean (s)</th>
                    <th className="text-right px-3 py-2 font-medium">Median (s)</th>
                    <th className="text-right px-3 py-2 font-medium">Std Dev</th>
                    <th className="text-right px-3 py-2 font-medium">Min</th>
                    <th className="text-right px-3 py-2 font-medium">Max</th>
                  </tr>
                </thead>
                <tbody>
                  {durationStats.map((stat) => (
                    <tr key={stat.dataset} className="border-t hover:bg-muted/20">
                      <td className="px-3 py-2 font-mono">{stat.dataset.toUpperCase()}</td>
                      <td className="px-3 py-2 text-right font-mono">{stat.count}</td>
                      <td className="px-3 py-2 text-right font-mono">
                        {stat.mean > 0 ? stat.mean.toFixed(3) : '-'}
                      </td>
                      <td className="px-3 py-2 text-right font-mono">
                        {stat.median > 0 ? stat.median.toFixed(3) : '-'}
                      </td>
                      <td className="px-3 py-2 text-right font-mono text-muted-foreground">
                        {stat.std > 0 ? stat.std.toFixed(3) : '-'}
                      </td>
                      <td className="px-3 py-2 text-right font-mono text-muted-foreground">
                        {stat.min > 0 ? stat.min.toFixed(3) : '-'}
                      </td>
                      <td className="px-3 py-2 text-right font-mono text-muted-foreground">
                        {stat.max > 0 ? stat.max.toFixed(3) : '-'}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          ) : (
            <div className="text-center py-8 text-muted-foreground">
              <Clock className="w-8 h-8 mx-auto mb-2 opacity-50" />
              <p>No timing data available for this gloss</p>
            </div>
          )}
        </CardContent>
      </Card>

      {/* Box Plot Visualization */}
      {datasetsWithTiming.length > 0 && (
        <Card>
          <CardHeader>
            <CardTitle>Duration Distribution</CardTitle>
            <CardDescription>Visual comparison of duration ranges</CardDescription>
          </CardHeader>
          <CardContent>
            <div className="space-y-4">
              {datasetsWithTiming.map((stat) => {
                const maxDuration = Math.max(...datasetsWithTiming.map(d => d.max))
                const scale = (val: number) => (val / maxDuration) * 100

                return (
                  <div key={stat.dataset} className="flex items-center gap-4">
                    <div className="w-24 text-sm font-mono text-right">
                      {stat.dataset.toUpperCase()}
                    </div>
                    <div className="flex-1 h-8 relative bg-muted">
                      {/* Min-Max range */}
                      <div
                        className="absolute h-2 top-3 bg-primary/30"
                        style={{
                          left: `${scale(stat.min)}%`,
                          width: `${scale(stat.max - stat.min)}%`,
                        }}
                      />
                      {/* Std dev range around mean */}
                      <div
                        className="absolute h-4 top-2 bg-primary/60"
                        style={{
                          left: `${scale(Math.max(0, stat.mean - stat.std))}%`,
                          width: `${scale(Math.min(stat.max, stat.mean + stat.std) - Math.max(0, stat.mean - stat.std))}%`,
                        }}
                      />
                      {/* Mean marker */}
                      <div
                        className="absolute w-1 h-6 top-1 bg-primary"
                        style={{ left: `${scale(stat.mean)}%` }}
                        title={`Mean: ${stat.mean.toFixed(3)}s`}
                      />
                      {/* Median marker */}
                      <div
                        className="absolute w-0.5 h-6 top-1 bg-foreground"
                        style={{ left: `${scale(stat.median)}%` }}
                        title={`Median: ${stat.median.toFixed(3)}s`}
                      />
                    </div>
                    <div className="w-20 text-xs text-muted-foreground">
                      {stat.mean.toFixed(2)}s avg
                    </div>
                  </div>
                )
              })}
            </div>
            <div className="flex items-center gap-4 mt-4 text-xs text-muted-foreground justify-center">
              <span className="flex items-center gap-1">
                <div className="w-3 h-3 bg-primary/30" /> Range
              </span>
              <span className="flex items-center gap-1">
                <div className="w-3 h-3 bg-primary/60" /> +/- 1 Std
              </span>
              <span className="flex items-center gap-1">
                <div className="w-3 h-3 bg-primary" /> Mean
              </span>
              <span className="flex items-center gap-1">
                <div className="w-3 h-3 bg-foreground" /> Median
              </span>
            </div>
          </CardContent>
        </Card>
      )}

      {/* Insights */}
      {insights.length > 0 && (
        <Card>
          <CardHeader>
            <CardTitle>Insights</CardTitle>
          </CardHeader>
          <CardContent>
            <ul className="space-y-2">
              {insights.map((insight, i) => (
                <li key={i} className="flex items-start gap-2">
                  <BarChart3 className="w-4 h-4 mt-0.5 text-primary flex-shrink-0" />
                  <span>{insight}</span>
                </li>
              ))}
            </ul>
          </CardContent>
        </Card>
      )}
    </div>
  )
}

// ============================================================================
// Context Patterns Panel
// ============================================================================

interface ContextPatternsProps {
  contextPatterns: { before: Record<string, Record<string, number>>; after: Record<string, Record<string, number>> }
  searchResult: CrossDatasetSearchResult
}

function ContextPatterns({ contextPatterns, searchResult }: ContextPatternsProps) {
  return (
    <div className="space-y-6">
      <Card>
        <CardHeader>
          <CardTitle className="flex items-center gap-2">
            <Table className="w-5 h-5" />
            Common Context Patterns
          </CardTitle>
          <CardDescription>
            Most frequent glosses appearing before and after "{searchResult.gloss}"
          </CardDescription>
        </CardHeader>
        <CardContent>
          <div className="grid md:grid-cols-2 gap-6">
            {/* Preceding Patterns */}
            <div>
              <h4 className="text-sm font-medium mb-3">Preceding Glosses (... X {searchResult.gloss})</h4>
              {Object.entries(contextPatterns.before).map(([dataset, patterns]) => {
                const sorted = Object.entries(patterns)
                  .sort((a, b) => b[1] - a[1])
                  .slice(0, 5)

                if (sorted.length === 0) return null

                return (
                  <div key={dataset} className="mb-4">
                    <div className="text-xs font-mono text-muted-foreground mb-2">
                      {dataset.toUpperCase()}
                    </div>
                    <div className="space-y-1">
                      {sorted.map(([gloss, count]) => (
                        <div key={gloss} className="flex items-center gap-2 text-sm">
                          <span className="font-mono bg-muted px-2 py-0.5">{gloss}</span>
                          <span className="text-muted-foreground">({count})</span>
                        </div>
                      ))}
                    </div>
                  </div>
                )
              })}
            </div>

            {/* Following Patterns */}
            <div>
              <h4 className="text-sm font-medium mb-3">Following Glosses ({searchResult.gloss} X ...)</h4>
              {Object.entries(contextPatterns.after).map(([dataset, patterns]) => {
                const sorted = Object.entries(patterns)
                  .sort((a, b) => b[1] - a[1])
                  .slice(0, 5)

                if (sorted.length === 0) return null

                return (
                  <div key={dataset} className="mb-4">
                    <div className="text-xs font-mono text-muted-foreground mb-2">
                      {dataset.toUpperCase()}
                    </div>
                    <div className="space-y-1">
                      {sorted.map(([gloss, count]) => (
                        <div key={gloss} className="flex items-center gap-2 text-sm">
                          <span className="font-mono bg-muted px-2 py-0.5">{gloss}</span>
                          <span className="text-muted-foreground">({count})</span>
                        </div>
                      ))}
                    </div>
                  </div>
                )
              })}
            </div>
          </div>
        </CardContent>
      </Card>
    </div>
  )
}

// ============================================================================
// Parallel View Panel
// ============================================================================

interface ParallelViewProps {
  searchResult: CrossDatasetSearchResult
  navigate: ReturnType<typeof useNavigate>
}

function ParallelView({ searchResult, navigate }: ParallelViewProps) {
  const [selectedExamples, setSelectedExamples] = useState<Record<string, number>>(() => {
    const initial: Record<string, number> = {}
    for (const dataset of searchResult.datasets) {
      initial[dataset] = 0
    }
    return initial
  })

  const handlePrev = (dataset: string) => {
    setSelectedExamples(prev => ({
      ...prev,
      [dataset]: Math.max(0, (prev[dataset] || 0) - 1)
    }))
  }

  const handleNext = (dataset: string) => {
    const entries = searchResult.resultsByDataset[dataset]?.entries || []
    const maxIndex = entries.length - 1
    setSelectedExamples(prev => ({
      ...prev,
      [dataset]: Math.min(maxIndex, (prev[dataset] || 0) + 1)
    }))
  }

  return (
    <div className="space-y-4">
      <Card>
        <CardHeader>
          <CardTitle className="flex items-center gap-2">
            <GitCompare className="w-5 h-5" />
            Side-by-Side Examples
          </CardTitle>
          <CardDescription>
            Compare how "{searchResult.gloss}" appears in different datasets
          </CardDescription>
        </CardHeader>
        <CardContent>
          <div className="grid gap-4" style={{
            gridTemplateColumns: `repeat(${Math.min(searchResult.datasets.length, 3)}, 1fr)`
          }}>
            {searchResult.datasets.map((dataset) => {
              const result = searchResult.resultsByDataset[dataset]
              const currentIndex = selectedExamples[dataset] || 0
              const entry = result.entries[currentIndex]

              if (!entry) return null

              return (
                <div key={dataset} className="border p-4">
                  {/* Dataset Header */}
                  <div className="flex items-center justify-between mb-3">
                    <div className="font-mono font-bold">{dataset.toUpperCase()}</div>
                    <div className="flex items-center gap-1">
                      <Button
                        size="sm"
                        variant="ghost"
                        onClick={() => handlePrev(dataset)}
                        disabled={currentIndex === 0}
                      >
                        <ChevronUp className="w-4 h-4" />
                      </Button>
                      <span className="text-xs text-muted-foreground">
                        {currentIndex + 1} / {result.entries.length}
                      </span>
                      <Button
                        size="sm"
                        variant="ghost"
                        onClick={() => handleNext(dataset)}
                        disabled={currentIndex >= result.entries.length - 1}
                      >
                        <ChevronDown className="w-4 h-4" />
                      </Button>
                    </div>
                  </div>

                  {/* Example Content */}
                  <div className="bg-muted/50 p-3 rounded">
                    {/* Context */}
                    <div className="text-sm font-mono mb-2">
                      <span className="text-muted-foreground">
                        {entry.left_context.slice(-3).join(' ')}
                      </span>
                      {' '}
                      <span className="bg-primary text-primary-foreground px-1">
                        {entry.target}
                      </span>
                      {' '}
                      <span className="text-muted-foreground">
                        {entry.right_context.slice(0, 3).join(' ')}
                      </span>
                    </div>

                    {/* Metadata */}
                    <div className="text-xs text-muted-foreground space-y-1">
                      <div>Sample: {entry.sample_id}</div>
                      {entry.start_time !== undefined && (
                        <div>Time: {formatTime(entry.start_time)}</div>
                      )}
                      {entry.duration !== undefined && (
                        <div>Duration: {(entry.duration * 1000).toFixed(0)}ms</div>
                      )}
                      {entry.signer_id && (
                        <div>Signer: {entry.signer_id}</div>
                      )}
                    </div>

                    {/* Action */}
                    <Button
                      size="sm"
                      variant="outline"
                      className="mt-3 w-full"
                      onClick={() => navigate(
                        `/viewer?dataset=${dataset}&sample=${entry.sample_id}${
                          entry.start_time !== undefined ? `&start=${entry.start_time}` : ''
                        }`
                      )}
                    >
                      <Play className="w-3 h-3 mr-1" />
                      View in Viewer
                    </Button>
                  </div>
                </div>
              )
            })}
          </div>
        </CardContent>
      </Card>
    </div>
  )
}

export default CrossDatasetAnalysis
