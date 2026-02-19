import { useState, useMemo, useCallback, useEffect } from 'react'
import { Link } from 'react-router-dom'
import { useMutation, useQuery } from '@tanstack/react-query'
import {
  Search,
  Database,
  Loader2,
  ArrowLeft,
  ChevronDown,
  ChevronUp,
  BarChart3,
  Clock,
  Layers,
  Table,
  GitCompare,
  Settings2,
  AlertCircle,
  Video,
  VideoOff,
} from 'lucide-react'
import { AnalysisHelp } from '@/components/AnalysisHelp'
import { Card, CardContent, CardDescription, CardHeader, CardTitle, CardStat } from '@/components/ui/Card'
import { Button } from '@/components/ui/Button'
import { Input } from '@/components/ui/Input'
import * as api from '@/api'
import type { ConcordanceResult, WorkspaceGlossComparison } from '@/types'
import { useWorkspaceStore } from '@/stores/workspaceStore'
import { WorkspaceDatasetSelector } from '@/components/WorkspaceDatasetSelector'
import { ClickableGloss } from '@/components/explore/ClickableGloss'
import { VideoPlayer } from '@/components/VideoPlayer'
import { cn, formatTime } from '@/lib/utils'
import { useSortable } from '@/hooks/useSortable'

// ============================================================================
// Types
// ============================================================================

interface CrossWorkspaceSearchResult {
  gloss: string
  workspaces: string[]
  totalMatches: number
  resultsByWorkspace: Record<string, ConcordanceResult[]>
}

// ============================================================================
// Main Component
// ============================================================================

export function CrossWorkspaceAnalysis() {
  // State
  const [searchGloss, setSearchGloss] = useState('')
  const [contextSize, setContextSize] = useState(3)
  const [selectedWorkspaces, setSelectedWorkspaces] = useState<string[]>([])
  const [expandedWorkspaces, setExpandedWorkspaces] = useState<Set<string>>(new Set())
  const [searchResult, setSearchResult] = useState<CrossWorkspaceSearchResult | null>(null)
  const [activeTab, setActiveTab] = useState<'results' | 'duration' | 'context' | 'parallel'>('results')
  const [durationStats, setDurationStats] = useState<WorkspaceGlossComparison[]>([])
  const [durationLoading, setDurationLoading] = useState(false)

  const workspaces = useWorkspaceStore((s) => s.workspaces)

  // Auto-select all workspaces on first load
  useEffect(() => {
    if (workspaces.length > 0 && selectedWorkspaces.length === 0) {
      setSelectedWorkspaces(workspaces.map((w) => w.name))
    }
  }, [workspaces, selectedWorkspaces.length])

  const toggleWorkspace = (workspace: string) => {
    setSelectedWorkspaces((prev) =>
      prev.includes(workspace)
        ? prev.filter((w) => w !== workspace)
        : [...prev, workspace]
    )
  }

  const toggleWorkspaceExpanded = (workspace: string) => {
    setExpandedWorkspaces((prev) => {
      const next = new Set(prev)
      if (next.has(workspace)) {
        next.delete(workspace)
      } else {
        next.add(workspace)
      }
      return next
    })
  }

  const selectAllWorkspaces = () => {
    setSelectedWorkspaces(workspaces.map((w) => w.name))
  }

  const deselectAllWorkspaces = () => {
    setSelectedWorkspaces([])
  }

  // Mutation for cross-workspace concordance search
  const searchMutation = useMutation({
    mutationFn: async ({ gloss, targetWorkspaces, contextWindow }: {
      gloss: string
      targetWorkspaces: string[]
      contextWindow: number
    }) => {
      // Search across all selected workspaces in parallel (cap at 200 per workspace)
      const PER_WORKSPACE_LIMIT = 200
      const results = await Promise.all(
        targetWorkspaces.map(async (workspace) => {
          try {
            const entries = await api.getCorpusConcordance(
              gloss, contextWindow, workspace, PER_WORKSPACE_LIMIT
            )
            return { workspace, entries, error: null }
          } catch (error) {
            return { workspace, entries: [] as ConcordanceResult[], error }
          }
        })
      )

      const resultsByWorkspace: Record<string, ConcordanceResult[]> = {}
      let totalMatches = 0

      for (const { workspace, entries } of results) {
        if (entries.length > 0) {
          resultsByWorkspace[workspace] = entries
          totalMatches += entries.length
        }
      }

      return {
        gloss,
        workspaces: Object.keys(resultsByWorkspace),
        totalMatches,
        resultsByWorkspace,
      }
    },
    onSuccess: (data) => {
      setSearchResult(data)
      // Expand first workspace by default
      if (data.workspaces.length > 0) {
        setExpandedWorkspaces(new Set([data.workspaces[0]]))
      }
      // Fetch duration comparison from the compare-workspaces endpoint
      if (data.workspaces.length > 0) {
        setDurationLoading(true)
        api.compareWorkspaces(data.gloss, data.workspaces)
          .then((stats) => setDurationStats(stats))
          .catch(() => setDurationStats([]))
          .finally(() => setDurationLoading(false))
      } else {
        setDurationStats([])
      }
    },
  })

  // Handlers
  const handleSearch = useCallback(() => {
    if (!searchGloss.trim() || selectedWorkspaces.length === 0) return
    const gloss = searchGloss.trim().toUpperCase()
    searchMutation.mutate({
      gloss,
      targetWorkspaces: selectedWorkspaces,
      contextWindow: contextSize,
    })
  }, [searchGloss, selectedWorkspaces, contextSize, searchMutation])

  const handleKeyDown = (e: React.KeyboardEvent) => {
    if (e.key === 'Enter') {
      handleSearch()
    }
  }

  // Context patterns (common preceding/following glosses)
  const contextPatterns = useMemo(() => {
    if (!searchResult) return { before: {}, after: {} }

    const before: Record<string, Record<string, number>> = {}
    const after: Record<string, Record<string, number>> = {}

    for (const [workspace, entries] of Object.entries(searchResult.resultsByWorkspace)) {
      before[workspace] = {}
      after[workspace] = {}

      for (const entry of entries) {
        // Count preceding glosses
        if (entry.left.length > 0) {
          const prevGloss = entry.left[entry.left.length - 1]
          before[workspace][prevGloss] = (before[workspace][prevGloss] || 0) + 1
        }

        // Count following glosses
        if (entry.right.length > 0) {
          const nextGloss = entry.right[0]
          after[workspace][nextGloss] = (after[workspace][nextGloss] || 0) + 1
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
          <GitCompare className="w-8 h-8 text-primary" />
          Cross-Workspace Comparison
          <AnalysisHelp tool="cross-workspace" />
        </h1>
        <p className="text-muted-foreground mt-2">
          Find the same gloss across different workspaces -- compare dictionary examples with corpus productions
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
          {/* Workspace Selection */}
          <div className="mb-4">
            <div className="flex items-center justify-between mb-2">
              <label className="text-sm font-medium flex items-center gap-2">
                <Database className="w-4 h-4" />
                Workspaces to Search
              </label>
              <div className="flex gap-2">
                <Button variant="ghost" size="sm" onClick={selectAllWorkspaces}>
                  Select All
                </Button>
                <Button variant="ghost" size="sm" onClick={deselectAllWorkspaces}>
                  Clear
                </Button>
              </div>
            </div>
            <WorkspaceDatasetSelector
              multiSelect
              selectedWorkspaces={selectedWorkspaces}
              onToggleWorkspace={toggleWorkspace}
            />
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

            <div className="flex items-end">
              <Button
                onClick={handleSearch}
                disabled={!searchGloss.trim() || selectedWorkspaces.length === 0 || searchMutation.isPending}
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
                Found {searchResult.totalMatches.toLocaleString()} matches across {searchResult.workspaces.length} workspace{searchResult.workspaces.length !== 1 ? 's' : ''}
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
                  label="Workspaces with Matches"
                  value={`${searchResult.workspaces.length} / ${selectedWorkspaces.length}`}
                  mono
                />
                <CardStat
                  label="Avg per Workspace"
                  value={(searchResult.totalMatches / searchResult.workspaces.length || 0).toFixed(1)}
                  mono
                />
                <CardStat
                  label="Most Matches"
                  value={searchResult.workspaces.length > 0
                    ? `${Object.values(searchResult.resultsByWorkspace).reduce((max, entries) =>
                        entries.length > max ? entries.length : max, 0
                      )}`
                    : '-'
                  }
                  description={searchResult.workspaces.length > 0
                    ? Object.entries(searchResult.resultsByWorkspace).reduce((maxW, [w, entries]) =>
                        entries.length > (searchResult.resultsByWorkspace[maxW]?.length || 0) ? w : maxW
                      , searchResult.workspaces[0])
                    : undefined
                  }
                  mono
                />
              </div>

              {/* Distribution Bar Chart */}
              <div className="border p-4">
                <h4 className="text-sm font-medium mb-3">Distribution by Workspace</h4>
                <div className="space-y-2">
                  {Object.entries(searchResult.resultsByWorkspace)
                    .sort((a, b) => b[1].length - a[1].length)
                    .map(([workspace, entries]) => {
                      const percentage = (entries.length / searchResult.totalMatches) * 100
                      return (
                        <div key={workspace} className="flex items-center gap-3">
                          <div className="w-24 text-sm font-mono text-right truncate" title={workspace}>
                            {workspace}
                          </div>
                          <div className="flex-1 h-6 bg-muted relative">
                            <div
                              className="h-full bg-primary transition-all"
                              style={{ width: `${percentage}%` }}
                            />
                            <span className="absolute right-2 top-1/2 -translate-y-1/2 text-xs font-mono">
                              {entries.length}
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
                { id: 'results', label: 'Results by Workspace', icon: Layers },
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
            <MatchesByWorkspace
              searchResult={searchResult}
              expandedWorkspaces={expandedWorkspaces}
              toggleExpanded={toggleWorkspaceExpanded}
            />
          )}

          {activeTab === 'duration' && (
            <DurationAnalysis
              durationStats={durationStats}
              loading={durationLoading}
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
      ) : selectedWorkspaces.length === 0 ? (
        <Card className="h-64 flex items-center justify-center">
          <div className="text-center text-muted-foreground">
            <Database className="w-12 h-12 mx-auto mb-4 opacity-50" />
            <p>Select at least one workspace to search</p>
          </div>
        </Card>
      ) : (
        <Card className="h-64 flex items-center justify-center">
          <div className="text-center text-muted-foreground">
            <Search className="w-12 h-12 mx-auto mb-4 opacity-50" />
            <p>Enter a gloss and click "Search All" to compare across workspaces</p>
          </div>
        </Card>
      )}
    </div>
  )
}

// ============================================================================
// Results by Workspace Panel
// ============================================================================

interface MatchesByWorkspaceProps {
  searchResult: CrossWorkspaceSearchResult
  expandedWorkspaces: Set<string>
  toggleExpanded: (workspace: string) => void
}

function MatchesByWorkspace({ searchResult, expandedWorkspaces, toggleExpanded }: MatchesByWorkspaceProps) {
  const INITIAL_SHOW = 30

  return (
    <div className="space-y-4">
      {Object.entries(searchResult.resultsByWorkspace)
        .sort((a, b) => b[1].length - a[1].length)
        .map(([workspace, entries]) => {
          const isExpanded = expandedWorkspaces.has(workspace)
          return (
            <Card key={workspace}>
              <CardHeader
                className="cursor-pointer hover:bg-muted/50 transition-colors"
                onClick={() => toggleExpanded(workspace)}
              >
                <div className="flex items-center justify-between">
                  <CardTitle className="flex items-center gap-2">
                    <Database className="w-4 h-4" />
                    {workspace}
                    <span className="text-sm font-normal text-muted-foreground">
                      ({entries.length} match{entries.length !== 1 ? 'es' : ''})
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
                <ExpandedMatchList entries={entries} initialShow={INITIAL_SHOW} />
              )}
            </Card>
          )
        })}
    </div>
  )
}

/** Lazy-loading wrapper: shows first N entries, then "Show more" button */
function ExpandedMatchList({ entries, initialShow }: { entries: ConcordanceResult[]; initialShow: number }) {
  const [shown, setShown] = useState(initialShow)

  const visible = entries.slice(0, shown)
  const remaining = entries.length - shown

  return (
    <CardContent>
      <div className="max-h-96 overflow-auto space-y-2">
        {visible.map((entry, i) => (
          <MatchEntry key={i} entry={entry} />
        ))}
        {remaining > 0 && (
          <button
            onClick={() => setShown((s) => s + initialShow)}
            className="w-full text-center py-2 text-sm text-muted-foreground hover:text-foreground transition-colors"
          >
            Show {Math.min(remaining, initialShow)} more ({remaining} remaining)
          </button>
        )}
      </div>
    </CardContent>
  )
}

interface MatchEntryProps {
  entry: ConcordanceResult
}

function MatchEntry({ entry }: MatchEntryProps) {
  const startSec = entry.start_ms / 1000
  const endSec = entry.end_ms / 1000
  const durationMs = entry.end_ms - entry.start_ms

  return (
    <div className="flex items-center gap-2 p-3 bg-muted/50 hover:bg-muted rounded-sm transition-colors group">
      {/* File Info */}
      <div className="w-36 flex-shrink-0">
        <div className="text-xs font-mono text-muted-foreground truncate" title={entry.file_name}>
          {entry.file_name}
        </div>
        <div className="text-xs text-muted-foreground">
          {formatTime(startSec)} - {formatTime(endSec)}
        </div>
        <div className="text-xs text-muted-foreground">
          {durationMs.toFixed(0)}ms
        </div>
        <div className="text-xs text-muted-foreground truncate" title={entry.tier}>
          Tier: {entry.tier}
        </div>
      </div>

      {/* Context */}
      <div className="flex-1 flex items-center">
        <div className="flex-1 text-right text-sm text-muted-foreground font-mono truncate">
          {entry.left.map((g, i) => (
            <span key={i}>
              {i > 0 && ' '}
              <ClickableGloss gloss={g} category="gloss" className="hover:underline cursor-pointer" />
            </span>
          ))}
        </div>
        <div className="px-3 py-1 mx-2 bg-primary text-primary-foreground text-sm font-mono font-bold whitespace-nowrap">
          {entry.target.toUpperCase()}
        </div>
        <div className="flex-1 text-left text-sm text-muted-foreground font-mono truncate">
          {entry.right.map((g, i) => (
            <span key={i}>
              {i > 0 && ' '}
              <ClickableGloss gloss={g} category="gloss" className="hover:underline cursor-pointer" />
            </span>
          ))}
        </div>
      </div>
    </div>
  )
}

// ============================================================================
// Duration Analysis Panel
// ============================================================================

interface DurationAnalysisProps {
  durationStats: WorkspaceGlossComparison[]
  loading: boolean
}

function DurationAnalysis({ durationStats, loading }: DurationAnalysisProps) {
  const statsWithTiming = durationStats.filter((d) => d.mean_ms > 0)
  const { sorted: sortedStats, sortKey, sortDir, toggleSort } = useSortable(statsWithTiming)

  // Calculate insights
  const insights = useMemo(() => {
    if (statsWithTiming.length < 2) return []

    const sortedByMean = [...statsWithTiming].sort((a, b) => b.mean_ms - a.mean_ms)
    const longest = sortedByMean[0]
    const shortest = sortedByMean[sortedByMean.length - 1]

    const results: string[] = []

    if (longest && shortest && longest.mean_ms > 0 && shortest.mean_ms > 0) {
      const diff = ((longest.mean_ms - shortest.mean_ms) / shortest.mean_ms * 100).toFixed(0)
      results.push(
        `Signs in ${longest.workspace} are ${diff}% longer on average than in ${shortest.workspace}`
      )
    }

    // Check for dictionary-like workspaces (typically have longer durations)
    const dictWorkspaces = statsWithTiming.filter((d) =>
      d.workspace.toLowerCase().includes('dict') ||
      d.workspace.toLowerCase().includes('lexicon')
    )
    const corpusWorkspaces = statsWithTiming.filter((d) => !dictWorkspaces.includes(d))

    if (dictWorkspaces.length > 0 && corpusWorkspaces.length > 0) {
      const dictAvg = dictWorkspaces.reduce((sum, d) => sum + d.mean_ms, 0) / dictWorkspaces.length
      const corpusAvg = corpusWorkspaces.reduce((sum, d) => sum + d.mean_ms, 0) / corpusWorkspaces.length

      if (dictAvg > corpusAvg) {
        const diff = ((dictAvg - corpusAvg) / corpusAvg * 100).toFixed(0)
        results.push(
          `Dictionary forms are ${diff}% longer than corpus productions`
        )
      }
    }

    return results
  }, [statsWithTiming])

  if (loading) {
    return (
      <Card>
        <CardContent className="py-8 text-center">
          <Loader2 className="w-8 h-8 mx-auto mb-2 animate-spin text-muted-foreground" />
          <p className="text-muted-foreground">Loading duration comparison...</p>
        </CardContent>
      </Card>
    )
  }

  return (
    <div className="space-y-6">
      {/* Stats Table */}
      <Card>
        <CardHeader>
          <CardTitle className="flex items-center gap-2">
            <Clock className="w-5 h-5" />
            Duration Statistics by Workspace
          </CardTitle>
          <CardDescription>
            Comparing sign duration (in ms) across workspaces
          </CardDescription>
        </CardHeader>
        <CardContent>
          {statsWithTiming.length > 0 ? (
            <div className="overflow-auto">
              <table className="w-full text-sm">
                <thead className="bg-muted sticky top-0 z-10">
                  <tr>
                    <th className="text-left px-3 py-2 font-medium cursor-pointer select-none hover:text-foreground" onClick={() => toggleSort('workspace')}>Workspace{sortKey === 'workspace' ? (sortDir === 'asc' ? ' ↑' : ' ↓') : ''}</th>
                    <th className="text-right px-3 py-2 font-medium cursor-pointer select-none hover:text-foreground" onClick={() => toggleSort('count')}>Count{sortKey === 'count' ? (sortDir === 'asc' ? ' ↑' : ' ↓') : ''}</th>
                    <th className="text-right px-3 py-2 font-medium cursor-pointer select-none hover:text-foreground" onClick={() => toggleSort('mean_ms')}>Mean (ms){sortKey === 'mean_ms' ? (sortDir === 'asc' ? ' ↑' : ' ↓') : ''}</th>
                    <th className="text-right px-3 py-2 font-medium cursor-pointer select-none hover:text-foreground" onClick={() => toggleSort('median_ms')}>Median (ms){sortKey === 'median_ms' ? (sortDir === 'asc' ? ' ↑' : ' ↓') : ''}</th>
                    <th className="text-right px-3 py-2 font-medium cursor-pointer select-none hover:text-foreground" onClick={() => toggleSort('std_ms')}>Std Dev{sortKey === 'std_ms' ? (sortDir === 'asc' ? ' ↑' : ' ↓') : ''}</th>
                    <th className="text-right px-3 py-2 font-medium cursor-pointer select-none hover:text-foreground" onClick={() => toggleSort('min_ms')}>Min (ms){sortKey === 'min_ms' ? (sortDir === 'asc' ? ' ↑' : ' ↓') : ''}</th>
                    <th className="text-right px-3 py-2 font-medium cursor-pointer select-none hover:text-foreground" onClick={() => toggleSort('max_ms')}>Max (ms){sortKey === 'max_ms' ? (sortDir === 'asc' ? ' ↑' : ' ↓') : ''}</th>
                  </tr>
                </thead>
                <tbody>
                  {sortedStats.map((stat) => (
                    <tr key={stat.workspace} className="border-t hover:bg-muted/20">
                      <td className="px-3 py-2 font-mono">{stat.workspace}</td>
                      <td className="px-3 py-2 text-right font-mono">{stat.count}</td>
                      <td className="px-3 py-2 text-right font-mono">
                        {stat.mean_ms > 0 ? stat.mean_ms.toFixed(1) : '-'}
                      </td>
                      <td className="px-3 py-2 text-right font-mono">
                        {stat.median_ms > 0 ? stat.median_ms.toFixed(1) : '-'}
                      </td>
                      <td className="px-3 py-2 text-right font-mono text-muted-foreground">
                        {stat.std_ms > 0 ? stat.std_ms.toFixed(1) : '-'}
                      </td>
                      <td className="px-3 py-2 text-right font-mono text-muted-foreground">
                        {stat.min_ms > 0 ? stat.min_ms.toFixed(1) : '-'}
                      </td>
                      <td className="px-3 py-2 text-right font-mono text-muted-foreground">
                        {stat.max_ms > 0 ? stat.max_ms.toFixed(1) : '-'}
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
      {statsWithTiming.length > 0 && (
        <Card>
          <CardHeader>
            <CardTitle>Duration Distribution</CardTitle>
            <CardDescription>Visual comparison of duration ranges (ms)</CardDescription>
          </CardHeader>
          <CardContent>
            <div className="space-y-4">
              {statsWithTiming.map((stat) => {
                const maxDuration = Math.max(...statsWithTiming.map((d) => d.max_ms))
                const scale = (val: number) => (val / maxDuration) * 100

                return (
                  <div key={stat.workspace} className="flex items-center gap-4">
                    <div className="w-24 text-sm font-mono text-right truncate" title={stat.workspace}>
                      {stat.workspace}
                    </div>
                    <div className="flex-1 h-8 relative bg-muted">
                      {/* Min-Max range */}
                      <div
                        className="absolute h-2 top-3 bg-primary/30"
                        style={{
                          left: `${scale(stat.min_ms)}%`,
                          width: `${scale(stat.max_ms - stat.min_ms)}%`,
                        }}
                      />
                      {/* Std dev range around mean */}
                      <div
                        className="absolute h-4 top-2 bg-primary/60"
                        style={{
                          left: `${scale(Math.max(0, stat.mean_ms - stat.std_ms))}%`,
                          width: `${scale(Math.min(stat.max_ms, stat.mean_ms + stat.std_ms) - Math.max(0, stat.mean_ms - stat.std_ms))}%`,
                        }}
                      />
                      {/* Mean marker */}
                      <div
                        className="absolute w-1 h-6 top-1 bg-primary"
                        style={{ left: `${scale(stat.mean_ms)}%` }}
                        title={`Mean: ${stat.mean_ms.toFixed(1)}ms`}
                      />
                      {/* Median marker */}
                      <div
                        className="absolute w-0.5 h-6 top-1 bg-foreground"
                        style={{ left: `${scale(stat.median_ms)}%` }}
                        title={`Median: ${stat.median_ms.toFixed(1)}ms`}
                      />
                    </div>
                    <div className="w-24 text-xs text-muted-foreground">
                      {stat.mean_ms.toFixed(0)}ms avg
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
  searchResult: CrossWorkspaceSearchResult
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
              <h4 className="text-sm font-medium mb-3">Preceding Glosses (... X {searchResult.gloss.toUpperCase()})</h4>
              {Object.entries(contextPatterns.before).map(([workspace, patterns]) => {
                const sorted = Object.entries(patterns)
                  .sort((a, b) => b[1] - a[1])
                  .slice(0, 5)

                if (sorted.length === 0) return null

                return (
                  <div key={workspace} className="mb-4">
                    <div className="text-xs font-mono text-muted-foreground mb-2">
                      {workspace}
                    </div>
                    <div className="space-y-1">
                      {sorted.map(([gloss, count]) => (
                        <div key={gloss} className="flex items-center gap-2 text-sm">
                          <ClickableGloss
                            gloss={gloss}
                            category="gloss"
                            className="font-mono bg-muted px-2 py-0.5 hover:underline cursor-pointer"
                          />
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
              <h4 className="text-sm font-medium mb-3">Following Glosses ({searchResult.gloss.toUpperCase()} X ...)</h4>
              {Object.entries(contextPatterns.after).map(([workspace, patterns]) => {
                const sorted = Object.entries(patterns)
                  .sort((a, b) => b[1] - a[1])
                  .slice(0, 5)

                if (sorted.length === 0) return null

                return (
                  <div key={workspace} className="mb-4">
                    <div className="text-xs font-mono text-muted-foreground mb-2">
                      {workspace}
                    </div>
                    <div className="space-y-1">
                      {sorted.map(([gloss, count]) => (
                        <div key={gloss} className="flex items-center gap-2 text-sm">
                          <ClickableGloss
                            gloss={gloss}
                            category="gloss"
                            className="font-mono bg-muted px-2 py-0.5 hover:underline cursor-pointer"
                          />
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

/**
 * Resolve an ELAN file_path from a concordance result to the actual video path
 * using workspace match data.
 */
function resolveVideoFromMatches(
  elanPath: string,
  fileName: string,
  matches: api.WorkspaceMatch[],
): string | undefined {
  // Match by elan path first (most reliable)
  const byElan = matches.find((m) => m.elan?.path === elanPath)
  if (byElan) return byElan.video.path

  // Fallback: match by stem
  const fileStem = fileName.replace(/\.[^.]+$/, '')
  if (fileStem) {
    const byStem = matches.find((m) => {
      const videoStem = m.video.name.replace(/\.[^.]+$/, '')
      return videoStem === fileStem
    })
    if (byStem) return byStem.video.path
  }

  return undefined
}

/** Per-column video player state */
function ParallelVideoCell({
  entry,
  matches,
  matchesLoading,
}: {
  entry: ConcordanceResult
  matches: api.WorkspaceMatch[]
  matchesLoading: boolean
}) {
  const [currentTime, setCurrentTime] = useState(entry.start_ms / 1000)
  const [isPlaying, setIsPlaying] = useState(false)

  const videoPath = useMemo(
    () => resolveVideoFromMatches(entry.file_path, entry.file_name, matches),
    [entry.file_path, entry.file_name, matches]
  )

  const videoSrc = videoPath ? api.getVideoStreamUrl(videoPath) : undefined

  const startSec = entry.start_ms / 1000
  const endSec = entry.end_ms / 1000

  // Seek to start when entry changes
  useEffect(() => {
    setCurrentTime(startSec)
    setIsPlaying(false)
  }, [startSec, entry.file_path])

  const handleTimeUpdate = useCallback(
    (time: number) => {
      setCurrentTime(time)
      // Loop within segment bounds
      if (endSec > 0 && time >= endSec) {
        setCurrentTime(startSec)
      }
    },
    [startSec, endSec]
  )

  if (matchesLoading) {
    return (
      <div className="aspect-video bg-muted flex items-center justify-center rounded-sm">
        <Loader2 className="w-5 h-5 animate-spin text-muted-foreground" />
      </div>
    )
  }

  if (!videoSrc) {
    return (
      <div className="aspect-video bg-muted flex items-center justify-center rounded-sm">
        <div className="text-center text-muted-foreground">
          <VideoOff className="w-6 h-6 mx-auto mb-1 opacity-50" />
          <p className="text-xs">Video not found</p>
        </div>
      </div>
    )
  }

  return (
    <VideoPlayer
      src={videoSrc}
      currentTime={currentTime}
      isPlaying={isPlaying}
      onTimeUpdate={handleTimeUpdate}
      onPlayPause={setIsPlaying}
      className="aspect-video"
    />
  )
}

interface ParallelViewProps {
  searchResult: CrossWorkspaceSearchResult
}

/** Single workspace column with its own video match query */
function ParallelColumn({
  workspace,
  entries,
  showVideo,
}: {
  workspace: string
  entries: ConcordanceResult[]
  showVideo: boolean
}) {
  const [currentIndex, setCurrentIndex] = useState(0)

  // Fetch matches for this workspace (only when video mode is on)
  const { data: matchData, isLoading: matchesLoading } = useQuery({
    queryKey: ['workspace-matches', workspace],
    queryFn: () => api.getWorkspaceMatches(workspace),
    enabled: showVideo,
    staleTime: 5 * 60 * 1000,
  })

  const matches = matchData?.matches ?? []
  const entry = entries[currentIndex]
  if (!entry) return null

  const startSec = entry.start_ms / 1000
  const durationMs = entry.end_ms - entry.start_ms

  return (
    <div className="border p-4">
      {/* Workspace Header */}
      <div className="flex items-center justify-between mb-3">
        <div className="font-mono font-bold">{workspace}</div>
        <div className="flex items-center gap-1">
          <Button
            size="sm"
            variant="ghost"
            onClick={() => setCurrentIndex((i) => Math.max(0, i - 1))}
            disabled={currentIndex === 0}
          >
            <ChevronUp className="w-4 h-4" />
          </Button>
          <span className="text-xs text-muted-foreground">
            {currentIndex + 1} / {entries.length}
          </span>
          <Button
            size="sm"
            variant="ghost"
            onClick={() => setCurrentIndex((i) => Math.min(entries.length - 1, i + 1))}
            disabled={currentIndex >= entries.length - 1}
          >
            <ChevronDown className="w-4 h-4" />
          </Button>
        </div>
      </div>

      {/* Video */}
      {showVideo && (
        <div className="mb-3">
          <ParallelVideoCell
            entry={entry}
            matches={matches}
            matchesLoading={matchesLoading}
          />
        </div>
      )}

      {/* Example Content */}
      <div className="bg-muted/50 p-3 rounded">
        {/* Context */}
        <div className="text-sm font-mono mb-2">
          <span className="text-muted-foreground">
            {entry.left.slice(-3).map(w => w.toUpperCase()).join(' ')}
          </span>
          {' '}
          <span className="bg-primary text-primary-foreground px-1">
            {entry.target.toUpperCase()}
          </span>
          {' '}
          <span className="text-muted-foreground">
            {entry.right.slice(0, 3).map(w => w.toUpperCase()).join(' ')}
          </span>
        </div>

        {/* Metadata */}
        <div className="text-xs text-muted-foreground space-y-1">
          <div>File: {entry.file_name}</div>
          <div>Time: {formatTime(startSec)}</div>
          <div>Duration: {durationMs.toFixed(0)}ms</div>
          <div>Tier: {entry.tier}</div>
        </div>
      </div>
    </div>
  )
}

function ParallelView({ searchResult }: ParallelViewProps) {
  const [showVideo, setShowVideo] = useState(false)

  return (
    <div className="space-y-4">
      <Card>
        <CardHeader>
          <div className="flex items-center justify-between">
            <div>
              <CardTitle className="flex items-center gap-2">
                <GitCompare className="w-5 h-5" />
                Side-by-Side Examples
              </CardTitle>
              <CardDescription>
                Compare how "{searchResult.gloss}" appears in different workspaces
              </CardDescription>
            </div>
            <Button
              variant={showVideo ? 'default' : 'outline'}
              size="sm"
              onClick={() => setShowVideo(!showVideo)}
            >
              {showVideo ? (
                <>
                  <VideoOff className="w-4 h-4 mr-1.5" />
                  Hide Video
                </>
              ) : (
                <>
                  <Video className="w-4 h-4 mr-1.5" />
                  Show Video
                </>
              )}
            </Button>
          </div>
        </CardHeader>
        <CardContent>
          <div className="grid gap-4" style={{
            gridTemplateColumns: `repeat(${Math.min(searchResult.workspaces.length, 3)}, 1fr)`,
          }}>
            {searchResult.workspaces.map((workspace) => (
              <ParallelColumn
                key={workspace}
                workspace={workspace}
                entries={searchResult.resultsByWorkspace[workspace]}
                showVideo={showVideo}
              />
            ))}
          </div>
        </CardContent>
      </Card>
    </div>
  )
}

export default CrossWorkspaceAnalysis
