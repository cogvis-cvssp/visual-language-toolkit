import { useState, useMemo, useCallback, useEffect } from 'react'
import { useNavigate, useSearchParams } from 'react-router-dom'
import {
  BookOpen,
  Search,
  Hash,
  Grid3X3,
  Clock,
  GitCompare,
  Database,
  Loader2,
  ChevronRight,
  Activity,
} from 'lucide-react'
import { Button } from '@/components/ui/Button'
import { Input } from '@/components/ui/Input'
import { useActiveWorkspaceName } from '@/components/WorkspaceDatasetSelector'
import { ClickableGloss } from '@/components/explore/ClickableGloss'
import {
  useCorpusVocabulary,
  useCorpusConcordanceMutation,
  useCorpusNgramsQuery,
  useCorpusCooccurrenceMatrix,
  useCorpusDurationAnalysis,
  useCorpusMinimalPairs,
} from '@/hooks/useLinguistic'
import { useCorpusSummary } from '@/hooks/useCorpus'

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
    color: 'text-primary',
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
    description: 'Collocation patterns',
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

const VALID_TOOL_IDS = new Set<string>(['vocabulary', 'concordance', 'ngrams', 'cooccurrence', 'duration', 'minimal-pairs'])

export function AnalysisHub() {
  const navigate = useNavigate()
  const [searchParams, setSearchParams] = useSearchParams()
  const workspace = useActiveWorkspaceName()

  // Read ?tool= from URL, default to 'vocabulary'
  const toolFromUrl = searchParams.get('tool')
  const initialTool: ToolId = toolFromUrl && VALID_TOOL_IDS.has(toolFromUrl)
    ? (toolFromUrl as ToolId)
    : 'vocabulary'
  const [activeTool, setActiveToolState] = useState<ToolId>(initialTool)

  // Sync state when URL changes (e.g. sidebar click)
  useEffect(() => {
    const param = searchParams.get('tool')
    if (param && VALID_TOOL_IDS.has(param) && param !== activeTool) {
      setActiveToolState(param as ToolId)
    }
  }, [searchParams]) // eslint-disable-line react-hooks/exhaustive-deps

  // Update URL when tool changes
  const setActiveTool = useCallback((toolId: ToolId) => {
    setActiveToolState(toolId)
    setSearchParams(toolId === 'vocabulary' ? {} : { tool: toolId }, { replace: true })
  }, [setSearchParams])

  const { data: summary } = useCorpusSummary(workspace ?? undefined)

  const toolStats = useMemo(() => {
    if (!summary) return {}
    return {
      vocabulary: `${summary.vocabulary_size.toLocaleString()} glosses`,
      concordance: `${summary.total_segments.toLocaleString()} segments`,
      ngrams: 'Ready',
      cooccurrence: 'Ready',
      duration: 'Ready',
      'minimal-pairs': 'Ready',
    }
  }, [summary])

  const handleOpenFullPage = useCallback((toolId: ToolId) => {
    const pathMap: Record<ToolId, string> = {
      vocabulary: '/analysis/vocabulary',
      concordance: '/analysis/concordance',
      ngrams: '/analysis/ngrams',
      cooccurrence: '/analysis/cooccurrence',
      duration: '/analysis?tool=duration',
      'minimal-pairs': '/analysis?tool=minimal-pairs',
    }
    navigate(pathMap[toolId])
  }, [navigate])

  return (
    <div className="h-full flex flex-col bg-background">
      {/* Header */}
      <div className="border-b px-4 py-3 flex items-center justify-between">
        <div className="flex items-center gap-3">
          <Activity className="w-5 h-5 text-primary" />
          <h1 className="text-lg font-semibold font-mono">Analysis Hub</h1>
          {workspace && (
            <span className="text-sm text-muted-foreground font-mono">
              / {workspace}
            </span>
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
                onClick={() => setActiveTool(tool.id)}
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
                {workspace && toolStats[tool.id] && (
                  <div className="mt-2 text-xs font-mono text-primary">
                    {toolStats[tool.id]}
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
                    onClick={() => setActiveTool(tool.id)}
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
            {!workspace ? (
              <div className="h-full flex items-center justify-center">
                <div className="text-center text-muted-foreground">
                  <Database className="w-12 h-12 mx-auto mb-4 opacity-50" />
                  <p className="font-medium">No Active Workspace</p>
                  <p className="text-sm mt-1">Create or switch to a workspace to begin analysis</p>
                </div>
              </div>
            ) : (
              <ToolContent tool={activeTool} workspace={workspace} />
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

function ToolContent({ tool, workspace }: { tool: ToolId; workspace: string }) {
  switch (tool) {
    case 'vocabulary':
      return <VocabularyContent workspace={workspace} />
    case 'concordance':
      return <ConcordanceContent workspace={workspace} />
    case 'ngrams':
      return <NgramsContent workspace={workspace} />
    case 'cooccurrence':
      return <CooccurrenceContent workspace={workspace} />
    case 'duration':
      return <DurationContent workspace={workspace} />
    case 'minimal-pairs':
      return <MinimalPairsContent workspace={workspace} />
    default:
      return <div>Unknown tool</div>
  }
}

// ============================================================================
// Vocabulary Content
// ============================================================================

function VocabularyContent({ workspace }: { workspace: string }) {
  const { data: vocabulary, isLoading } = useCorpusVocabulary(workspace)

  if (isLoading) {
    return (
      <div className="h-full flex items-center justify-center">
        <Loader2 className="w-8 h-8 animate-spin text-muted-foreground" />
      </div>
    )
  }

  if (!vocabulary) {
    return <div className="text-muted-foreground">No vocabulary data</div>
  }

  const freqs = Object.values(vocabulary.frequencies || {})
  const hapax = freqs.filter((f) => f === 1).length
  const ttr = vocabulary.vocabulary_size / vocabulary.total_tokens
  const hapaxPct = (hapax / vocabulary.vocabulary_size) * 100

  const topGlosses = Object.entries(vocabulary.frequencies || {}).slice(0, 30)

  return (
    <div className="space-y-4">
      <div className="grid grid-cols-2 md:grid-cols-4 lg:grid-cols-5 gap-3">
        <StatCard label="Vocabulary Size" value={vocabulary.vocabulary_size.toLocaleString()} />
        <StatCard label="Total Tokens" value={vocabulary.total_tokens.toLocaleString()} />
        <StatCard label="Type-Token Ratio" value={ttr.toFixed(4)} />
        <StatCard label="Hapax Legomena" value={hapax.toLocaleString()} />
        <StatCard label="Hapax %" value={`${hapaxPct.toFixed(1)}%`} />
      </div>

      <div className="border">
        <div className="px-3 py-2 bg-muted/50 border-b">
          <span className="text-sm font-semibold">Top 30 Most Frequent Glosses</span>
        </div>
        <div className="max-h-[400px] overflow-auto">
          <table className="w-full text-sm">
            <thead className="bg-muted sticky top-0 z-10">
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
                  <td className="px-3 py-1.5 font-mono">
                    <ClickableGloss gloss={gloss} category="gloss" className="hover:underline cursor-pointer font-mono text-left" />
                  </td>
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

function ConcordanceContent({ workspace }: { workspace: string }) {
  const [searchGloss, setSearchGloss] = useState('')
  const [contextSize, setContextSize] = useState(5)
  const concordanceMutation = useCorpusConcordanceMutation()

  const handleSearch = () => {
    if (!searchGloss.trim()) return
    concordanceMutation.mutate({
      target: searchGloss.trim(),
      contextWindow: contextSize,
      workspace,
    })
  }

  return (
    <div className="space-y-4">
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
            className="font-mono"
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
          className=""
        >
          {concordanceMutation.isPending ? (
            <Loader2 className="w-4 h-4 animate-spin" />
          ) : (
            <Search className="w-4 h-4" />
          )}
          <span className="ml-2">Search</span>
        </Button>
      </div>

      {concordanceMutation.data ? (
        <div className="border">
          <div className="px-3 py-2 bg-muted/50 border-b flex justify-between items-center">
            <span className="text-sm font-semibold">
              Results for "{searchGloss}"
            </span>
            <span className="text-xs text-muted-foreground">
              {concordanceMutation.data.length} occurrences
            </span>
          </div>
          <div className="max-h-[400px] overflow-auto">
            {concordanceMutation.data.length > 0 ? (
              concordanceMutation.data.map((entry, i) => (
                <div
                  key={i}
                  className="flex items-center border-b last:border-b-0 hover:bg-muted/20 group"
                >
                  <div className="flex-1 text-right px-2 py-1.5 text-sm font-mono text-muted-foreground truncate">
                    {entry.left.map(w => w.toUpperCase()).join(' ')}
                  </div>
                  <div className="px-2 py-1 bg-primary text-primary-foreground text-sm font-mono font-bold">
                    <ClickableGloss gloss={entry.target} category="gloss" className="hover:underline cursor-pointer" />
                  </div>
                  <div className="flex-1 text-left px-2 py-1.5 text-sm font-mono text-muted-foreground truncate">
                    {entry.right.map(w => w.toUpperCase()).join(' ')}
                  </div>
                  <div className="px-2 text-xs text-muted-foreground opacity-0 group-hover:opacity-100">
                    {entry.file_name}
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

function NgramsContent({ workspace }: { workspace: string }) {
  const [ngramSize, setNgramSize] = useState(2)
  const [limit, setLimit] = useState(100)

  const { data: ngramsData, isLoading, isError, error } = useCorpusNgramsQuery(ngramSize, limit, workspace)

  const totalNgrams = useMemo(() => {
    if (!ngramsData || ngramsData.length === 0) return 0
    return ngramsData.reduce((sum, e) => sum + e.frequency, 0)
  }, [ngramsData])

  return (
    <div className="space-y-4">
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
        <div>
          <label className="text-xs font-medium text-muted-foreground mb-1 block">Limit</label>
          <div className="flex gap-1">
            {[50, 100, 200].map((l) => (
              <button
                key={l}
                onClick={() => setLimit(l)}
                className={`px-3 py-1 text-sm font-mono border ${
                  limit === l
                    ? 'bg-primary text-primary-foreground border-primary'
                    : 'bg-background hover:bg-muted border-border'
                }`}
              >
                {l}
              </button>
            ))}
          </div>
        </div>
      </div>

      {isLoading ? (
        <div className="border p-8 text-center">
          <Loader2 className="w-6 h-6 animate-spin mx-auto" />
        </div>
      ) : isError ? (
        <div className="border border-destructive/50 bg-destructive/10 p-4 text-destructive">
          Error: {(error as Error).message}
        </div>
      ) : ngramsData ? (
        <div className="space-y-3">
          <div className="grid grid-cols-3 gap-3">
            <StatCard label={`Total ${ngramSize}-grams`} value={totalNgrams.toLocaleString()} />
            <StatCard label="Unique (shown)" value={ngramsData.length.toLocaleString()} />
            <StatCard
              label="Max Frequency"
              value={ngramsData[0]?.frequency.toLocaleString() || '0'}
            />
          </div>

          <div className="border">
            <div className="px-3 py-2 bg-muted/50 border-b">
              <span className="text-sm font-semibold">{ngramSize}-grams (top {limit})</span>
            </div>
            <div className="max-h-[350px] overflow-auto">
              <table className="w-full text-sm">
                <thead className="bg-muted sticky top-0 z-10">
                  <tr>
                    <th className="text-left px-3 py-2 font-medium w-12">#</th>
                    <th className="text-left px-3 py-2 font-medium">N-gram</th>
                    <th className="text-right px-3 py-2 font-medium w-24">Frequency</th>
                  </tr>
                </thead>
                <tbody>
                  {ngramsData.slice(0, 100).map((entry, i) => (
                    <tr key={i} className="border-t hover:bg-muted/20">
                      <td className="px-3 py-1.5 text-muted-foreground font-mono text-xs">
                        {i + 1}
                      </td>
                      <td className="px-3 py-1.5 font-mono">
                        {entry.ngram.map((g, j) => (
                          <span key={j}>
                            {j > 0 && <span className="text-muted-foreground mx-1">+</span>}
                            <span className="px-1 py-0.5 bg-primary/10 text-primary">
                              <ClickableGloss gloss={g} category="gloss" />
                            </span>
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

function CooccurrenceContent({ workspace }: { workspace: string }) {
  const [topN, setTopN] = useState(20)
  const [windowSize, setWindowSize] = useState(2)

  const { data, isLoading, isError, error } = useCorpusCooccurrenceMatrix(topN, windowSize, workspace)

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
              <div className="flex">
                <div className="w-20 flex-shrink-0" />
                {data.glosses.map((g) => (
                  <div
                    key={g}
                    className="w-6 h-20 flex items-end justify-center"
                    title={g}
                  >
                    <span className="text-[8px] font-mono transform -rotate-90 origin-bottom-left whitespace-nowrap truncate max-w-[70px]">
                      {g.toUpperCase()}
                    </span>
                  </div>
                ))}
              </div>
              {data.matrix.map((row, i) => (
                <div key={i} className="flex">
                  <div className="w-20 flex-shrink-0 text-[9px] font-mono flex items-center justify-end pr-1 truncate">
                    <ClickableGloss gloss={data.glosses[i]} category="gloss" className="hover:underline cursor-pointer text-[9px] font-mono truncate text-left" />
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

function DurationContent({ workspace }: { workspace: string }) {
  const [limit, setLimit] = useState(50)
  const { data, isLoading, isError, error } = useCorpusDurationAnalysis(limit, 5, workspace)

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
          <div className="flex items-center gap-3">
            <StatCard label="Glosses with Timing" value={data.total_glosses.toLocaleString()} />
            <div className="flex gap-1 ml-auto">
              {[50, 200, 500].map((n) => (
                <button
                  key={n}
                  onClick={() => setLimit(n)}
                  className={`px-2 py-1 text-xs border transition-colors ${
                    limit === n ? 'bg-primary text-primary-foreground border-primary' : 'bg-muted/50 border-border hover:bg-muted'
                  }`}
                >
                  {n}
                </button>
              ))}
            </div>
          </div>

          <div className="border">
            <div className="px-3 py-2 bg-muted/50 border-b">
              <span className="text-sm font-semibold">Duration Statistics by Gloss</span>
              <span className="text-xs text-muted-foreground ml-2">
                (showing {data.items.length} of {data.total_glosses})
              </span>
            </div>
            <div className="max-h-[400px] overflow-auto">
              <table className="w-full text-sm">
                <thead className="bg-muted sticky top-0 z-10">
                  <tr>
                    <th className="text-left px-3 py-2 font-medium">Gloss</th>
                    <th className="text-right px-3 py-2 font-medium">Count</th>
                    <th className="text-right px-3 py-2 font-medium">Mean (ms)</th>
                    <th className="text-right px-3 py-2 font-medium">Std</th>
                    <th className="text-right px-3 py-2 font-medium">Min</th>
                    <th className="text-right px-3 py-2 font-medium">Max</th>
                    <th className="text-right px-3 py-2 font-medium">Median</th>
                  </tr>
                </thead>
                <tbody>
                  {data.items.map((stat) => (
                    <tr key={stat.gloss} className="border-t hover:bg-muted/20">
                      <td className="px-3 py-1.5 font-mono">
                        <ClickableGloss gloss={stat.gloss} category="gloss" className="hover:underline cursor-pointer font-mono text-left" />
                      </td>
                      <td className="px-3 py-1.5 text-right font-mono">{stat.count}</td>
                      <td className="px-3 py-1.5 text-right font-mono">
                        {stat.mean_ms.toFixed(0)}
                      </td>
                      <td className="px-3 py-1.5 text-right font-mono text-muted-foreground">
                        {stat.std_ms.toFixed(0)}
                      </td>
                      <td className="px-3 py-1.5 text-right font-mono text-muted-foreground">
                        {stat.min_ms.toFixed(0)}
                      </td>
                      <td className="px-3 py-1.5 text-right font-mono text-muted-foreground">
                        {stat.max_ms.toFixed(0)}
                      </td>
                      <td className="px-3 py-1.5 text-right font-mono text-muted-foreground">
                        {stat.median_ms.toFixed(0)}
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

function MinimalPairsContent({ workspace }: { workspace: string }) {
  const [threshold, setThreshold] = useState(0.7)

  const { data, isLoading, isError, error } = useCorpusMinimalPairs(threshold, 100, workspace)

  return (
    <div className="space-y-4">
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
          <div className="grid grid-cols-3 gap-3">
            <StatCard label="Vocabulary Size" value={data.vocabulary_size.toLocaleString()} />
            <StatCard label="Pairs Found" value={data.total_pairs.toLocaleString()} />
            <StatCard label="Threshold" value={data.similarity_threshold.toFixed(2)} />
          </div>

          <div className="border">
            <div className="px-3 py-2 bg-muted/50 border-b">
              <span className="text-sm font-semibold">Minimal Pairs</span>
            </div>
            <div className="max-h-[350px] overflow-auto">
              <table className="w-full text-sm">
                <thead className="bg-muted sticky top-0 z-10">
                  <tr>
                    <th className="text-left px-3 py-2 font-medium">Gloss 1</th>
                    <th className="text-left px-3 py-2 font-medium">Gloss 2</th>
                    <th className="text-right px-3 py-2 font-medium">Similarity</th>
                  </tr>
                </thead>
                <tbody>
                  {data.pairs.map((pair, i) => (
                    <tr key={i} className="border-t hover:bg-muted/20">
                      <td className="px-3 py-1.5 font-mono">
                        <ClickableGloss gloss={pair.gloss1} category="gloss" className="hover:underline cursor-pointer font-mono text-left" />
                      </td>
                      <td className="px-3 py-1.5 font-mono">
                        <ClickableGloss gloss={pair.gloss2} category="gloss" className="hover:underline cursor-pointer font-mono text-left" />
                      </td>
                      <td className="px-3 py-1.5 text-right font-mono">
                        {pair.similarity.toFixed(2)}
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
export { CrossWorkspaceAnalysis as CrossWorkspace } from './CrossWorkspace'
export { LexicalRichnessAnalysis as LexicalRichness } from './LexicalRichness'
export { TransitionsAnalysis as Transitions } from './Transitions'
export { FluencyAnalysis as Fluency } from './Fluency'
export { DurationsAnalysis as Durations } from './Durations'
export { MinimalPairsAnalysis as MinimalPairs } from './MinimalPairs'
export { SignerComparisonAnalysis as SignerComparison } from './SignerComparison'
export { HandednessAnalysis as Handedness } from './Handedness'
export { MultiTierAnalysis as MultiTier } from './MultiTier'
export { NonManualAnalysis as NonManual } from './NonManual'
export { ConstructedActionAnalysis as ConstructedAction } from './ConstructedAction'
export { ClauseAnalysis as Clauses } from './Clauses'
export { SemanticSimilarityAnalysis as SemanticSimilarity } from './SemanticSimilarity'
