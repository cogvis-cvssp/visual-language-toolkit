import { useState, useMemo } from 'react'
import { Link } from 'react-router-dom'
import {
  Search,
  Database,
  Loader2,
  ArrowLeft,
  Play,
  SlidersHorizontal,
} from 'lucide-react'
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/Card'
import { AnalysisHelp } from '@/components/AnalysisHelp'
import { Button } from '@/components/ui/Button'
import { Input } from '@/components/ui/Input'
import type { ConcordanceResult } from '@/types'
import { useCorpusConcordanceMutation } from '@/hooks/useLinguistic'
import { formatTime } from '@/lib/utils'
import { useTierCategoryMap, getTierColors, formatLabel } from '@/lib/tierColors'
import { TierBadge } from '@/components/TierBadge'
import { useActiveWorkspaceName } from '@/components/WorkspaceDatasetSelector'
import { ClickableGloss } from '@/components/explore/ClickableGloss'
import MetadataFilter from '@/components/MetadataFilter'
import SourceFilter from '@/components/SourceFilter'
import type { FilterParams } from '@/api'

export function ConcordanceAnalysis() {
  const activeWorkspace = useActiveWorkspaceName()

  const [searchGloss, setSearchGloss] = useState('')
  const [contextSize, setContextSize] = useState(5)
  const [filters, setFilters] = useState<FilterParams>({})
  const [source, setSource] = useState<'all' | 'human' | 'model'>('all')
  const [submittedSearch, setSubmittedSearch] = useState<{
    gloss: string
    contextSize: number
  } | null>(null)

  const tierCategoryMap = useTierCategoryMap()
  const concordanceMutation = useCorpusConcordanceMutation()

  const effectiveFilters = useMemo(() => ({
    ...filters,
    source: source === 'all' ? undefined : source,
  }), [filters, source])

  const handleSearch = () => {
    if (!activeWorkspace || !searchGloss.trim()) return
    setSubmittedSearch({ gloss: searchGloss.trim(), contextSize })
    concordanceMutation.mutate({
      target: searchGloss.trim(),
      contextWindow: contextSize,
      workspace: activeWorkspace,
      filters: effectiveFilters,
    })
  }

  const handleKeyDown = (e: React.KeyboardEvent) => {
    if (e.key === 'Enter') {
      handleSearch()
    }
  }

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
          <Search className="w-8 h-8 text-green-500" />
          KWIC Concordance
          <AnalysisHelp tool="concordance" />
        </h1>
        <p className="text-muted-foreground mt-2">
          Search for glosses and view them in their surrounding context
        </p>
        {activeWorkspace && (
          <p className="text-sm text-muted-foreground mt-1 flex items-center gap-1.5">
            <Database className="w-3.5 h-3.5" />
            Workspace: <span className="font-medium text-foreground">{activeWorkspace}</span>
          </p>
        )}
      </div>

      {!activeWorkspace ? (
        <Card className="h-64 flex items-center justify-center">
          <div className="text-center text-muted-foreground">
            <Database className="w-12 h-12 mx-auto mb-4 opacity-50" />
            <p>No active workspace. Select a workspace to begin searching.</p>
          </div>
        </Card>
      ) : (
        <>
          <div className="flex items-center gap-3 mb-6">
            <MetadataFilter filters={filters} onChange={setFilters} />
            <SourceFilter value={source} onChange={setSource} />
          </div>

          {/* Search Controls */}
          <Card className="mb-6">
            <CardHeader className="pb-3">
              <CardTitle className="text-sm flex items-center gap-2">
                <Search className="w-4 h-4" />
                Search Settings
              </CardTitle>
            </CardHeader>
            <CardContent>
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

                <div className="w-full md:w-48">
                  <label className="text-sm font-medium mb-2 block flex items-center gap-2">
                    <SlidersHorizontal className="w-4 h-4" />
                    Context Size: {contextSize}
                  </label>
                  <input
                    type="range"
                    min="1"
                    max="10"
                    value={contextSize}
                    onChange={(e) => setContextSize(parseInt(e.target.value))}
                    className="w-full h-2 bg-muted rounded-sm appearance-none cursor-pointer"
                  />
                  <div className="flex justify-between text-xs text-muted-foreground mt-1">
                    <span>1</span>
                    <span>5</span>
                    <span>10</span>
                  </div>
                </div>

                <div className="flex items-end">
                  <Button
                    onClick={handleSearch}
                    disabled={!searchGloss.trim() || concordanceMutation.isPending}
                    className="w-full md:w-auto"
                  >
                    {concordanceMutation.isPending ? (
                      <>
                        <Loader2 className="w-4 h-4 mr-2 animate-spin" />
                        Searching...
                      </>
                    ) : (
                      <>
                        <Search className="w-4 h-4 mr-2" />
                        Search
                      </>
                    )}
                  </Button>
                </div>
              </div>
            </CardContent>
          </Card>

          {/* Results */}
          {concordanceMutation.data ? (
            <Card>
              <CardHeader>
                <CardTitle className="flex items-center gap-2">
                  Results for "{submittedSearch?.gloss}"
                  <span className="text-sm font-normal text-muted-foreground">
                    ({concordanceMutation.data.length} occurrences)
                  </span>
                </CardTitle>
                <CardDescription>
                  Showing keyword in context (KWIC) with {submittedSearch?.contextSize} words on each side
                </CardDescription>
              </CardHeader>
              <CardContent>
                {concordanceMutation.data.length > 0 ? (
                  <div className="space-y-2 max-h-[600px] overflow-auto">
                    {concordanceMutation.data.map((entry: ConcordanceResult, i: number) => (
                      <ConcordanceLine key={i} entry={entry} tierCategory={tierCategoryMap.get(entry.tier)} />
                    ))}
                  </div>
                ) : (
                  <div className="text-center py-8 text-muted-foreground">
                    No occurrences found for "{submittedSearch?.gloss}"
                  </div>
                )}
              </CardContent>
            </Card>
          ) : concordanceMutation.isError ? (
            <Card>
              <CardContent className="py-8 text-center text-red-500">
                Error: {(concordanceMutation.error as Error).message}
              </CardContent>
            </Card>
          ) : (
            <Card className="h-64 flex items-center justify-center">
              <div className="text-center text-muted-foreground">
                <Search className="w-12 h-12 mx-auto mb-4 opacity-50" />
                <p>Enter a gloss and click Search to view concordance lines</p>
              </div>
            </Card>
          )}
        </>
      )}
    </div>
  )
}

function ConcordanceLine({ entry, tierCategory }: { entry: ConcordanceResult; tierCategory?: string }) {
  const hasStartTime = entry.start_ms !== undefined && entry.start_ms >= 0
  const colors = getTierColors(tierCategory)

  return (
    <div className="flex items-center gap-2 p-3 bg-muted/50 hover:bg-muted rounded-sm transition-colors group">
      {/* Left context - right aligned */}
      <div className="flex-1 text-right text-sm text-muted-foreground font-mono truncate">
        {entry.left.map(w => formatLabel(w, tierCategory)).join(' ')}
      </div>

      {/* Target/Keyword - centered and highlighted with tier color */}
      <div className={`px-3 py-1 rounded font-bold text-sm whitespace-nowrap border ${colors.bg} ${colors.text} ${colors.border}`}>
        <ClickableGloss gloss={entry.target} category={tierCategory} className="hover:underline cursor-pointer" />
      </div>

      {/* Right context - left aligned */}
      <div className="flex-1 text-left text-sm text-muted-foreground font-mono truncate">
        {entry.right.map(w => formatLabel(w, tierCategory)).join(' ')}
      </div>

      {/* Tier indicator + file name and time info */}
      <div className="flex items-center gap-2 opacity-0 group-hover:opacity-100 transition-opacity">
        {entry.tier && (
          <TierBadge category={tierCategory} className="text-[10px] py-0">
            {entry.tier}
          </TierBadge>
        )}
        <span className="text-xs text-muted-foreground whitespace-nowrap">
          {entry.file_name}
          {hasStartTime && ` @ ${formatTime(entry.start_ms / 1000)}`}
        </span>
        {hasStartTime ? (
          <Link
            to={`/viewer?file=${encodeURIComponent(entry.file_name)}&start=${entry.start_ms / 1000}`}
            className="p-1.5 bg-primary/10 hover:bg-primary/20 rounded transition-colors"
            title="View in video player"
          >
            <Play className="w-3 h-3 text-primary" />
          </Link>
        ) : (
          <span className="p-1.5 text-muted-foreground" title="No timing available">
            <Database className="w-3 h-3" />
          </span>
        )}
      </div>
    </div>
  )
}

export default ConcordanceAnalysis
