import { useState, useMemo } from 'react'
import { Link } from 'react-router-dom'
import {
  Hash,
  Database,
  Loader2,
  ArrowLeft,
  Download,
  ArrowUpDown,
  ChevronUp,
  ChevronDown,
} from 'lucide-react'
import {
  BarChart,
  Bar,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  ResponsiveContainer,
} from 'recharts'
import { Card, CardContent, CardHeader, CardTitle } from '@/components/ui/Card'
import { AnalysisHelp } from '@/components/AnalysisHelp'
import { Button } from '@/components/ui/Button'
import type { NgramResult } from '@/types'
import { useCorpusNgramsQuery } from '@/hooks/useLinguistic'
import { useActiveWorkspaceName } from '@/components/WorkspaceDatasetSelector'
import { ClickableGloss } from '@/components/explore/ClickableGloss'
import { TierBadge } from '@/components/TierBadge'
import MetadataFilter from '@/components/MetadataFilter'
import SourceFilter from '@/components/SourceFilter'
import type { FilterParams } from '@/api'

type SortField = 'frequency' | 'ngram'
type SortDirection = 'asc' | 'desc'

export function NgramsAnalysis() {
  const workspace = useActiveWorkspaceName()

  const [ngramSize, setNgramSize] = useState(2)
  const [limit, setLimit] = useState(100)
  const [sortField, setSortField] = useState<SortField>('frequency')
  const [sortDirection, setSortDirection] = useState<SortDirection>('desc')
  const [filters, setFilters] = useState<FilterParams>({})
  const [source, setSource] = useState<'all' | 'human' | 'model'>('all')

  const effectiveFilters = useMemo(() => ({
    ...filters,
    source: source === 'all' ? undefined : source,
  }), [filters, source])

  // Fetch n-grams from corpus API
  const {
    data: ngramsData,
    isLoading: isLoadingNgrams,
    isError,
    error,
  } = useCorpusNgramsQuery(ngramSize, limit, workspace ?? undefined, effectiveFilters)

  // Compute total n-grams client-side
  const totalNgrams = useMemo(() => {
    if (!ngramsData || ngramsData.length === 0) return 0
    return ngramsData.reduce((sum, e) => sum + e.frequency, 0)
  }, [ngramsData])

  // Sort n-grams
  const sortedNgrams = useMemo(() => {
    if (!ngramsData) return []
    const sorted = [...ngramsData]
    sorted.sort((a, b) => {
      if (sortField === 'frequency') {
        return sortDirection === 'desc' ? b.frequency - a.frequency : a.frequency - b.frequency
      } else {
        const aStr = a.ngram.join(' ')
        const bStr = b.ngram.join(' ')
        return sortDirection === 'desc' ? bStr.localeCompare(aStr) : aStr.localeCompare(bStr)
      }
    })
    return sorted
  }, [ngramsData, sortField, sortDirection])

  // Prepare chart data (top 20)
  const chartData = useMemo(() => {
    return sortedNgrams.slice(0, 20).map((entry) => ({
      name: entry.ngram.join(' '),
      frequency: entry.frequency,
    }))
  }, [sortedNgrams])

  // Toggle sort
  const toggleSort = (field: SortField) => {
    if (sortField === field) {
      setSortDirection(sortDirection === 'desc' ? 'asc' : 'desc')
    } else {
      setSortField(field)
      setSortDirection('desc')
    }
  }

  // Export to CSV
  const exportToCSV = () => {
    if (!ngramsData || ngramsData.length === 0) return

    const csv = [
      ['N-gram', 'Frequency'].join(','),
      ...ngramsData.map((entry) =>
        [`"${entry.ngram.join(' ')}"`, entry.frequency].join(',')
      ),
    ].join('\n')

    const blob = new Blob([csv], { type: 'text/csv' })
    const url = URL.createObjectURL(blob)
    const a = document.createElement('a')
    a.href = url
    a.download = `ngrams_${workspace}_n${ngramSize}.csv`
    a.click()
    URL.revokeObjectURL(url)
  }

  const SortIcon = ({ field }: { field: SortField }) => {
    if (sortField !== field) return <ArrowUpDown className="w-4 h-4" />
    return sortDirection === 'desc' ? (
      <ChevronDown className="w-4 h-4" />
    ) : (
      <ChevronUp className="w-4 h-4" />
    )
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
        <div className="flex items-center justify-between">
          <div>
            <h1 className="text-3xl font-bold flex items-center gap-3">
              <Hash className="w-8 h-8 text-purple-500" />
              N-gram Analysis
              <AnalysisHelp tool="ngrams" />
            </h1>
            <p className="text-muted-foreground mt-2">
              Analyze frequent gloss sequences and patterns
            </p>
          </div>
          {workspace && ngramsData && ngramsData.length > 0 && (
            <Button onClick={exportToCSV} variant="outline">
              <Download className="w-4 h-4 mr-2" />
              Export CSV
            </Button>
          )}
        </div>
      </div>

      {/* Workspace indicator */}
      {workspace && (
        <Card className="mb-6">
          <CardContent className="py-3 flex items-center gap-2 text-sm">
            <Database className="w-4 h-4 text-muted-foreground" />
            <span className="font-medium">{workspace}</span>
          </CardContent>
        </Card>
      )}

      {workspace && (
        <div className="flex items-center gap-3 mb-6">
          <MetadataFilter filters={filters} onChange={setFilters} />
          <SourceFilter value={source} onChange={setSource} />
        </div>
      )}

      {/* Controls */}
      {workspace && (
        <Card className="mb-6">
          <CardHeader className="pb-3">
            <CardTitle className="text-sm">Analysis Settings</CardTitle>
          </CardHeader>
          <CardContent>
            <div className="flex flex-col md:flex-row gap-6">
              {/* N-gram Size */}
              <div className="flex-1">
                <label className="text-sm font-medium mb-2 block">
                  N-gram Size: {ngramSize}
                </label>
                <div className="flex gap-2">
                  {[2, 3, 4, 5].map((n) => (
                    <Button
                      key={n}
                      variant={ngramSize === n ? 'default' : 'outline'}
                      size="sm"
                      onClick={() => setNgramSize(n)}
                    >
                      {n}-gram
                    </Button>
                  ))}
                </div>
              </div>

              {/* Results Limit */}
              <div className="flex-1">
                <label className="text-sm font-medium mb-2 block">
                  Results Limit: {limit}
                </label>
                <div className="flex gap-2">
                  {[50, 100, 200, 500].map((l) => (
                    <Button
                      key={l}
                      variant={limit === l ? 'default' : 'outline'}
                      size="sm"
                      onClick={() => setLimit(l)}
                    >
                      {l}
                    </Button>
                  ))}
                </div>
              </div>
            </div>
          </CardContent>
        </Card>
      )}

      {/* Results */}
      {workspace ? (
        isLoadingNgrams ? (
          <div className="flex items-center justify-center py-12">
            <Loader2 className="w-8 h-8 animate-spin text-muted-foreground" />
          </div>
        ) : isError ? (
          <Card>
            <CardContent className="py-8 text-center text-red-500">
              Error: {(error as Error).message}
            </CardContent>
          </Card>
        ) : ngramsData ? (
          <div className="space-y-6">
            {/* Stats */}
            <div className="grid grid-cols-2 md:grid-cols-3 gap-4">
              <Card>
                <CardContent className="pt-4">
                  <p className="text-2xl font-bold">
                    {totalNgrams.toLocaleString()}
                  </p>
                  <p className="text-xs text-muted-foreground">
                    Total {ngramSize}-grams
                  </p>
                </CardContent>
              </Card>
              <Card>
                <CardContent className="pt-4">
                  <p className="text-2xl font-bold">
                    {ngramsData.length.toLocaleString()}
                  </p>
                  <p className="text-xs text-muted-foreground">
                    Unique {ngramSize}-grams (top {limit})
                  </p>
                </CardContent>
              </Card>
              <Card>
                <CardContent className="pt-4">
                  <p className="text-2xl font-bold">
                    {ngramsData.length > 0
                      ? ngramsData[0].frequency.toLocaleString()
                      : 0}
                  </p>
                  <p className="text-xs text-muted-foreground">Max Frequency</p>
                </CardContent>
              </Card>
            </div>

            {/* Chart */}
            <Card>
              <CardHeader>
                <CardTitle>Top 20 Most Frequent {ngramSize}-grams</CardTitle>
              </CardHeader>
              <CardContent>
                {chartData.length > 0 ? (
                  <ResponsiveContainer width="100%" height={400}>
                    <BarChart data={chartData} layout="vertical">
                      <CartesianGrid strokeDasharray="3 3" />
                      <XAxis type="number" />
                      <YAxis
                        dataKey="name"
                        type="category"
                        width={200}
                        tick={{ fontSize: 11 }}
                      />
                      <Tooltip
                        formatter={(value: number) => [value.toLocaleString(), 'Frequency']}
                      />
                      <Bar dataKey="frequency" fill="#8b5cf6" radius={[0, 4, 4, 0]} />
                    </BarChart>
                  </ResponsiveContainer>
                ) : (
                  <div className="text-center py-8 text-muted-foreground">
                    No {ngramSize}-grams found
                  </div>
                )}
              </CardContent>
            </Card>

            {/* Table */}
            <Card>
              <CardHeader>
                <CardTitle>
                  All {ngramSize}-grams
                  <span className="text-sm font-normal text-muted-foreground ml-2">
                    ({sortedNgrams.length.toLocaleString()} entries)
                  </span>
                </CardTitle>
              </CardHeader>
              <CardContent>
                <div className="border rounded-sm overflow-hidden">
                  {/* Header */}
                  <div className="grid grid-cols-12 gap-4 p-3 bg-muted font-medium text-sm">
                    <div className="col-span-1">#</div>
                    <div
                      className="col-span-8 flex items-center gap-2 cursor-pointer hover:text-primary"
                      onClick={() => toggleSort('ngram')}
                    >
                      N-gram
                      <SortIcon field="ngram" />
                    </div>
                    <div
                      className="col-span-3 flex items-center gap-2 cursor-pointer hover:text-primary justify-end"
                      onClick={() => toggleSort('frequency')}
                    >
                      Frequency
                      <SortIcon field="frequency" />
                    </div>
                  </div>

                  {/* Rows */}
                  <div className="max-h-[400px] overflow-auto">
                    {sortedNgrams.map((entry: NgramResult, index: number) => (
                      <div
                        key={index}
                        className="grid grid-cols-12 gap-4 p-3 border-t text-sm hover:bg-muted/50"
                      >
                        <div className="col-span-1 text-muted-foreground">
                          {index + 1}
                        </div>
                        <div className="col-span-8 font-mono flex flex-wrap items-center gap-1">
                          {entry.ngram.map((gloss, i) => (
                            <span key={i} className="flex items-center">
                              {i > 0 && <span className="text-muted-foreground mx-0.5">+</span>}
                              <TierBadge category="gloss">
                                <ClickableGloss gloss={gloss} category="gloss" />
                              </TierBadge>
                            </span>
                          ))}
                        </div>
                        <div className="col-span-3 text-right font-mono">
                          {entry.frequency.toLocaleString()}
                        </div>
                      </div>
                    ))}
                  </div>
                </div>
              </CardContent>
            </Card>
          </div>
        ) : null
      ) : (
        <Card className="h-64 flex items-center justify-center">
          <div className="text-center text-muted-foreground">
            <Database className="w-12 h-12 mx-auto mb-4 opacity-50" />
            <p>No active workspace. Select a workspace to analyze n-grams.</p>
          </div>
        </Card>
      )}
    </div>
  )
}

export default NgramsAnalysis
