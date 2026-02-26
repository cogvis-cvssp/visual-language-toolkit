import { useState, useMemo } from 'react'
import { Link } from 'react-router-dom'
import {
  BookOpen,
  Loader2,
  Download,
  ArrowLeft,
  BarChart3,
  TrendingDown,
  Database,
  ArrowUpDown,
  ArrowUp,
  ArrowDown,
  Search,
} from 'lucide-react'
import {
  BarChart,
  Bar,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  ResponsiveContainer,
  LineChart,
  Line,
  ScatterChart,
  Scatter,
  ZAxis,
} from 'recharts'
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/Card'
import { AnalysisHelp } from '@/components/AnalysisHelp'
import { Button } from '@/components/ui/Button'
import { Input } from '@/components/ui/Input'
import { Tabs, TabsContent, TabsList, TabsTrigger } from '@/components/ui/Tabs'
import { useCorpusVocabulary } from '@/hooks/useLinguistic'
import { useActiveWorkspaceName } from '@/components/WorkspaceDatasetSelector'
import { ClickableGloss } from '@/components/explore/ClickableGloss'
import MetadataFilter from '@/components/MetadataFilter'
import SourceFilter from '@/components/SourceFilter'
import { useSortable } from '@/hooks/useSortable'
import type { FilterParams } from '@/api'

interface GlossRow {
  gloss: string
  count: number
  rank: number
}

export function VocabularyAnalysis() {
  const workspaceName = useActiveWorkspaceName()
  const [displayLimit, setDisplayLimit] = useState(20)
  const [filters, setFilters] = useState<FilterParams>({})
  const [source, setSource] = useState<'all' | 'human' | 'model'>('all')
  const [tableFilter, setTableFilter] = useState('')

  const effectiveFilters = useMemo(() => ({
    ...filters,
    source: source === 'all' ? undefined : source,
  }), [filters, source])

  // Fetch ALL glosses — no limit
  const { data: vocabulary, isLoading } = useCorpusVocabulary(workspaceName ?? undefined, effectiveFilters)

  const topGlossesData = useMemo(() => {
    if (!vocabulary?.frequencies) return []
    return Object.entries(vocabulary.frequencies)
      .slice(0, displayLimit)
      .map(([name, count]) => ({ name, count }))
  }, [vocabulary?.frequencies, displayLimit])

  const zipfData = useMemo(() => {
    if (!vocabulary?.frequencies) return []
    const sorted = Object.entries(vocabulary.frequencies).sort((a, b) => b[1] - a[1])
    return sorted.slice(0, 100).map(([word, freq], index) => ({
      rank: index + 1,
      frequency: freq,
      logRank: Math.log10(index + 1),
      logFreq: Math.log10(freq),
      word,
    }))
  }, [vocabulary?.frequencies])

  const frequencyDistribution = useMemo(() => {
    if (!vocabulary?.frequencies) return []
    const freqs = Object.values(vocabulary.frequencies)
    const bins = [
      { range: '1', min: 1, max: 1, count: 0 },
      { range: '2-5', min: 2, max: 5, count: 0 },
      { range: '6-10', min: 6, max: 10, count: 0 },
      { range: '11-20', min: 11, max: 20, count: 0 },
      { range: '21-50', min: 21, max: 50, count: 0 },
      { range: '51-100', min: 51, max: 100, count: 0 },
      { range: '>100', min: 101, max: Infinity, count: 0 },
    ]
    freqs.forEach((f) => {
      const bin = bins.find((b) => f >= b.min && f <= b.max)
      if (bin) bin.count++
    })
    return bins
  }, [vocabulary?.frequencies])

  const stats = useMemo(() => {
    if (!vocabulary?.frequencies) return null
    const freqs = Object.values(vocabulary.frequencies)
    const hapaxLegomena = freqs.filter((f) => f === 1).length
    const maxFreq = Math.max(...freqs)
    const mean = freqs.reduce((a, b) => a + b, 0) / freqs.length
    const ttr = vocabulary.vocabulary_size / vocabulary.total_tokens

    return {
      hapaxLegomena,
      maxFreq,
      mean,
      ttr,
      hapaxPercentage: (hapaxLegomena / vocabulary.vocabulary_size) * 100,
    }
  }, [vocabulary])

  // Build ranked rows for the sortable table
  const glossRows = useMemo<GlossRow[]>(() => {
    if (!vocabulary?.frequencies) return []
    return Object.entries(vocabulary.frequencies).map(([gloss, count], i) => ({
      gloss,
      count,
      rank: i + 1,
    }))
  }, [vocabulary?.frequencies])

  // Filter by search text
  const filteredRows = useMemo(() => {
    if (!tableFilter) return glossRows
    const q = tableFilter.toLowerCase()
    return glossRows.filter(r => r.gloss.toLowerCase().includes(q))
  }, [glossRows, tableFilter])

  // Sort
  const { sorted, sortKey, sortDir, toggleSort } = useSortable<GlossRow>(
    filteredRows, 'count', 'desc'
  )

  const exportToCSV = () => {
    if (!vocabulary?.frequencies) return
    const csv = [
      ['Gloss', 'Frequency'].join(','),
      ...Object.entries(vocabulary.frequencies).map(([gloss, count]) =>
        [gloss, count].join(',')
      ),
    ].join('\n')
    const blob = new Blob([csv], { type: 'text/csv' })
    const url = URL.createObjectURL(blob)
    const a = document.createElement('a')
    a.href = url
    a.download = `vocabulary_${workspaceName ?? 'corpus'}.csv`
    a.click()
    URL.revokeObjectURL(url)
  }

  return (
    <div className="p-6 max-w-7xl mx-auto">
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
              <BookOpen className="w-8 h-8 text-primary" />
              Vocabulary Analysis
              <AnalysisHelp tool="vocabulary" />
            </h1>
            <p className="text-muted-foreground mt-2">
              {workspaceName ? (
                <>Workspace: <span className="font-medium">{workspaceName}</span></>
              ) : (
                'Explore gloss frequencies, distributions, and lexical statistics'
              )}
            </p>
          </div>
          {vocabulary && (
            <Button onClick={exportToCSV} variant="outline">
              <Download className="w-4 h-4 mr-2" />
              Export CSV
            </Button>
          )}
        </div>
      </div>

      {workspaceName && (
        <div className="flex items-center gap-3 mb-6">
          <MetadataFilter filters={filters} onChange={setFilters} />
          <SourceFilter value={source} onChange={setSource} />
        </div>
      )}

      {!workspaceName ? (
        <Card className="h-64 flex items-center justify-center">
          <div className="text-center text-muted-foreground">
            <Database className="w-12 h-12 mx-auto mb-4 opacity-50" />
            <p>No active workspace. Create or switch to one first.</p>
          </div>
        </Card>
      ) : isLoading ? (
        <div className="flex items-center justify-center py-12">
          <Loader2 className="w-8 h-8 animate-spin text-muted-foreground" />
        </div>
      ) : vocabulary ? (
        <div className="space-y-6">
          {/* Statistics Summary */}
          <div className="grid grid-cols-2 md:grid-cols-4 lg:grid-cols-6 gap-4">
            <Card>
              <CardContent className="pt-4">
                <p className="text-2xl font-bold">{vocabulary.vocabulary_size.toLocaleString()}</p>
                <p className="text-xs text-muted-foreground">Vocabulary Size</p>
              </CardContent>
            </Card>
            <Card>
              <CardContent className="pt-4">
                <p className="text-2xl font-bold">{vocabulary.total_tokens.toLocaleString()}</p>
                <p className="text-xs text-muted-foreground">Total Tokens</p>
              </CardContent>
            </Card>
            <Card>
              <CardContent className="pt-4">
                <p className="text-2xl font-bold">{stats?.ttr.toFixed(4)}</p>
                <p className="text-xs text-muted-foreground">Type-Token Ratio</p>
              </CardContent>
            </Card>
            <Card>
              <CardContent className="pt-4">
                <p className="text-2xl font-bold">{stats?.hapaxLegomena.toLocaleString()}</p>
                <p className="text-xs text-muted-foreground">
                  Hapax ({stats?.hapaxPercentage.toFixed(1)}%)
                </p>
              </CardContent>
            </Card>
            <Card>
              <CardContent className="pt-4">
                <p className="text-2xl font-bold">{stats?.maxFreq.toLocaleString()}</p>
                <p className="text-xs text-muted-foreground">Max Frequency</p>
              </CardContent>
            </Card>
            <Card>
              <CardContent className="pt-4">
                <p className="text-2xl font-bold">{stats?.mean.toFixed(1)}</p>
                <p className="text-xs text-muted-foreground">Mean Frequency</p>
              </CardContent>
            </Card>
          </div>

          {/* Visualizations */}
          <Tabs defaultValue="frequency">
            <TabsList>
              <TabsTrigger value="frequency">
                <BarChart3 className="w-4 h-4 mr-2" />
                Top Glosses
              </TabsTrigger>
              <TabsTrigger value="distribution">Distribution</TabsTrigger>
              <TabsTrigger value="zipf">
                <TrendingDown className="w-4 h-4 mr-2" />
                Zipf's Law
              </TabsTrigger>
            </TabsList>

            <TabsContent value="frequency" className="mt-4">
              <Card>
                <CardHeader>
                  <div className="flex items-center justify-between">
                    <div>
                      <CardTitle>Top {displayLimit} Most Frequent Glosses</CardTitle>
                      <CardDescription>Click bars to see gloss details</CardDescription>
                    </div>
                    <div className="flex gap-2">
                      {[10, 20, 50].map((n) => (
                        <Button
                          key={n}
                          variant={displayLimit === n ? 'default' : 'outline'}
                          size="sm"
                          onClick={() => setDisplayLimit(n)}
                        >
                          Top {n}
                        </Button>
                      ))}
                    </div>
                  </div>
                </CardHeader>
                <CardContent>
                  <ResponsiveContainer width="100%" height={Math.max(400, displayLimit * 25)}>
                    <BarChart data={topGlossesData} layout="vertical">
                      <CartesianGrid strokeDasharray="3 3" />
                      <XAxis type="number" />
                      <YAxis dataKey="name" type="category" width={120} tick={{ fontSize: 12 }} />
                      <Tooltip formatter={(value: number) => [value.toLocaleString(), 'Count']} />
                      <Bar dataKey="count" fill="#3b82f6" radius={[0, 4, 4, 0]} />
                    </BarChart>
                  </ResponsiveContainer>
                </CardContent>
              </Card>
            </TabsContent>

            <TabsContent value="distribution" className="mt-4">
              <Card>
                <CardHeader>
                  <CardTitle>Frequency Distribution</CardTitle>
                  <CardDescription>Number of glosses in each frequency range</CardDescription>
                </CardHeader>
                <CardContent>
                  <ResponsiveContainer width="100%" height={300}>
                    <BarChart data={frequencyDistribution}>
                      <CartesianGrid strokeDasharray="3 3" />
                      <XAxis dataKey="range" />
                      <YAxis />
                      <Tooltip formatter={(value: number) => [value.toLocaleString(), 'Glosses']} />
                      <Bar dataKey="count" fill="#10b981" radius={[4, 4, 0, 0]} />
                    </BarChart>
                  </ResponsiveContainer>
                </CardContent>
              </Card>
            </TabsContent>

            <TabsContent value="zipf" className="mt-4">
              <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
                <Card>
                  <CardHeader>
                    <CardTitle>Zipf's Law (Log-Log Plot)</CardTitle>
                    <CardDescription>Frequency vs. rank on logarithmic scales</CardDescription>
                  </CardHeader>
                  <CardContent>
                    <ResponsiveContainer width="100%" height={300}>
                      <ScatterChart>
                        <CartesianGrid strokeDasharray="3 3" />
                        <XAxis dataKey="logRank" name="Log Rank" type="number" domain={['auto', 'auto']} label={{ value: 'log(rank)', position: 'bottom' }} />
                        <YAxis dataKey="logFreq" name="Log Frequency" type="number" domain={['auto', 'auto']} label={{ value: 'log(frequency)', angle: -90, position: 'insideLeft' }} />
                        <ZAxis range={[50, 50]} />
                        <Tooltip
                          content={({ active, payload }) => {
                            if (active && payload && payload.length) {
                              const data = payload[0].payload
                              return (
                                <div className="bg-background border rounded p-2 text-sm">
                                  <p className="font-medium">{data.word}</p>
                                  <p>Rank: {data.rank}</p>
                                  <p>Frequency: {data.frequency.toLocaleString()}</p>
                                </div>
                              )
                            }
                            return null
                          }}
                        />
                        <Scatter data={zipfData} fill="#8b5cf6" />
                      </ScatterChart>
                    </ResponsiveContainer>
                  </CardContent>
                </Card>

                <Card>
                  <CardHeader>
                    <CardTitle>Rank-Frequency Curve</CardTitle>
                    <CardDescription>Linear scale showing the long tail distribution</CardDescription>
                  </CardHeader>
                  <CardContent>
                    <ResponsiveContainer width="100%" height={300}>
                      <LineChart data={zipfData}>
                        <CartesianGrid strokeDasharray="3 3" />
                        <XAxis dataKey="rank" label={{ value: 'Rank', position: 'bottom' }} />
                        <YAxis label={{ value: 'Frequency', angle: -90, position: 'insideLeft' }} />
                        <Tooltip
                          content={({ active, payload }) => {
                            if (active && payload && payload.length) {
                              const data = payload[0].payload
                              return (
                                <div className="bg-background border rounded p-2 text-sm">
                                  <p className="font-medium">{data.word}</p>
                                  <p>Rank: {data.rank}</p>
                                  <p>Frequency: {data.frequency.toLocaleString()}</p>
                                </div>
                              )
                            }
                            return null
                          }}
                        />
                        <Line type="monotone" dataKey="frequency" stroke="#f59e0b" dot={false} strokeWidth={2} />
                      </LineChart>
                    </ResponsiveContainer>
                  </CardContent>
                </Card>
              </div>
            </TabsContent>
          </Tabs>

          {/* Full Vocabulary Table — sortable */}
          <Card>
            <CardHeader>
              <div className="flex items-center justify-between">
                <div>
                  <CardTitle>Complete Vocabulary</CardTitle>
                  <CardDescription>
                    {tableFilter
                      ? `${sorted.length.toLocaleString()} of ${vocabulary.vocabulary_size.toLocaleString()} glosses`
                      : `All ${vocabulary.vocabulary_size.toLocaleString()} unique glosses`}
                  </CardDescription>
                </div>
                <div className="relative w-64">
                  <Search className="absolute left-2.5 top-1/2 -translate-y-1/2 w-4 h-4 text-muted-foreground" />
                  <Input
                    value={tableFilter}
                    onChange={e => setTableFilter(e.target.value)}
                    placeholder="Filter glosses..."
                    className="pl-9 h-9"
                  />
                </div>
              </div>
            </CardHeader>
            <CardContent className="p-0">
              <div className="max-h-[600px] overflow-auto">
                <table className="w-full text-sm">
                  <thead className="sticky top-0 bg-card z-10 border-b border-border">
                    <tr>
                      <SortHeader
                        label="Rank"
                        sortKey="rank"
                        currentKey={sortKey}
                        currentDir={sortDir}
                        onToggle={toggleSort}
                        className="w-20 text-right"
                      />
                      <SortHeader
                        label="Gloss"
                        sortKey="gloss"
                        currentKey={sortKey}
                        currentDir={sortDir}
                        onToggle={toggleSort}
                        className="text-left"
                      />
                      <SortHeader
                        label="Frequency"
                        sortKey="count"
                        currentKey={sortKey}
                        currentDir={sortDir}
                        onToggle={toggleSort}
                        className="w-32 text-right"
                      />
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-border">
                    {sorted.map((row) => (
                      <tr key={row.gloss} className="hover:bg-muted/50 transition-colors">
                        <td className="px-4 py-2 text-right text-muted-foreground font-mono text-xs">
                          {row.rank}
                        </td>
                        <td className="px-4 py-2">
                          <ClickableGloss
                            gloss={row.gloss}
                            category="gloss"
                            className="font-medium hover:underline cursor-pointer text-left"
                          />
                        </td>
                        <td className="px-4 py-2 text-right font-mono">
                          {row.count.toLocaleString()}
                        </td>
                      </tr>
                    ))}
                    {sorted.length === 0 && (
                      <tr>
                        <td colSpan={3} className="px-4 py-8 text-center text-muted-foreground">
                          {tableFilter ? 'No glosses match your filter' : 'No vocabulary data'}
                        </td>
                      </tr>
                    )}
                  </tbody>
                </table>
              </div>
            </CardContent>
          </Card>
        </div>
      ) : (
        <Card className="h-64 flex items-center justify-center">
          <div className="text-center text-muted-foreground">
            <p>Failed to load vocabulary data</p>
          </div>
        </Card>
      )}
    </div>
  )
}

// Sortable column header
function SortHeader({
  label,
  sortKey: key,
  currentKey,
  currentDir,
  onToggle,
  className = '',
}: {
  label: string
  sortKey: string
  currentKey: string | null
  currentDir: 'asc' | 'desc'
  onToggle: (key: string) => void
  className?: string
}) {
  const isActive = currentKey === key
  return (
    <th className={`px-4 py-2.5 font-medium text-muted-foreground ${className}`}>
      <button
        onClick={() => onToggle(key)}
        className="inline-flex items-center gap-1 hover:text-foreground transition-colors"
      >
        {label}
        {isActive ? (
          currentDir === 'asc' ? (
            <ArrowUp className="w-3.5 h-3.5" />
          ) : (
            <ArrowDown className="w-3.5 h-3.5" />
          )
        ) : (
          <ArrowUpDown className="w-3.5 h-3.5 opacity-40" />
        )}
      </button>
    </th>
  )
}

export default VocabularyAnalysis
