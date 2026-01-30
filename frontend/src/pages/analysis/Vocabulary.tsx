import { useState, useMemo } from 'react'
import { useQuery } from '@tanstack/react-query'
import { useSearchParams, Link } from 'react-router-dom'
import {
  BookOpen,
  Database,
  Loader2,
  Download,
  ArrowLeft,
  BarChart3,
  TrendingDown,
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
import { Button } from '@/components/ui/Button'
import { Tabs, TabsContent, TabsList, TabsTrigger } from '@/components/ui/Tabs'
import * as api from '@/api'

export function VocabularyAnalysis() {
  const [searchParams] = useSearchParams()
  const [selectedDataset, setSelectedDataset] = useState<string | null>(
    searchParams.get('dataset')
  )
  const [displayLimit, setDisplayLimit] = useState(20)

  // Fetch available datasets from API
  const { data: datasets, isLoading: isLoadingDatasets } = useQuery({
    queryKey: ['datasets-list'],
    queryFn: api.listDatasets,
  })

  // Fetch vocabulary with higher limit for analysis
  const { data: vocabulary, isLoading: isLoadingVocab } = useQuery({
    queryKey: ['dataset-vocabulary', selectedDataset, 500],
    queryFn: () => api.getDatasetVocabulary(selectedDataset!, 500),
    enabled: !!selectedDataset,
  })

  // Transform vocabulary data for bar chart (top N)
  const topGlossesData = useMemo(() => {
    if (!vocabulary?.frequencies) return []
    return Object.entries(vocabulary.frequencies)
      .slice(0, displayLimit)
      .map(([name, count]) => ({ name, count }))
  }, [vocabulary?.frequencies, displayLimit])

  // Prepare Zipf's law data (log-log plot)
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

  // Calculate frequency distribution bins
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

  // Calculate vocabulary statistics
  const stats = useMemo(() => {
    if (!vocabulary?.frequencies) return null
    const freqs = Object.values(vocabulary.frequencies)
    const hapaxLegomena = freqs.filter((f) => f === 1).length
    const disLegomena = freqs.filter((f) => f === 2).length
    const maxFreq = Math.max(...freqs)
    const minFreq = Math.min(...freqs)
    const median = freqs.sort((a, b) => a - b)[Math.floor(freqs.length / 2)]
    const mean = freqs.reduce((a, b) => a + b, 0) / freqs.length
    const ttr = vocabulary.vocabulary_size / vocabulary.total_tokens

    return {
      hapaxLegomena,
      disLegomena,
      maxFreq,
      minFreq,
      median,
      mean,
      ttr,
      hapaxPercentage: (hapaxLegomena / vocabulary.vocabulary_size) * 100,
    }
  }, [vocabulary])

  // Export vocabulary to CSV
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
    a.download = `vocabulary_${selectedDataset}.csv`
    a.click()
    URL.revokeObjectURL(url)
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
              <BookOpen className="w-8 h-8 text-blue-500" />
              Vocabulary Analysis
            </h1>
            <p className="text-muted-foreground mt-2">
              Explore gloss frequencies, distributions, and lexical statistics
            </p>
          </div>
          {selectedDataset && vocabulary && (
            <Button onClick={exportToCSV} variant="outline">
              <Download className="w-4 h-4 mr-2" />
              Export CSV
            </Button>
          )}
        </div>
      </div>

      {/* Dataset Selector */}
      <Card className="mb-6">
        <CardHeader className="pb-3">
          <CardTitle className="text-sm flex items-center gap-2">
            <Database className="w-4 h-4" />
            Dataset
          </CardTitle>
        </CardHeader>
        <CardContent>
          {isLoadingDatasets ? (
            <div className="flex items-center gap-2 text-muted-foreground">
              <Loader2 className="w-4 h-4 animate-spin" />
              Loading datasets...
            </div>
          ) : datasets && datasets.length > 0 ? (
            <div className="flex flex-wrap gap-2">
              {datasets.map((dataset) => (
                <Button
                  key={dataset.name}
                  variant={selectedDataset === dataset.name ? 'default' : 'outline'}
                  size="sm"
                  onClick={() => setSelectedDataset(dataset.name)}
                >
                  {dataset.name.toUpperCase()}
                </Button>
              ))}
            </div>
          ) : (
            <div className="text-muted-foreground">No datasets available</div>
          )}
        </CardContent>
      </Card>

      {selectedDataset ? (
        isLoadingVocab ? (
          <div className="flex items-center justify-center py-12">
            <Loader2 className="w-8 h-8 animate-spin text-muted-foreground" />
          </div>
        ) : vocabulary ? (
          <div className="space-y-6">
            {/* Statistics Summary */}
            <div className="grid grid-cols-2 md:grid-cols-4 lg:grid-cols-6 gap-4">
              <Card>
                <CardContent className="pt-4">
                  <p className="text-2xl font-bold">
                    {vocabulary.vocabulary_size.toLocaleString()}
                  </p>
                  <p className="text-xs text-muted-foreground">Vocabulary Size</p>
                </CardContent>
              </Card>
              <Card>
                <CardContent className="pt-4">
                  <p className="text-2xl font-bold">
                    {vocabulary.total_tokens.toLocaleString()}
                  </p>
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
                  <p className="text-2xl font-bold">
                    {stats?.hapaxLegomena.toLocaleString()}
                  </p>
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
                        <CardDescription>
                          Click bars to see gloss details
                        </CardDescription>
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
                        <YAxis
                          dataKey="name"
                          type="category"
                          width={120}
                          tick={{ fontSize: 12 }}
                        />
                        <Tooltip
                          formatter={(value: number) => [value.toLocaleString(), 'Count']}
                        />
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
                    <CardDescription>
                      Number of glosses in each frequency range
                    </CardDescription>
                  </CardHeader>
                  <CardContent>
                    <ResponsiveContainer width="100%" height={300}>
                      <BarChart data={frequencyDistribution}>
                        <CartesianGrid strokeDasharray="3 3" />
                        <XAxis dataKey="range" />
                        <YAxis />
                        <Tooltip
                          formatter={(value: number) => [
                            value.toLocaleString(),
                            'Glosses',
                          ]}
                        />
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
                      <CardDescription>
                        Frequency vs. rank on logarithmic scales
                      </CardDescription>
                    </CardHeader>
                    <CardContent>
                      <ResponsiveContainer width="100%" height={300}>
                        <ScatterChart>
                          <CartesianGrid strokeDasharray="3 3" />
                          <XAxis
                            dataKey="logRank"
                            name="Log Rank"
                            type="number"
                            domain={['auto', 'auto']}
                            label={{ value: 'log(rank)', position: 'bottom' }}
                          />
                          <YAxis
                            dataKey="logFreq"
                            name="Log Frequency"
                            type="number"
                            domain={['auto', 'auto']}
                            label={{
                              value: 'log(frequency)',
                              angle: -90,
                              position: 'insideLeft',
                            }}
                          />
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
                      <CardDescription>
                        Linear scale showing the long tail distribution
                      </CardDescription>
                    </CardHeader>
                    <CardContent>
                      <ResponsiveContainer width="100%" height={300}>
                        <LineChart data={zipfData}>
                          <CartesianGrid strokeDasharray="3 3" />
                          <XAxis
                            dataKey="rank"
                            label={{ value: 'Rank', position: 'bottom' }}
                          />
                          <YAxis
                            label={{
                              value: 'Frequency',
                              angle: -90,
                              position: 'insideLeft',
                            }}
                          />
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
                          <Line
                            type="monotone"
                            dataKey="frequency"
                            stroke="#f59e0b"
                            dot={false}
                            strokeWidth={2}
                          />
                        </LineChart>
                      </ResponsiveContainer>
                    </CardContent>
                  </Card>
                </div>
              </TabsContent>
            </Tabs>

            {/* Full Vocabulary Table */}
            <Card>
              <CardHeader>
                <CardTitle>Complete Vocabulary</CardTitle>
                <CardDescription>
                  All {vocabulary.vocabulary_size.toLocaleString()} unique glosses
                </CardDescription>
              </CardHeader>
              <CardContent>
                <div className="grid grid-cols-2 md:grid-cols-4 lg:grid-cols-6 gap-2 max-h-[400px] overflow-auto">
                  {Object.entries(vocabulary.frequencies).map(([gloss, count]) => (
                    <div
                      key={gloss}
                      className="flex justify-between items-center p-2 bg-muted/50 rounded text-sm hover:bg-muted transition-colors"
                    >
                      <span className="font-medium truncate flex-1">{gloss}</span>
                      <span className="text-muted-foreground ml-2 font-mono text-xs">
                        {count}
                      </span>
                    </div>
                  ))}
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
        )
      ) : (
        <Card className="h-64 flex items-center justify-center">
          <div className="text-center text-muted-foreground">
            <Database className="w-12 h-12 mx-auto mb-4 opacity-50" />
            <p>Select a dataset above to analyze its vocabulary</p>
          </div>
        </Card>
      )}
    </div>
  )
}

export default VocabularyAnalysis
