import { useState, useMemo } from 'react'
import { useSearchParams, Link } from 'react-router-dom'
import { useQuery } from '@tanstack/react-query'
import {
  Hand,
  Database,
  Loader2,
  ArrowLeft,
  BarChart3,
  Network,
  GitCompare,
  Info,
  Download,
  Layers,
} from 'lucide-react'
import {
  BarChart,
  Bar,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  ResponsiveContainer,
  PieChart,
  Pie,
  Cell,
  RadarChart,
  PolarGrid,
  PolarAngleAxis,
  PolarRadiusAxis,
  Radar,
  Legend,
} from 'recharts'
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/Card'
import { Button } from '@/components/ui/Button'
import { Input } from '@/components/ui/Input'
import { Tabs, TabsContent, TabsList, TabsTrigger } from '@/components/ui/Tabs'
import * as api from '@/api'

// ============================================================================
// Types
// ============================================================================

interface PhonologicalParameter {
  name: string
  values: ParameterValue[]
}

interface ParameterValue {
  value: string
  frequency: number
  percentage: number
  examples: string[]
}

interface MinimalPairResult {
  sign1: string
  sign2: string
  differingParameter: string
  sign1Value: string
  sign2Value: string
  similarity: number
}

interface PhonologicalNeighbor {
  sign: string
  neighbors: { sign: string; distance: number; sharedParams: string[] }[]
}

// ============================================================================
// Mock Data Generator
// ============================================================================

function generateMockPhonologyData(vocabulary: Record<string, number> | undefined) {
  const signs = vocabulary ? Object.keys(vocabulary) :
    Array.from({ length: 100 }, (_, i) => `SIGN-${i + 1}`)

  // Handshape inventory
  const handshapes = [
    '1 (index)', 'B (flat)', '5 (spread)', 'A (fist)', 'C (curved)',
    'O (closed)', 'S (fist thumb)', 'V (2 fingers)', 'Y (ily)',
    'L (L-shape)', 'F (9)', 'G (bent index)', 'K (bent V)',
    'R (crossed)', 'W (3 fingers)', 'X (hook)', 'E (curved)', 'M (closed fist)',
  ]

  // Location inventory
  const locations = [
    'neutral space', 'forehead', 'chin', 'cheek', 'nose',
    'mouth', 'neck', 'chest', 'shoulder', 'arm',
    'hand', 'wrist', 'elbow', 'stomach', 'ear',
  ]

  // Movement types
  const movements = [
    'none', 'straight', 'arc', 'circular', 'zigzag',
    'repeated', 'alternating', 'wiggle', 'tracing',
    'approaching', 'separating', 'crossing',
  ]

  // Orientations
  const orientations = [
    'palm up', 'palm down', 'palm in', 'palm out',
    'palm sideways', 'fingertips up', 'fingertips out',
    'fingertips sideways',
  ]

  // Generate distributions
  const generateDistribution = (values: string[]): ParameterValue[] => {
    let remaining = 100
    return values.map((value, i) => {
      const isLast = i === values.length - 1
      const percentage = isLast ? remaining : Math.random() * (remaining / 2)
      remaining -= percentage
      const freq = Math.floor(percentage * signs.length / 100)
      return {
        value,
        frequency: freq,
        percentage,
        examples: signs.slice(i * 3, i * 3 + 3),
      }
    }).sort((a, b) => b.frequency - a.frequency)
  }

  const parameters: PhonologicalParameter[] = [
    { name: 'Handshape', values: generateDistribution(handshapes) },
    { name: 'Location', values: generateDistribution(locations) },
    { name: 'Movement', values: generateDistribution(movements) },
    { name: 'Orientation', values: generateDistribution(orientations) },
  ]

  // Generate minimal pairs
  const minimalPairs: MinimalPairResult[] = []
  const paramNames = ['Handshape', 'Location', 'Movement', 'Orientation']

  for (let i = 0; i < 30; i++) {
    const idx1 = Math.floor(Math.random() * signs.length)
    const idx2 = Math.floor(Math.random() * signs.length)
    if (idx1 !== idx2) {
      const param = paramNames[Math.floor(Math.random() * paramNames.length)]
      const paramData = parameters.find(p => p.name === param)!
      const val1 = paramData.values[Math.floor(Math.random() * paramData.values.length)].value
      const val2 = paramData.values[Math.floor(Math.random() * paramData.values.length)].value

      if (val1 !== val2) {
        minimalPairs.push({
          sign1: signs[idx1],
          sign2: signs[idx2],
          differingParameter: param,
          sign1Value: val1,
          sign2Value: val2,
          similarity: 0.7 + Math.random() * 0.25,
        })
      }
    }
  }

  // Sort by similarity
  minimalPairs.sort((a, b) => b.similarity - a.similarity)

  // Generate phonological neighborhoods
  const neighborhoods: PhonologicalNeighbor[] = signs.slice(0, 20).map(sign => ({
    sign,
    neighbors: signs
      .filter(s => s !== sign)
      .slice(0, Math.floor(Math.random() * 8) + 2)
      .map(s => ({
        sign: s,
        distance: Math.floor(Math.random() * 3) + 1,
        sharedParams: paramNames.slice(0, Math.floor(Math.random() * 3) + 1),
      })),
  }))

  // Statistics
  const stats = {
    totalSigns: signs.length,
    uniqueHandshapes: handshapes.length,
    uniqueLocations: locations.length,
    uniqueMovements: movements.length,
    avgNeighborhoodSize: neighborhoods.reduce((sum, n) => sum + n.neighbors.length, 0) / neighborhoods.length,
    minimalPairsCount: minimalPairs.length,
  }

  return {
    parameters,
    minimalPairs,
    neighborhoods,
    stats,
    signs,
  }
}

// ============================================================================
// Colors
// ============================================================================

const PARAM_COLORS: Record<string, string> = {
  'Handshape': '#3b82f6',
  'Location': '#10b981',
  'Movement': '#f59e0b',
  'Orientation': '#8b5cf6',
}

const CHART_COLORS = ['#3b82f6', '#10b981', '#f59e0b', '#8b5cf6', '#ec4899', '#14b8a6', '#6366f1', '#f97316']

// ============================================================================
// Main Component
// ============================================================================

export function PhonologyAnalysis() {
  const [searchParams] = useSearchParams()
  const [selectedDataset, setSelectedDataset] = useState<string | null>(
    searchParams.get('dataset')
  )
  const [selectedParameter, setSelectedParameter] = useState<string>('Handshape')
  const [searchTerm, setSearchTerm] = useState('')
  const [minimalPairFilter, setMinimalPairFilter] = useState<string | null>(null)

  // Fetch available datasets
  const { data: datasets, isLoading: isLoadingDatasets } = useQuery({
    queryKey: ['datasets-list'],
    queryFn: api.listDatasets,
  })

  // Fetch vocabulary
  const { data: vocabulary, isLoading: isLoadingVocab } = useQuery({
    queryKey: ['dataset-vocabulary', selectedDataset, 500],
    queryFn: () => api.getDatasetVocabulary(selectedDataset!, 500),
    enabled: !!selectedDataset,
  })

  // Generate mock phonology data
  const phonologyData = useMemo(() => {
    if (!selectedDataset) return null
    return generateMockPhonologyData(vocabulary?.frequencies)
  }, [selectedDataset, vocabulary?.frequencies])

  // Filter minimal pairs
  const filteredMinimalPairs = useMemo(() => {
    if (!phonologyData) return []
    let pairs = phonologyData.minimalPairs

    if (minimalPairFilter) {
      pairs = pairs.filter(p => p.differingParameter === minimalPairFilter)
    }

    if (searchTerm) {
      pairs = pairs.filter(p =>
        p.sign1.toLowerCase().includes(searchTerm.toLowerCase()) ||
        p.sign2.toLowerCase().includes(searchTerm.toLowerCase())
      )
    }

    return pairs
  }, [phonologyData, minimalPairFilter, searchTerm])

  // Prepare radar chart data
  const radarData = useMemo(() => {
    if (!phonologyData) return []
    return phonologyData.parameters.map(p => ({
      parameter: p.name,
      uniqueValues: p.values.length,
      coverage: p.values.reduce((sum, v) => sum + v.frequency, 0),
    }))
  }, [phonologyData])

  // Export data
  const exportData = () => {
    if (!phonologyData) return

    const exportObj = {
      dataset: selectedDataset,
      timestamp: new Date().toISOString(),
      statistics: phonologyData.stats,
      parameters: phonologyData.parameters,
      minimal_pairs: phonologyData.minimalPairs,
    }

    const blob = new Blob([JSON.stringify(exportObj, null, 2)], { type: 'application/json' })
    const url = URL.createObjectURL(blob)
    const a = document.createElement('a')
    a.href = url
    a.download = `phonology_${selectedDataset}_${new Date().toISOString().split('T')[0]}.json`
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
              <Hand className="w-8 h-8 text-orange-500" />
              Phonological Analysis
            </h1>
            <p className="text-muted-foreground mt-2">
              Analyze handshapes, locations, movements, and minimal pairs
            </p>
          </div>
          {phonologyData && (
            <Button onClick={exportData} variant="outline">
              <Download className="w-4 h-4 mr-2" />
              Export Data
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
        ) : phonologyData ? (
          <div className="space-y-6">
            {/* Summary Stats */}
            <div className="grid grid-cols-2 md:grid-cols-3 lg:grid-cols-6 gap-4">
              <Card>
                <CardContent className="pt-4">
                  <p className="text-2xl font-bold">
                    {phonologyData.stats.totalSigns.toLocaleString()}
                  </p>
                  <p className="text-xs text-muted-foreground">Total Signs</p>
                </CardContent>
              </Card>
              <Card>
                <CardContent className="pt-4">
                  <p className="text-2xl font-bold text-blue-500">
                    {phonologyData.stats.uniqueHandshapes}
                  </p>
                  <p className="text-xs text-muted-foreground">Handshapes</p>
                </CardContent>
              </Card>
              <Card>
                <CardContent className="pt-4">
                  <p className="text-2xl font-bold text-green-500">
                    {phonologyData.stats.uniqueLocations}
                  </p>
                  <p className="text-xs text-muted-foreground">Locations</p>
                </CardContent>
              </Card>
              <Card>
                <CardContent className="pt-4">
                  <p className="text-2xl font-bold text-amber-500">
                    {phonologyData.stats.uniqueMovements}
                  </p>
                  <p className="text-xs text-muted-foreground">Movements</p>
                </CardContent>
              </Card>
              <Card>
                <CardContent className="pt-4">
                  <p className="text-2xl font-bold text-purple-500">
                    {phonologyData.stats.minimalPairsCount}
                  </p>
                  <p className="text-xs text-muted-foreground">Minimal Pairs</p>
                </CardContent>
              </Card>
              <Card>
                <CardContent className="pt-4">
                  <p className="text-2xl font-bold">
                    {phonologyData.stats.avgNeighborhoodSize.toFixed(1)}
                  </p>
                  <p className="text-xs text-muted-foreground">Avg Neighbors</p>
                </CardContent>
              </Card>
            </div>

            <Tabs defaultValue="inventory">
              <TabsList>
                <TabsTrigger value="inventory">
                  <Layers className="w-4 h-4 mr-2" />
                  Inventory
                </TabsTrigger>
                <TabsTrigger value="distributions">
                  <BarChart3 className="w-4 h-4 mr-2" />
                  Distributions
                </TabsTrigger>
                <TabsTrigger value="minimal-pairs">
                  <GitCompare className="w-4 h-4 mr-2" />
                  Minimal Pairs
                </TabsTrigger>
                <TabsTrigger value="neighborhoods">
                  <Network className="w-4 h-4 mr-2" />
                  Neighborhoods
                </TabsTrigger>
              </TabsList>

              <TabsContent value="inventory" className="mt-4">
                <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
                  {/* Parameter selector and list */}
                  <div className="lg:col-span-2">
                    <Card>
                      <CardHeader>
                        <div className="flex items-center justify-between">
                          <div>
                            <CardTitle>Parameter Inventory</CardTitle>
                            <CardDescription>
                              Values for each phonological parameter
                            </CardDescription>
                          </div>
                        </div>
                        {/* Parameter tabs */}
                        <div className="flex flex-wrap gap-2 mt-4">
                          {phonologyData.parameters.map(param => (
                            <Button
                              key={param.name}
                              size="sm"
                              variant={selectedParameter === param.name ? 'default' : 'outline'}
                              onClick={() => setSelectedParameter(param.name)}
                              className="gap-2"
                            >
                              <span
                                className="w-2 h-2 rounded-full"
                                style={{ backgroundColor: PARAM_COLORS[param.name] }}
                              />
                              {param.name}
                            </Button>
                          ))}
                        </div>
                      </CardHeader>
                      <CardContent>
                        {phonologyData.parameters
                          .filter(p => p.name === selectedParameter)
                          .map(param => (
                            <div key={param.name} className="space-y-4">
                              <ResponsiveContainer width="100%" height={300}>
                                <BarChart data={param.values.slice(0, 15)}>
                                  <CartesianGrid strokeDasharray="3 3" />
                                  <XAxis
                                    dataKey="value"
                                    tick={{ fontSize: 10 }}
                                    height={80}
                                    interval={0}
                                  />
                                  <YAxis />
                                  <Tooltip
                                    content={({ active, payload }) => {
                                      if (active && payload && payload.length) {
                                        const data = payload[0].payload as ParameterValue
                                        return (
                                          <div className="bg-background border rounded p-2 text-sm">
                                            <p className="font-medium">{data.value}</p>
                                            <p>Frequency: {data.frequency}</p>
                                            <p>{data.percentage.toFixed(1)}% of signs</p>
                                          </div>
                                        )
                                      }
                                      return null
                                    }}
                                  />
                                  <Bar
                                    dataKey="frequency"
                                    fill={PARAM_COLORS[param.name]}
                                    radius={[4, 4, 0, 0]}
                                  />
                                </BarChart>
                              </ResponsiveContainer>

                              {/* Value table */}
                              <div className="max-h-[300px] overflow-auto">
                                <table className="w-full text-sm">
                                  <thead className="bg-muted/50 sticky top-0">
                                    <tr>
                                      <th className="text-left py-2 px-3">Value</th>
                                      <th className="text-right py-2 px-3">Count</th>
                                      <th className="text-right py-2 px-3">%</th>
                                      <th className="text-left py-2 px-3">Examples</th>
                                    </tr>
                                  </thead>
                                  <tbody>
                                    {param.values.map((val, i) => (
                                      <tr key={i} className="border-t hover:bg-muted/30">
                                        <td className="py-2 px-3 font-mono">{val.value}</td>
                                        <td className="py-2 px-3 text-right">{val.frequency}</td>
                                        <td className="py-2 px-3 text-right text-muted-foreground">
                                          {val.percentage.toFixed(1)}%
                                        </td>
                                        <td className="py-2 px-3">
                                          <div className="flex gap-1">
                                            {val.examples.slice(0, 2).map((ex, j) => (
                                              <span
                                                key={j}
                                                className="px-1.5 py-0.5 bg-muted text-xs rounded"
                                              >
                                                {ex}
                                              </span>
                                            ))}
                                          </div>
                                        </td>
                                      </tr>
                                    ))}
                                  </tbody>
                                </table>
                              </div>
                            </div>
                          ))}
                      </CardContent>
                    </Card>
                  </div>

                  {/* Overview radar */}
                  <div>
                    <Card>
                      <CardHeader>
                        <CardTitle>Parameter Overview</CardTitle>
                        <CardDescription>
                          Comparison of parameter complexity
                        </CardDescription>
                      </CardHeader>
                      <CardContent>
                        <ResponsiveContainer width="100%" height={300}>
                          <RadarChart data={radarData}>
                            <PolarGrid />
                            <PolarAngleAxis dataKey="parameter" tick={{ fontSize: 12 }} />
                            <PolarRadiusAxis />
                            <Radar
                              name="Unique Values"
                              dataKey="uniqueValues"
                              stroke="#3b82f6"
                              fill="#3b82f6"
                              fillOpacity={0.5}
                            />
                          </RadarChart>
                        </ResponsiveContainer>
                      </CardContent>
                    </Card>

                    <Card className="mt-4">
                      <CardHeader>
                        <CardTitle className="text-sm flex items-center gap-2">
                          <Info className="w-4 h-4" />
                          About Phonological Parameters
                        </CardTitle>
                      </CardHeader>
                      <CardContent className="text-sm text-muted-foreground space-y-2">
                        <p>
                          <strong>Handshape:</strong> The configuration of the fingers
                          and hand during sign production.
                        </p>
                        <p>
                          <strong>Location:</strong> Where in signing space or on the
                          body the sign is produced.
                        </p>
                        <p>
                          <strong>Movement:</strong> The path and manner of motion
                          during sign production.
                        </p>
                        <p>
                          <strong>Orientation:</strong> The direction the palm and
                          fingers face.
                        </p>
                      </CardContent>
                    </Card>
                  </div>
                </div>
              </TabsContent>

              <TabsContent value="distributions" className="mt-4">
                <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
                  {phonologyData.parameters.map(param => (
                    <Card key={param.name}>
                      <CardHeader>
                        <CardTitle className="flex items-center gap-2">
                          <span
                            className="w-3 h-3 rounded-full"
                            style={{ backgroundColor: PARAM_COLORS[param.name] }}
                          />
                          {param.name} Distribution
                        </CardTitle>
                        <CardDescription>
                          {param.values.length} unique values
                        </CardDescription>
                      </CardHeader>
                      <CardContent>
                        <ResponsiveContainer width="100%" height={250}>
                          <PieChart>
                            <Pie
                              data={param.values.slice(0, 8)}
                              cx="50%"
                              cy="50%"
                              innerRadius={50}
                              outerRadius={80}
                              paddingAngle={2}
                              dataKey="frequency"
                              label={({ percent }) =>
                                percent > 0.05 ? `${(percent * 100).toFixed(0)}%` : ''
                              }
                            >
                              {param.values.slice(0, 8).map((_, index) => (
                                <Cell
                                  key={`cell-${index}`}
                                  fill={CHART_COLORS[index % CHART_COLORS.length]}
                                />
                              ))}
                            </Pie>
                            <Tooltip />
                            <Legend
                              formatter={(value, entry) => {
                                const payload = entry.payload as unknown as ParameterValue
                                return payload?.value || value
                              }}
                            />
                          </PieChart>
                        </ResponsiveContainer>
                      </CardContent>
                    </Card>
                  ))}
                </div>
              </TabsContent>

              <TabsContent value="minimal-pairs" className="mt-4">
                <Card>
                  <CardHeader>
                    <div className="flex items-center justify-between">
                      <div>
                        <CardTitle>Minimal Pairs</CardTitle>
                        <CardDescription>
                          Signs that differ in only one phonological parameter
                        </CardDescription>
                      </div>
                      <div className="flex gap-2">
                        <Input
                          placeholder="Search signs..."
                          value={searchTerm}
                          onChange={(e) => setSearchTerm(e.target.value)}
                          className="w-40"
                        />
                      </div>
                    </div>
                    {/* Parameter filter */}
                    <div className="flex flex-wrap gap-2 mt-4">
                      <Button
                        size="sm"
                        variant={minimalPairFilter === null ? 'default' : 'outline'}
                        onClick={() => setMinimalPairFilter(null)}
                      >
                        All
                      </Button>
                      {phonologyData.parameters.map(param => (
                        <Button
                          key={param.name}
                          size="sm"
                          variant={minimalPairFilter === param.name ? 'default' : 'outline'}
                          onClick={() => setMinimalPairFilter(param.name)}
                          className="gap-2"
                        >
                          <span
                            className="w-2 h-2 rounded-full"
                            style={{ backgroundColor: PARAM_COLORS[param.name] }}
                          />
                          {param.name}
                        </Button>
                      ))}
                    </div>
                  </CardHeader>
                  <CardContent>
                    <div className="max-h-[500px] overflow-auto">
                      <table className="w-full text-sm">
                        <thead className="bg-muted/50 sticky top-0">
                          <tr>
                            <th className="text-left py-2 px-3">Sign 1</th>
                            <th className="text-left py-2 px-3">Sign 2</th>
                            <th className="text-left py-2 px-3">Differs In</th>
                            <th className="text-left py-2 px-3">Sign 1 Value</th>
                            <th className="text-left py-2 px-3">Sign 2 Value</th>
                            <th className="text-right py-2 px-3">Similarity</th>
                          </tr>
                        </thead>
                        <tbody>
                          {filteredMinimalPairs.map((pair, i) => (
                            <tr key={i} className="border-t hover:bg-muted/30">
                              <td className="py-2 px-3 font-mono font-medium">
                                {pair.sign1}
                              </td>
                              <td className="py-2 px-3 font-mono font-medium">
                                {pair.sign2}
                              </td>
                              <td className="py-2 px-3">
                                <span
                                  className="px-2 py-0.5 rounded text-xs"
                                  style={{
                                    backgroundColor: `${PARAM_COLORS[pair.differingParameter]}20`,
                                    color: PARAM_COLORS[pair.differingParameter],
                                  }}
                                >
                                  {pair.differingParameter}
                                </span>
                              </td>
                              <td className="py-2 px-3 text-muted-foreground">
                                {pair.sign1Value}
                              </td>
                              <td className="py-2 px-3 text-muted-foreground">
                                {pair.sign2Value}
                              </td>
                              <td className="py-2 px-3 text-right font-mono">
                                {(pair.similarity * 100).toFixed(0)}%
                              </td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>

                    {filteredMinimalPairs.length === 0 && (
                      <div className="text-center py-8 text-muted-foreground">
                        No minimal pairs found matching the current filters
                      </div>
                    )}
                  </CardContent>
                </Card>
              </TabsContent>

              <TabsContent value="neighborhoods" className="mt-4">
                <Card>
                  <CardHeader>
                    <CardTitle>Phonological Neighborhoods</CardTitle>
                    <CardDescription>
                      Signs grouped by phonological similarity (smaller distance = more similar)
                    </CardDescription>
                  </CardHeader>
                  <CardContent>
                    <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-4 max-h-[600px] overflow-auto">
                      {phonologyData.neighborhoods.map((neighborhood, i) => (
                        <div
                          key={i}
                          className="p-4 border rounded-lg hover:bg-muted/30 transition-colors"
                        >
                          <div className="flex items-center justify-between mb-3">
                            <span className="font-mono font-medium text-lg">
                              {neighborhood.sign}
                            </span>
                            <span className="text-xs text-muted-foreground">
                              {neighborhood.neighbors.length} neighbors
                            </span>
                          </div>

                          <div className="space-y-2">
                            {neighborhood.neighbors.map((neighbor, j) => (
                              <div
                                key={j}
                                className="flex items-center justify-between text-sm"
                              >
                                <div className="flex items-center gap-2">
                                  <span className="font-mono">{neighbor.sign}</span>
                                  <div className="flex gap-1">
                                    {neighbor.sharedParams.map((param, k) => (
                                      <span
                                        key={k}
                                        className="w-2 h-2 rounded-full"
                                        style={{ backgroundColor: PARAM_COLORS[param] }}
                                        title={param}
                                      />
                                    ))}
                                  </div>
                                </div>
                                <span className="text-xs text-muted-foreground">
                                  d={neighbor.distance}
                                </span>
                              </div>
                            ))}
                          </div>
                        </div>
                      ))}
                    </div>

                    {/* Legend */}
                    <div className="flex gap-4 mt-6 pt-4 border-t text-sm">
                      <span className="text-muted-foreground">Shared parameters:</span>
                      {Object.entries(PARAM_COLORS).map(([name, color]) => (
                        <div key={name} className="flex items-center gap-1">
                          <span
                            className="w-3 h-3 rounded-full"
                            style={{ backgroundColor: color }}
                          />
                          <span>{name}</span>
                        </div>
                      ))}
                    </div>
                  </CardContent>
                </Card>
              </TabsContent>
            </Tabs>
          </div>
        ) : null
      ) : (
        <Card className="h-64 flex items-center justify-center">
          <div className="text-center text-muted-foreground">
            <Database className="w-12 h-12 mx-auto mb-4 opacity-50" />
            <p>Select a dataset above to analyze phonological patterns</p>
          </div>
        </Card>
      )}
    </div>
  )
}

export default PhonologyAnalysis
