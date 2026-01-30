import { useState, useMemo } from 'react'
import { useSearchParams, Link } from 'react-router-dom'
import { useQuery } from '@tanstack/react-query'
import {
  Eye,
  Database,
  Loader2,
  ArrowLeft,
  Layers,
  GitMerge,
  BarChart3,
  Network,
  Timer,
  Info,
} from 'lucide-react'
import {
  BarChart,
  Bar,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  ResponsiveContainer,
  Legend,
  Cell,
  PieChart,
  Pie,
} from 'recharts'
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/Card'
import { Button } from '@/components/ui/Button'
import { Input } from '@/components/ui/Input'
import { Tabs, TabsContent, TabsList, TabsTrigger } from '@/components/ui/Tabs'
import * as api from '@/api'

// ============================================================================
// Types
// ============================================================================

interface NMSInventoryItem {
  nms: string
  tier: string
  frequency: number
  percentage: number
  meanDuration: number
  examples: string[]
}

interface CooccurrenceItem {
  sign: string
  nms: string
  count: number
  percentage: number
}

interface ScopeAnalysis {
  nms: string
  meanScope: number
  minScope: number
  maxScope: number
  scopeDistribution: { scope: number; count: number }[]
}

interface TimingAnalysis {
  nms: string
  meanOnset: number // relative to sign start (negative = before, positive = after)
  meanOffset: number // relative to sign end
  distribution: { offset: number; count: number }[]
}

interface GrammaticalPattern {
  pattern: string
  nmsTypes: string[]
  frequency: number
  examples: string[]
  description: string
}

// ============================================================================
// Mock Data Generator (until API endpoints are ready)
// ============================================================================

function generateMockNMSData(vocabulary: Record<string, number> | undefined) {
  // Common NMS categories in sign languages
  const nmsCategories = {
    'Facial Expressions': [
      'raised_eyebrows', 'furrowed_brows', 'squint', 'wide_eyes',
      'nose_wrinkle', 'puffed_cheeks', 'pursed_lips', 'mouth_open',
    ],
    'Head Movements': [
      'head_nod', 'head_shake', 'head_tilt_right', 'head_tilt_left',
      'head_forward', 'head_back', 'chin_up', 'chin_down',
    ],
    'Body Movements': [
      'shoulder_raise', 'lean_forward', 'lean_back', 'body_shift_right',
      'body_shift_left', 'torso_rotation',
    ],
    'Eye Gaze': [
      'gaze_right', 'gaze_left', 'gaze_up', 'gaze_down',
      'gaze_addressee', 'gaze_away', 'eye_close',
    ],
  }

  const inventory: NMSInventoryItem[] = []
  let totalFreq = 0

  Object.entries(nmsCategories).forEach(([tier, items]) => {
    items.forEach((nms) => {
      const freq = Math.floor(Math.random() * 500) + 50
      totalFreq += freq
      inventory.push({
        nms,
        tier,
        frequency: freq,
        percentage: 0, // calculated later
        meanDuration: 0.2 + Math.random() * 0.8,
        examples: Array.from({ length: 3 }, () =>
          `SIGN-${Math.floor(Math.random() * 100)}`
        ),
      })
    })
  })

  // Calculate percentages
  inventory.forEach(item => {
    item.percentage = (item.frequency / totalFreq) * 100
  })

  // Sort by frequency
  inventory.sort((a, b) => b.frequency - a.frequency)

  // Generate co-occurrence data
  const signs = vocabulary ? Object.keys(vocabulary).slice(0, 50) :
    Array.from({ length: 50 }, (_, i) => `SIGN-${i + 1}`)

  const cooccurrences: CooccurrenceItem[] = []
  signs.slice(0, 30).forEach(sign => {
    const numNMS = Math.floor(Math.random() * 4) + 1
    const selectedNMS = inventory
      .slice(0, 15)
      .sort(() => Math.random() - 0.5)
      .slice(0, numNMS)

    selectedNMS.forEach(nmsItem => {
      cooccurrences.push({
        sign,
        nms: nmsItem.nms,
        count: Math.floor(Math.random() * 50) + 5,
        percentage: Math.random() * 100,
      })
    })
  })

  // Generate scope analysis
  const scopeAnalysis: ScopeAnalysis[] = inventory.slice(0, 10).map(item => ({
    nms: item.nms,
    meanScope: 1 + Math.random() * 4,
    minScope: 1,
    maxScope: Math.floor(3 + Math.random() * 5),
    scopeDistribution: Array.from({ length: 6 }, (_, i) => ({
      scope: i + 1,
      count: Math.floor(Math.random() * 100) + 10,
    })),
  }))

  // Generate timing analysis
  const timingAnalysis: TimingAnalysis[] = inventory.slice(0, 10).map(item => ({
    nms: item.nms,
    meanOnset: -0.1 + Math.random() * 0.3, // -100ms to +200ms
    meanOffset: Math.random() * 0.2, // 0 to +200ms
    distribution: Array.from({ length: 10 }, (_, i) => ({
      offset: (i - 5) * 0.1,
      count: Math.floor(Math.random() * 50) + 5,
    })),
  }))

  // Generate grammatical patterns
  const patterns: GrammaticalPattern[] = [
    {
      pattern: 'Yes/No Question',
      nmsTypes: ['raised_eyebrows', 'head_forward', 'gaze_addressee'],
      frequency: 234,
      examples: ['IX YOU HUNGRY', 'FINISH HOMEWORK', 'LIKE COFFEE'],
      description: 'Raised eyebrows and forward head lean mark yes/no questions',
    },
    {
      pattern: 'WH-Question',
      nmsTypes: ['furrowed_brows', 'squint', 'head_tilt_right'],
      frequency: 187,
      examples: ['WHERE GO', 'WHO THAT', 'WHY SAD'],
      description: 'Furrowed brows and squinting mark WH-questions',
    },
    {
      pattern: 'Negation',
      nmsTypes: ['head_shake', 'furrowed_brows', 'pursed_lips'],
      frequency: 312,
      examples: ['NOT WANT', 'NOTHING', 'NEVER'],
      description: 'Head shake co-occurs with negation signs',
    },
    {
      pattern: 'Topic Marking',
      nmsTypes: ['raised_eyebrows', 'head_tilt_left', 'chin_up'],
      frequency: 145,
      examples: ['THAT BOOK, IX READ', 'YESTERDAY, IX GO STORE'],
      description: 'Raised eyebrows mark topicalized elements',
    },
    {
      pattern: 'Conditional',
      nmsTypes: ['raised_eyebrows', 'head_tilt_right', 'lean_forward'],
      frequency: 98,
      examples: ['IF RAIN, IX STAY HOME', 'SUPPOSE WIN'],
      description: 'Raised brows and head tilt mark conditional clauses',
    },
    {
      pattern: 'Relative Clause',
      nmsTypes: ['squint', 'head_forward', 'raised_eyebrows'],
      frequency: 76,
      examples: ['PERSON WHO TEACH', 'BOOK IX READ YESTERDAY'],
      description: 'Squinting and forward lean mark relative clauses',
    },
  ]

  return {
    inventory,
    cooccurrences,
    scopeAnalysis,
    timingAnalysis,
    patterns,
    totalNMS: totalFreq,
    uniqueNMS: inventory.length,
    tiers: Object.keys(nmsCategories),
  }
}

// ============================================================================
// Colors
// ============================================================================

const TIER_COLORS: Record<string, string> = {
  'Facial Expressions': '#3b82f6',
  'Head Movements': '#10b981',
  'Body Movements': '#f59e0b',
  'Eye Gaze': '#8b5cf6',
}

// ============================================================================
// Main Component
// ============================================================================

export function NonManualAnalysis() {
  const [searchParams] = useSearchParams()
  const [selectedDataset, setSelectedDataset] = useState<string | null>(
    searchParams.get('dataset')
  )
  const [selectedTier, setSelectedTier] = useState<string | null>(null)
  const [searchNMS, setSearchNMS] = useState('')

  // Fetch available datasets
  const { data: datasets, isLoading: isLoadingDatasets } = useQuery({
    queryKey: ['datasets-list'],
    queryFn: api.listDatasets,
  })

  // Fetch vocabulary for context
  const { data: vocabulary, isLoading: isLoadingVocab } = useQuery({
    queryKey: ['dataset-vocabulary', selectedDataset, 500],
    queryFn: () => api.getDatasetVocabulary(selectedDataset!, 500),
    enabled: !!selectedDataset,
  })

  // Generate mock NMS data based on vocabulary
  const nmsData = useMemo(() => {
    if (!selectedDataset) return null
    return generateMockNMSData(vocabulary?.frequencies)
  }, [selectedDataset, vocabulary?.frequencies])

  // Filter inventory
  const filteredInventory = useMemo(() => {
    if (!nmsData) return []
    let items = nmsData.inventory

    if (selectedTier) {
      items = items.filter(i => i.tier === selectedTier)
    }

    if (searchNMS) {
      items = items.filter(i =>
        i.nms.toLowerCase().includes(searchNMS.toLowerCase())
      )
    }

    return items
  }, [nmsData, selectedTier, searchNMS])

  // Prepare co-occurrence matrix data
  const cooccurrenceMatrix = useMemo(() => {
    if (!nmsData) return null

    const signs = [...new Set(nmsData.cooccurrences.map(c => c.sign))].slice(0, 15)
    const nmsTypes = [...new Set(nmsData.cooccurrences.map(c => c.nms))].slice(0, 10)

    const matrix = signs.map(sign => {
      const row: Record<string, number | string> = { sign }
      nmsTypes.forEach(nms => {
        const item = nmsData.cooccurrences.find(c => c.sign === sign && c.nms === nms)
        row[nms] = item?.count || 0
      })
      return row
    })

    return { matrix, signs, nmsTypes }
  }, [nmsData])

  // Prepare pie chart data by tier
  const tierDistribution = useMemo(() => {
    if (!nmsData) return []

    const tierCounts: Record<string, number> = {}
    nmsData.inventory.forEach(item => {
      tierCounts[item.tier] = (tierCounts[item.tier] || 0) + item.frequency
    })

    return Object.entries(tierCounts).map(([tier, count]) => ({
      name: tier,
      value: count,
      color: TIER_COLORS[tier] || '#888',
    }))
  }, [nmsData])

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
          <Eye className="w-8 h-8 text-cyan-500" />
          Non-Manual Signal Analysis
        </h1>
        <p className="text-muted-foreground mt-2">
          Analyze facial expressions, head movements, and other non-manual markers
        </p>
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
        ) : nmsData ? (
          <div className="space-y-6">
            {/* Summary Stats */}
            <div className="grid grid-cols-2 md:grid-cols-4 gap-4">
              <Card>
                <CardContent className="pt-4">
                  <p className="text-2xl font-bold">{nmsData.totalNMS.toLocaleString()}</p>
                  <p className="text-xs text-muted-foreground">Total NMS Occurrences</p>
                </CardContent>
              </Card>
              <Card>
                <CardContent className="pt-4">
                  <p className="text-2xl font-bold">{nmsData.uniqueNMS}</p>
                  <p className="text-xs text-muted-foreground">Unique NMS Types</p>
                </CardContent>
              </Card>
              <Card>
                <CardContent className="pt-4">
                  <p className="text-2xl font-bold">{nmsData.tiers.length}</p>
                  <p className="text-xs text-muted-foreground">NMS Categories</p>
                </CardContent>
              </Card>
              <Card>
                <CardContent className="pt-4">
                  <p className="text-2xl font-bold">{nmsData.patterns.length}</p>
                  <p className="text-xs text-muted-foreground">Grammatical Patterns</p>
                </CardContent>
              </Card>
            </div>

            <Tabs defaultValue="inventory">
              <TabsList>
                <TabsTrigger value="inventory">
                  <Layers className="w-4 h-4 mr-2" />
                  Inventory
                </TabsTrigger>
                <TabsTrigger value="cooccurrence">
                  <Network className="w-4 h-4 mr-2" />
                  Co-occurrence
                </TabsTrigger>
                <TabsTrigger value="scope">
                  <GitMerge className="w-4 h-4 mr-2" />
                  Scope Analysis
                </TabsTrigger>
                <TabsTrigger value="timing">
                  <Timer className="w-4 h-4 mr-2" />
                  Timing
                </TabsTrigger>
                <TabsTrigger value="patterns">
                  <BarChart3 className="w-4 h-4 mr-2" />
                  Grammatical Patterns
                </TabsTrigger>
              </TabsList>

              <TabsContent value="inventory" className="mt-4">
                <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
                  {/* NMS List */}
                  <div className="lg:col-span-2">
                    <Card>
                      <CardHeader>
                        <div className="flex items-center justify-between">
                          <div>
                            <CardTitle>NMS Inventory</CardTitle>
                            <CardDescription>
                              All non-manual signals with frequencies
                            </CardDescription>
                          </div>
                          <div className="flex gap-2">
                            <Input
                              placeholder="Search NMS..."
                              value={searchNMS}
                              onChange={(e) => setSearchNMS(e.target.value)}
                              className="w-40"
                            />
                          </div>
                        </div>
                        {/* Tier filter */}
                        <div className="flex flex-wrap gap-2 mt-4">
                          <Button
                            size="sm"
                            variant={selectedTier === null ? 'default' : 'outline'}
                            onClick={() => setSelectedTier(null)}
                          >
                            All
                          </Button>
                          {nmsData.tiers.map(tier => (
                            <Button
                              key={tier}
                              size="sm"
                              variant={selectedTier === tier ? 'default' : 'outline'}
                              onClick={() => setSelectedTier(tier)}
                              style={{
                                borderColor: selectedTier === tier ? TIER_COLORS[tier] : undefined,
                              }}
                            >
                              {tier}
                            </Button>
                          ))}
                        </div>
                      </CardHeader>
                      <CardContent>
                        <div className="max-h-[500px] overflow-auto">
                          <table className="w-full text-sm">
                            <thead className="bg-muted/50 sticky top-0">
                              <tr>
                                <th className="text-left py-2 px-3">NMS</th>
                                <th className="text-left py-2 px-3">Tier</th>
                                <th className="text-right py-2 px-3">Frequency</th>
                                <th className="text-right py-2 px-3">%</th>
                                <th className="text-right py-2 px-3">Avg Duration</th>
                              </tr>
                            </thead>
                            <tbody>
                              {filteredInventory.map((item, i) => (
                                <tr key={i} className="border-t hover:bg-muted/30">
                                  <td className="py-2 px-3 font-mono">{item.nms}</td>
                                  <td className="py-2 px-3">
                                    <span
                                      className="px-2 py-0.5 rounded text-xs"
                                      style={{
                                        backgroundColor: `${TIER_COLORS[item.tier]}20`,
                                        color: TIER_COLORS[item.tier],
                                      }}
                                    >
                                      {item.tier}
                                    </span>
                                  </td>
                                  <td className="py-2 px-3 text-right font-mono">
                                    {item.frequency.toLocaleString()}
                                  </td>
                                  <td className="py-2 px-3 text-right font-mono text-muted-foreground">
                                    {item.percentage.toFixed(1)}%
                                  </td>
                                  <td className="py-2 px-3 text-right font-mono">
                                    {(item.meanDuration * 1000).toFixed(0)}ms
                                  </td>
                                </tr>
                              ))}
                            </tbody>
                          </table>
                        </div>
                      </CardContent>
                    </Card>
                  </div>

                  {/* Tier Distribution */}
                  <div>
                    <Card>
                      <CardHeader>
                        <CardTitle>Distribution by Category</CardTitle>
                      </CardHeader>
                      <CardContent>
                        <ResponsiveContainer width="100%" height={300}>
                          <PieChart>
                            <Pie
                              data={tierDistribution}
                              cx="50%"
                              cy="50%"
                              innerRadius={60}
                              outerRadius={100}
                              paddingAngle={2}
                              dataKey="value"
                              label={({ percent }) =>
                                `${(percent * 100).toFixed(0)}%`
                              }
                            >
                              {tierDistribution.map((entry, index) => (
                                <Cell key={`cell-${index}`} fill={entry.color} />
                              ))}
                            </Pie>
                            <Tooltip />
                            <Legend />
                          </PieChart>
                        </ResponsiveContainer>
                      </CardContent>
                    </Card>
                  </div>
                </div>
              </TabsContent>

              <TabsContent value="cooccurrence" className="mt-4">
                <Card>
                  <CardHeader>
                    <CardTitle>Co-occurrence Visualization</CardTitle>
                    <CardDescription>
                      Which NMS markers appear with which manual signs
                    </CardDescription>
                  </CardHeader>
                  <CardContent>
                    {cooccurrenceMatrix && (
                      <div className="overflow-x-auto">
                        <div className="inline-block min-w-max">
                          {/* Header */}
                          <div className="flex">
                            <div className="w-28" />
                            {cooccurrenceMatrix.nmsTypes.map(nms => (
                              <div
                                key={nms}
                                className="w-16 h-20 flex items-end justify-center"
                                title={nms}
                              >
                                <span className="text-[10px] font-mono transform -rotate-45 origin-bottom-left whitespace-nowrap">
                                  {nms.replace('_', ' ')}
                                </span>
                              </div>
                            ))}
                          </div>

                          {/* Rows */}
                          {cooccurrenceMatrix.matrix.map((row, i) => {
                            const maxCount = Math.max(
                              ...cooccurrenceMatrix.nmsTypes.map(nms =>
                                typeof row[nms] === 'number' ? row[nms] as number : 0
                              )
                            )
                            return (
                              <div key={i} className="flex">
                                <div className="w-28 text-xs font-mono flex items-center justify-end pr-2 truncate">
                                  {row.sign}
                                </div>
                                {cooccurrenceMatrix.nmsTypes.map(nms => {
                                  const count = typeof row[nms] === 'number' ? row[nms] as number : 0
                                  const intensity = count > 0 ? Math.min(count / (maxCount * 0.5), 1) : 0
                                  return (
                                    <div
                                      key={nms}
                                      className={`w-16 h-8 flex items-center justify-center text-[10px] font-mono border border-background/50 ${
                                        intensity > 0.7
                                          ? 'bg-cyan-500 text-white'
                                          : intensity > 0.4
                                          ? 'bg-cyan-400'
                                          : intensity > 0
                                          ? 'bg-cyan-200'
                                          : 'bg-muted/30'
                                      }`}
                                      title={`${row.sign} + ${nms}: ${count}`}
                                    >
                                      {count > 0 ? count : ''}
                                    </div>
                                  )
                                })}
                              </div>
                            )
                          })}
                        </div>
                      </div>
                    )}
                  </CardContent>
                </Card>
              </TabsContent>

              <TabsContent value="scope" className="mt-4">
                <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
                  <Card>
                    <CardHeader>
                      <CardTitle>Scope Distribution</CardTitle>
                      <CardDescription>
                        How many signs does each NMS type span on average?
                      </CardDescription>
                    </CardHeader>
                    <CardContent>
                      <ResponsiveContainer width="100%" height={400}>
                        <BarChart
                          data={nmsData.scopeAnalysis}
                          layout="vertical"
                        >
                          <CartesianGrid strokeDasharray="3 3" />
                          <XAxis type="number" domain={[0, 'auto']} />
                          <YAxis
                            dataKey="nms"
                            type="category"
                            width={120}
                            tick={{ fontSize: 11 }}
                          />
                          <Tooltip
                            content={({ active, payload }) => {
                              if (active && payload && payload.length) {
                                const data = payload[0].payload as ScopeAnalysis
                                return (
                                  <div className="bg-background border rounded p-2 text-sm">
                                    <p className="font-medium">{data.nms}</p>
                                    <p>Mean scope: {data.meanScope.toFixed(2)} signs</p>
                                    <p>Range: {data.minScope} - {data.maxScope} signs</p>
                                  </div>
                                )
                              }
                              return null
                            }}
                          />
                          <Bar dataKey="meanScope" fill="#14b8a6" radius={[0, 4, 4, 0]} />
                        </BarChart>
                      </ResponsiveContainer>
                    </CardContent>
                  </Card>

                  <Card>
                    <CardHeader>
                      <CardTitle>Scope Interpretation</CardTitle>
                      <CardDescription>
                        Understanding NMS scope in sign language
                      </CardDescription>
                    </CardHeader>
                    <CardContent className="space-y-4">
                      <div className="p-4 bg-muted/50 rounded-lg">
                        <h4 className="font-medium mb-2 flex items-center gap-2">
                          <Info className="w-4 h-4 text-cyan-500" />
                          What is scope?
                        </h4>
                        <p className="text-sm text-muted-foreground">
                          Scope refers to how many manual signs an NMS marker extends over.
                          Some NMS have local scope (single sign), while others have
                          phrasal or sentential scope.
                        </p>
                      </div>

                      <div className="space-y-2">
                        <h4 className="font-medium">Typical Scope Patterns:</h4>
                        <ul className="text-sm text-muted-foreground space-y-1">
                          <li className="flex items-center gap-2">
                            <span className="w-2 h-2 bg-cyan-500 rounded-full" />
                            <strong>1 sign:</strong> Local markers (e.g., emphasis)
                          </li>
                          <li className="flex items-center gap-2">
                            <span className="w-2 h-2 bg-cyan-400 rounded-full" />
                            <strong>2-3 signs:</strong> Phrase-level markers
                          </li>
                          <li className="flex items-center gap-2">
                            <span className="w-2 h-2 bg-cyan-300 rounded-full" />
                            <strong>4+ signs:</strong> Clause/sentence markers
                          </li>
                        </ul>
                      </div>
                    </CardContent>
                  </Card>
                </div>
              </TabsContent>

              <TabsContent value="timing" className="mt-4">
                <Card>
                  <CardHeader>
                    <CardTitle>NMS Timing Relative to Manual Signs</CardTitle>
                    <CardDescription>
                      When do non-manual signals start relative to the manual sign onset?
                      Negative values = NMS starts before the sign
                    </CardDescription>
                  </CardHeader>
                  <CardContent>
                    <ResponsiveContainer width="100%" height={400}>
                      <BarChart data={nmsData.timingAnalysis}>
                        <CartesianGrid strokeDasharray="3 3" />
                        <XAxis dataKey="nms" tick={{ fontSize: 10 }} interval={0} height={80} />
                        <YAxis
                          label={{
                            value: 'Onset (seconds)',
                            angle: -90,
                            position: 'insideLeft',
                          }}
                          domain={[-0.3, 0.3]}
                        />
                        <Tooltip
                          content={({ active, payload }) => {
                            if (active && payload && payload.length) {
                              const data = payload[0].payload as TimingAnalysis
                              return (
                                <div className="bg-background border rounded p-2 text-sm">
                                  <p className="font-medium">{data.nms}</p>
                                  <p>Mean onset: {(data.meanOnset * 1000).toFixed(0)}ms</p>
                                  <p className="text-muted-foreground text-xs">
                                    {data.meanOnset < 0
                                      ? 'Typically anticipates manual sign'
                                      : 'Typically follows manual sign onset'
                                    }
                                  </p>
                                </div>
                              )
                            }
                            return null
                          }}
                        />
                        <Bar dataKey="meanOnset">
                          {nmsData.timingAnalysis.map((entry, index) => (
                            <Cell
                              key={index}
                              fill={entry.meanOnset < 0 ? '#10b981' : '#f59e0b'}
                            />
                          ))}
                        </Bar>
                      </BarChart>
                    </ResponsiveContainer>

                    <div className="flex justify-center gap-8 mt-4 text-sm">
                      <div className="flex items-center gap-2">
                        <div className="w-4 h-4 bg-green-500 rounded" />
                        <span>Anticipatory (before sign)</span>
                      </div>
                      <div className="flex items-center gap-2">
                        <div className="w-4 h-4 bg-amber-500 rounded" />
                        <span>Delayed (after sign onset)</span>
                      </div>
                    </div>
                  </CardContent>
                </Card>
              </TabsContent>

              <TabsContent value="patterns" className="mt-4">
                <Card>
                  <CardHeader>
                    <CardTitle>Grammatical Patterns</CardTitle>
                    <CardDescription>
                      Detected grammatical constructions marked by NMS combinations
                    </CardDescription>
                  </CardHeader>
                  <CardContent>
                    <div className="space-y-4">
                      {nmsData.patterns.map((pattern, i) => (
                        <div
                          key={i}
                          className="p-4 border rounded-lg hover:bg-muted/30 transition-colors"
                        >
                          <div className="flex items-start justify-between">
                            <div>
                              <h4 className="font-medium text-lg">{pattern.pattern}</h4>
                              <p className="text-sm text-muted-foreground mt-1">
                                {pattern.description}
                              </p>
                            </div>
                            <span className="text-2xl font-bold text-muted-foreground">
                              {pattern.frequency}
                            </span>
                          </div>

                          <div className="flex flex-wrap gap-2 mt-3">
                            {pattern.nmsTypes.map((nms, j) => (
                              <span
                                key={j}
                                className="px-2 py-1 bg-cyan-500/10 text-cyan-600 text-xs rounded font-mono"
                              >
                                {nms}
                              </span>
                            ))}
                          </div>

                          <div className="mt-3 pt-3 border-t">
                            <p className="text-xs text-muted-foreground mb-1">Examples:</p>
                            <div className="flex flex-wrap gap-2">
                              {pattern.examples.map((ex, j) => (
                                <span
                                  key={j}
                                  className="px-2 py-1 bg-muted text-xs rounded font-mono"
                                >
                                  {ex}
                                </span>
                              ))}
                            </div>
                          </div>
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
            <p>Select a dataset above to analyze non-manual signals</p>
          </div>
        </Card>
      )}
    </div>
  )
}

export default NonManualAnalysis
