import { useState, useMemo, useCallback, useEffect } from 'react'
import { useQuery } from '@tanstack/react-query'
import {
  GitCompare,
  X,
  Database,
  Loader2,
  Download,
  FileJson,
  BarChart3,
  Users,
  Clock,
  Hash,
  Languages,
  CheckCircle2,
  Circle,
  AlertCircle,
  Plus,
} from 'lucide-react'
import { Button } from '@/components/ui/Button'
import { Card, CardHeader, CardTitle, CardContent } from '@/components/ui/Card'
import { Tooltip } from '@/components/ui/Tooltip'
import * as api from '@/api'
import type { DatasetInfo, VocabularyStats } from '@/types'
import { cn } from '@/lib/utils'

// ============================================================================
// Types
// ============================================================================

interface DatasetComparisonProps {
  /** Initially selected datasets */
  initialDatasets?: string[]
  /** Whether the modal is open */
  isOpen: boolean
  /** Callback when modal is closed */
  onClose: () => void
  /** Available datasets from the parent */
  availableDatasets?: DatasetDisplayInfo[]
}

interface DatasetDisplayInfo {
  id: string
  name: string
  fullName: string
  language: string
  tasks: string[]
  sampleCount: number
  vocabularySize: number
  duration: number
  signers: number
}

interface ComparisonData {
  datasetId: string
  datasetName: string
  info?: DatasetInfo
  vocabulary?: VocabularyStats
  isLoading: boolean
  error?: string
  sampleCount?: number
}

interface PairwiseOverlap {
  dataset1: string
  dataset2: string
  overlap: number
  overlapGlosses: string[]
  jaccard: number
}

interface UniqueGlosses {
  dataset: string
  unique: string[]
}

interface VocabularyOverlapData {
  pairwiseOverlaps: PairwiseOverlap[]
  commonToAll: string[]
  commonCount: number
  uniqueGlosses: UniqueGlosses[]
}

// ============================================================================
// Main Component
// ============================================================================

export function DatasetComparison({
  initialDatasets = [],
  isOpen,
  onClose,
  availableDatasets = [],
}: DatasetComparisonProps) {
  // Selected datasets for comparison (2-4)
  const [selectedDatasetIds, setSelectedDatasetIds] = useState<string[]>(initialDatasets)
  const [activeTab, setActiveTab] = useState<'stats' | 'vocabulary' | 'overlap'>('stats')

  // Reset selection when modal opens with new initial datasets
  useEffect(() => {
    if (isOpen && initialDatasets.length > 0) {
      setSelectedDatasetIds(initialDatasets)
    }
  }, [isOpen, initialDatasets])

  // Fetch available datasets if not provided
  const { data: apiDatasets, isLoading: datasetsLoading } = useQuery({
    queryKey: ['datasets-list'],
    queryFn: api.listDatasets,
    enabled: availableDatasets.length === 0,
  })

  // Merge available datasets
  const datasets = useMemo(() => {
    if (availableDatasets.length > 0) return availableDatasets
    if (!apiDatasets) return []
    return apiDatasets.map(d => ({
      id: d.name.toLowerCase(),
      name: d.name,
      fullName: d.name,
      language: d.languages[0] || 'Unknown',
      tasks: d.tasks.map(t => t.toLowerCase()),
      sampleCount: d.total_samples,
      vocabularySize: 0,
      duration: 0,
      signers: 0,
    }))
  }, [availableDatasets, apiDatasets])

  // Fetch vocabulary for each selected dataset
  const vocabularyQueries = selectedDatasetIds.map(datasetId => {
    return useQuery({
      queryKey: ['dataset-vocabulary-comparison', datasetId],
      queryFn: () => api.getDatasetVocabulary(datasetId, 1000),
      enabled: isOpen && selectedDatasetIds.includes(datasetId),
      staleTime: 5 * 60 * 1000,
    })
  })

  // Fetch samples count for each selected dataset
  const samplesQueries = selectedDatasetIds.map(datasetId => {
    return useQuery({
      queryKey: ['dataset-samples-comparison', datasetId],
      queryFn: () => api.getDatasetSamples(datasetId, 'all', 1, 0),
      enabled: isOpen && selectedDatasetIds.includes(datasetId),
      staleTime: 5 * 60 * 1000,
    })
  })

  // Combine comparison data
  const comparisonData: ComparisonData[] = useMemo(() => {
    return selectedDatasetIds.map((datasetId, index) => {
      const datasetInfo = datasets.find(d => d.id === datasetId || d.name.toLowerCase() === datasetId)
      const vocabQuery = vocabularyQueries[index]
      const samplesQuery = samplesQueries[index]

      return {
        datasetId,
        datasetName: datasetInfo?.name || datasetId.toUpperCase(),
        vocabulary: vocabQuery?.data,
        isLoading: vocabQuery?.isLoading || samplesQuery?.isLoading || false,
        error: vocabQuery?.error?.message || samplesQuery?.error?.message,
        sampleCount: samplesQuery?.data?.total,
      }
    })
  }, [selectedDatasetIds, datasets, vocabularyQueries, samplesQueries])

  // Toggle dataset selection
  const toggleDataset = useCallback((datasetId: string) => {
    setSelectedDatasetIds(prev => {
      if (prev.includes(datasetId)) {
        return prev.filter(id => id !== datasetId)
      }
      if (prev.length >= 4) {
        return prev // Max 4 datasets
      }
      return [...prev, datasetId]
    })
  }, [])

  // Calculate vocabulary overlap
  const vocabularyOverlap = useMemo((): VocabularyOverlapData | null => {
    if (comparisonData.length < 2) return null

    const vocabularies = comparisonData
      .filter(d => d.vocabulary?.frequencies)
      .map(d => ({
        id: d.datasetId,
        name: d.datasetName,
        glosses: new Set(Object.keys(d.vocabulary!.frequencies)),
      }))

    if (vocabularies.length < 2) return null

    // Calculate pairwise overlaps
    const pairwiseOverlaps: PairwiseOverlap[] = []

    for (let i = 0; i < vocabularies.length; i++) {
      for (let j = i + 1; j < vocabularies.length; j++) {
        const set1 = vocabularies[i].glosses
        const set2 = vocabularies[j].glosses
        const intersection = new Set([...set1].filter(x => set2.has(x)))
        const union = new Set([...set1, ...set2])

        pairwiseOverlaps.push({
          dataset1: vocabularies[i].name,
          dataset2: vocabularies[j].name,
          overlap: intersection.size,
          overlapGlosses: [...intersection].slice(0, 50),
          jaccard: intersection.size / union.size,
        })
      }
    }

    // Calculate common to all
    const allGlosses = vocabularies.map(v => v.glosses)
    const commonToAll = allGlosses.reduce((acc, set) =>
      new Set([...acc].filter(x => set.has(x)))
    )

    // Calculate unique to each
    const uniqueGlosses: UniqueGlosses[] = vocabularies.map(v => {
      const others = vocabularies.filter(other => other.id !== v.id)
      const otherGlosses = new Set(others.flatMap(o => [...o.glosses]))
      return {
        dataset: v.name,
        unique: [...v.glosses].filter(g => !otherGlosses.has(g)),
      }
    })

    return {
      pairwiseOverlaps,
      commonToAll: [...commonToAll].slice(0, 50),
      commonCount: commonToAll.size,
      uniqueGlosses,
    }
  }, [comparisonData])

  // Export comparison as CSV
  const exportToCSV = useCallback(() => {
    if (comparisonData.length === 0) return

    // Stats CSV
    const statsRows = [
      ['Metric', ...comparisonData.map(d => d.datasetName)],
      ['Vocabulary Size', ...comparisonData.map(d => d.vocabulary?.vocabulary_size || '-')],
      ['Total Tokens', ...comparisonData.map(d => d.vocabulary?.total_tokens || '-')],
    ]

    // Vocabulary overlap CSV
    const overlapRows: string[][] = []
    if (vocabularyOverlap) {
      overlapRows.push([])
      overlapRows.push(['Vocabulary Overlap'])
      overlapRows.push(['Common to All', vocabularyOverlap.commonCount.toString()])
      vocabularyOverlap.pairwiseOverlaps.forEach(p => {
        overlapRows.push([`${p.dataset1} - ${p.dataset2}`, p.overlap.toString(), `Jaccard: ${(p.jaccard * 100).toFixed(1)}%`])
      })
    }

    const csvContent = [...statsRows, ...overlapRows]
      .map(row => row.join(','))
      .join('\n')

    const blob = new Blob([csvContent], { type: 'text/csv' })
    const url = URL.createObjectURL(blob)
    const a = document.createElement('a')
    a.href = url
    a.download = `dataset_comparison_${selectedDatasetIds.join('_')}.csv`
    a.click()
    URL.revokeObjectURL(url)
  }, [comparisonData, vocabularyOverlap, selectedDatasetIds])

  // Export comparison as JSON
  const exportToJSON = useCallback(() => {
    if (comparisonData.length === 0) return

    const exportData = {
      datasets: comparisonData.map(d => ({
        id: d.datasetId,
        name: d.datasetName,
        vocabulary_size: d.vocabulary?.vocabulary_size,
        total_tokens: d.vocabulary?.total_tokens,
        top_glosses: d.vocabulary?.frequencies
          ? Object.entries(d.vocabulary.frequencies).slice(0, 100)
          : [],
      })),
      overlap: vocabularyOverlap,
      exported_at: new Date().toISOString(),
    }

    const blob = new Blob([JSON.stringify(exportData, null, 2)], { type: 'application/json' })
    const url = URL.createObjectURL(blob)
    const a = document.createElement('a')
    a.href = url
    a.download = `dataset_comparison_${selectedDatasetIds.join('_')}.json`
    a.click()
    URL.revokeObjectURL(url)
  }, [comparisonData, vocabularyOverlap, selectedDatasetIds])

  if (!isOpen) return null

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center">
      {/* Backdrop */}
      <div
        className="absolute inset-0 bg-black/50 backdrop-blur-sm"
        onClick={onClose}
      />

      {/* Modal */}
      <div className="relative w-full max-w-6xl max-h-[90vh] bg-background border shadow-2xl flex flex-col overflow-hidden m-4">
        {/* Header */}
        <div className="flex-shrink-0 border-b px-4 py-3 flex items-center justify-between bg-muted/30">
          <div className="flex items-center gap-3">
            <GitCompare className="w-5 h-5 text-primary" />
            <h2 className="text-lg font-semibold font-mono">Dataset Comparison</h2>
            <span className="text-xs text-muted-foreground">
              {selectedDatasetIds.length}/4 selected
            </span>
          </div>
          <div className="flex items-center gap-2">
            <Button
              variant="outline"
              size="sm"
              onClick={exportToCSV}
              disabled={comparisonData.length === 0}
              className="rounded-none"
            >
              <Download className="w-4 h-4 mr-1" />
              CSV
            </Button>
            <Button
              variant="outline"
              size="sm"
              onClick={exportToJSON}
              disabled={comparisonData.length === 0}
              className="rounded-none"
            >
              <FileJson className="w-4 h-4 mr-1" />
              JSON
            </Button>
            <Button
              variant="ghost"
              size="sm"
              onClick={onClose}
              className="rounded-none"
            >
              <X className="w-4 h-4" />
            </Button>
          </div>
        </div>

        {/* Content */}
        <div className="flex-1 flex overflow-hidden">
          {/* Dataset Selector Sidebar */}
          <div className="w-64 border-r flex flex-col overflow-hidden">
            <div className="flex-shrink-0 p-3 border-b bg-muted/20">
              <div className="text-xs font-semibold text-muted-foreground uppercase tracking-wider">
                Select Datasets (2-4)
              </div>
            </div>
            <div className="flex-1 overflow-auto p-2 space-y-1">
              {datasetsLoading ? (
                <div className="flex items-center justify-center p-4">
                  <Loader2 className="w-5 h-5 animate-spin" />
                </div>
              ) : (
                datasets.map(dataset => {
                  const isSelected = selectedDatasetIds.includes(dataset.id)
                  const canSelect = isSelected || selectedDatasetIds.length < 4

                  return (
                    <button
                      key={dataset.id}
                      onClick={() => canSelect && toggleDataset(dataset.id)}
                      disabled={!canSelect}
                      className={cn(
                        'w-full p-2 text-left border transition-colors flex items-start gap-2',
                        isSelected
                          ? 'bg-primary/10 border-primary'
                          : canSelect
                            ? 'bg-background hover:bg-muted border-border'
                            : 'bg-muted/30 border-border opacity-50 cursor-not-allowed'
                      )}
                    >
                      <div className="flex-shrink-0 mt-0.5">
                        {isSelected ? (
                          <CheckCircle2 className="w-4 h-4 text-primary" />
                        ) : (
                          <Circle className="w-4 h-4 text-muted-foreground" />
                        )}
                      </div>
                      <div className="flex-1 min-w-0">
                        <div className="flex items-center gap-1">
                          <span className="font-semibold text-sm">{dataset.name}</span>
                          <span className="text-[10px] px-1 py-0.5 bg-primary/10 text-primary rounded">
                            {dataset.language}
                          </span>
                        </div>
                        <div className="text-xs text-muted-foreground mt-0.5">
                          {dataset.sampleCount.toLocaleString()} samples
                        </div>
                      </div>
                    </button>
                  )
                })
              )}
            </div>
          </div>

          {/* Main Comparison Area */}
          <div className="flex-1 flex flex-col overflow-hidden">
            {/* Tabs */}
            <div className="flex-shrink-0 border-b bg-muted/20">
              <div className="flex">
                {(['stats', 'vocabulary', 'overlap'] as const).map(tab => (
                  <button
                    key={tab}
                    onClick={() => setActiveTab(tab)}
                    className={cn(
                      'px-4 py-2 text-sm font-medium border-b-2 transition-colors capitalize',
                      activeTab === tab
                        ? 'border-primary text-foreground'
                        : 'border-transparent text-muted-foreground hover:text-foreground'
                    )}
                  >
                    {tab === 'stats' && <BarChart3 className="w-4 h-4 inline mr-2" />}
                    {tab === 'vocabulary' && <Languages className="w-4 h-4 inline mr-2" />}
                    {tab === 'overlap' && <GitCompare className="w-4 h-4 inline mr-2" />}
                    {tab}
                  </button>
                ))}
              </div>
            </div>

            {/* Tab Content */}
            <div className="flex-1 overflow-auto p-4">
              {selectedDatasetIds.length < 2 ? (
                <div className="h-full flex items-center justify-center text-muted-foreground">
                  <div className="text-center">
                    <Database className="w-12 h-12 mx-auto mb-4 opacity-50" />
                    <p className="font-medium">Select at least 2 datasets</p>
                    <p className="text-sm mt-1">Choose datasets from the sidebar to compare</p>
                  </div>
                </div>
              ) : activeTab === 'stats' ? (
                <StatsComparison
                  comparisonData={comparisonData}
                  datasets={datasets}
                />
              ) : activeTab === 'vocabulary' ? (
                <VocabularyComparison comparisonData={comparisonData} />
              ) : (
                <OverlapComparison
                  comparisonData={comparisonData}
                  overlap={vocabularyOverlap}
                />
              )}
            </div>
          </div>
        </div>
      </div>
    </div>
  )
}

// ============================================================================
// Stats Comparison Tab
// ============================================================================

function StatsComparison({
  comparisonData,
  datasets,
}: {
  comparisonData: ComparisonData[]
  datasets: DatasetDisplayInfo[]
}) {
  // Get dataset info for additional stats
  const datasetInfoMap = useMemo(() => {
    const map: Record<string, DatasetDisplayInfo | undefined> = {}
    comparisonData.forEach(d => {
      map[d.datasetId] = datasets.find(ds => ds.id === d.datasetId || ds.name.toLowerCase() === d.datasetId)
    })
    return map
  }, [comparisonData, datasets])

  const metrics = [
    { key: 'samples', label: 'Total Samples', icon: Hash, getValue: (d: ComparisonData) => {
      const info = datasetInfoMap[d.datasetId]
      return info?.sampleCount || '-'
    }},
    { key: 'vocabulary', label: 'Vocabulary Size', icon: Languages, getValue: (d: ComparisonData) => d.vocabulary?.vocabulary_size || '-' },
    { key: 'tokens', label: 'Total Tokens', icon: BarChart3, getValue: (d: ComparisonData) => d.vocabulary?.total_tokens || '-' },
    { key: 'duration', label: 'Duration (hours)', icon: Clock, getValue: (d: ComparisonData) => {
      const info = datasetInfoMap[d.datasetId]
      return info?.duration ? `${info.duration}h` : '-'
    }},
    { key: 'signers', label: 'Number of Signers', icon: Users, getValue: (d: ComparisonData) => {
      const info = datasetInfoMap[d.datasetId]
      return info?.signers || '-'
    }},
    { key: 'ttr', label: 'Type-Token Ratio', icon: BarChart3, getValue: (d: ComparisonData) => {
      if (d.vocabulary?.vocabulary_size && d.vocabulary?.total_tokens) {
        return (d.vocabulary.vocabulary_size / d.vocabulary.total_tokens).toFixed(4)
      }
      return '-'
    }},
    { key: 'language', label: 'Language', icon: Languages, getValue: (d: ComparisonData) => {
      const info = datasetInfoMap[d.datasetId]
      return info?.language || '-'
    }},
    { key: 'tasks', label: 'Task Types', icon: Database, getValue: (d: ComparisonData) => {
      const info = datasetInfoMap[d.datasetId]
      return info?.tasks?.join(', ') || '-'
    }},
  ]

  return (
    <div className="space-y-4">
      {/* Side-by-side comparison table */}
      <div className="border overflow-hidden">
        <div className="overflow-x-auto">
          <table className="w-full text-sm">
            <thead className="bg-muted/50">
              <tr>
                <th className="text-left px-4 py-3 font-semibold border-r w-48">Metric</th>
                {comparisonData.map(d => (
                  <th key={d.datasetId} className="text-center px-4 py-3 font-semibold min-w-[150px]">
                    <div className="flex items-center justify-center gap-2">
                      <Database className="w-4 h-4 text-primary" />
                      {d.datasetName}
                      {d.isLoading && <Loader2 className="w-3 h-3 animate-spin" />}
                    </div>
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {metrics.map((metric, idx) => {
                const Icon = metric.icon
                const values = comparisonData.map(d => metric.getValue(d))
                const numericValues = values
                  .map(v => typeof v === 'number' ? v : parseFloat(String(v)))
                  .filter(v => !isNaN(v))
                const maxValue = Math.max(...numericValues)
                const minValue = Math.min(...numericValues)

                return (
                  <tr key={metric.key} className={cn('border-t', idx % 2 === 0 && 'bg-muted/20')}>
                    <td className="px-4 py-2 border-r">
                      <div className="flex items-center gap-2">
                        <Icon className="w-4 h-4 text-muted-foreground" />
                        <span className="font-medium">{metric.label}</span>
                      </div>
                    </td>
                    {comparisonData.map((d, i) => {
                      const value = values[i]
                      const numValue = typeof value === 'number' ? value : parseFloat(String(value))
                      const isMax = !isNaN(numValue) && numValue === maxValue && numericValues.length > 1
                      const isMin = !isNaN(numValue) && numValue === minValue && numericValues.length > 1 && maxValue !== minValue

                      return (
                        <td key={d.datasetId} className="text-center px-4 py-2 font-mono">
                          {d.isLoading ? (
                            <Loader2 className="w-4 h-4 animate-spin mx-auto" />
                          ) : d.error ? (
                            <Tooltip content={d.error}>
                              <AlertCircle className="w-4 h-4 text-destructive mx-auto" />
                            </Tooltip>
                          ) : (
                            <span className={cn(
                              isMax && 'text-green-600 font-bold',
                              isMin && 'text-orange-500'
                            )}>
                              {typeof value === 'number' ? value.toLocaleString() : value}
                              {isMax && <span className="text-[10px] ml-1">(max)</span>}
                              {isMin && <span className="text-[10px] ml-1">(min)</span>}
                            </span>
                          )}
                        </td>
                      )
                    })}
                  </tr>
                )
              })}
            </tbody>
          </table>
        </div>
      </div>

      {/* Visual comparison bars */}
      <Card>
        <CardHeader bordered compact>
          <CardTitle className="text-sm">Vocabulary Size Comparison</CardTitle>
        </CardHeader>
        <CardContent compact className="pt-3">
          {comparisonData.map(d => {
            const maxVocab = Math.max(...comparisonData.map(c => c.vocabulary?.vocabulary_size || 0))
            const vocabSize = d.vocabulary?.vocabulary_size || 0
            const percentage = maxVocab > 0 ? (vocabSize / maxVocab) * 100 : 0

            return (
              <div key={d.datasetId} className="mb-3 last:mb-0">
                <div className="flex items-center justify-between text-sm mb-1">
                  <span className="font-medium">{d.datasetName}</span>
                  <span className="font-mono text-muted-foreground">
                    {vocabSize.toLocaleString()}
                  </span>
                </div>
                <div className="h-4 bg-muted rounded overflow-hidden">
                  <div
                    className="h-full bg-primary transition-all duration-500"
                    style={{ width: `${percentage}%` }}
                  />
                </div>
              </div>
            )
          })}
        </CardContent>
      </Card>

      {/* Token count comparison */}
      <Card>
        <CardHeader bordered compact>
          <CardTitle className="text-sm">Total Tokens Comparison</CardTitle>
        </CardHeader>
        <CardContent compact className="pt-3">
          {comparisonData.map(d => {
            const maxTokens = Math.max(...comparisonData.map(c => c.vocabulary?.total_tokens || 0))
            const tokens = d.vocabulary?.total_tokens || 0
            const percentage = maxTokens > 0 ? (tokens / maxTokens) * 100 : 0

            return (
              <div key={d.datasetId} className="mb-3 last:mb-0">
                <div className="flex items-center justify-between text-sm mb-1">
                  <span className="font-medium">{d.datasetName}</span>
                  <span className="font-mono text-muted-foreground">
                    {tokens.toLocaleString()}
                  </span>
                </div>
                <div className="h-4 bg-muted rounded overflow-hidden">
                  <div
                    className="h-full bg-orange-500 transition-all duration-500"
                    style={{ width: `${percentage}%` }}
                  />
                </div>
              </div>
            )
          })}
        </CardContent>
      </Card>
    </div>
  )
}

// ============================================================================
// Vocabulary Comparison Tab
// ============================================================================

function VocabularyComparison({ comparisonData }: { comparisonData: ComparisonData[] }) {
  const [showTopN, setShowTopN] = useState(20)

  // Get top glosses from each dataset
  const topGlossesByDataset = useMemo(() => {
    return comparisonData.map(d => ({
      datasetId: d.datasetId,
      datasetName: d.datasetName,
      glosses: d.vocabulary?.frequencies
        ? Object.entries(d.vocabulary.frequencies).slice(0, showTopN)
        : [],
    }))
  }, [comparisonData, showTopN])

  // Check if gloss appears in other datasets
  const glossPresenceMap = useMemo(() => {
    const map: Record<string, Set<string>> = {}
    comparisonData.forEach(d => {
      if (d.vocabulary?.frequencies) {
        Object.keys(d.vocabulary.frequencies).forEach(gloss => {
          if (!map[gloss]) map[gloss] = new Set()
          map[gloss].add(d.datasetId)
        })
      }
    })
    return map
  }, [comparisonData])

  return (
    <div className="space-y-4">
      {/* Controls */}
      <div className="flex items-center gap-4">
        <label className="text-sm text-muted-foreground">Show top</label>
        <div className="flex gap-1">
          {[10, 20, 50, 100].map(n => (
            <button
              key={n}
              onClick={() => setShowTopN(n)}
              className={cn(
                'px-2 py-1 text-xs font-mono border',
                showTopN === n
                  ? 'bg-primary text-primary-foreground border-primary'
                  : 'bg-background hover:bg-muted border-border'
              )}
            >
              {n}
            </button>
          ))}
        </div>
        <span className="text-sm text-muted-foreground">glosses per dataset</span>
      </div>

      {/* Side-by-side frequency tables */}
      <div className="grid gap-4" style={{ gridTemplateColumns: `repeat(${Math.min(comparisonData.length, 4)}, 1fr)` }}>
        {topGlossesByDataset.map(({ datasetId, datasetName, glosses }) => (
          <Card key={datasetId}>
            <CardHeader bordered compact>
              <CardTitle className="text-sm flex items-center gap-2">
                <Database className="w-4 h-4 text-primary" />
                {datasetName}
              </CardTitle>
            </CardHeader>
            <CardContent noPadding>
              <div className="max-h-[400px] overflow-auto">
                <table className="w-full text-sm">
                  <thead className="bg-muted/30 sticky top-0">
                    <tr>
                      <th className="text-left px-2 py-1.5 text-xs font-medium">#</th>
                      <th className="text-left px-2 py-1.5 text-xs font-medium">Gloss</th>
                      <th className="text-right px-2 py-1.5 text-xs font-medium">Freq</th>
                      <th className="text-center px-2 py-1.5 text-xs font-medium" title="Shared">S</th>
                    </tr>
                  </thead>
                  <tbody>
                    {glosses.map(([gloss, freq], i) => {
                      const presence = glossPresenceMap[gloss]
                      const isShared = presence && presence.size > 1
                      const isInAll = presence && presence.size === comparisonData.length

                      return (
                        <tr key={gloss} className="border-t hover:bg-muted/20">
                          <td className="px-2 py-1 text-xs text-muted-foreground font-mono">{i + 1}</td>
                          <td className="px-2 py-1 font-mono text-xs truncate max-w-[100px]" title={gloss}>
                            {gloss}
                          </td>
                          <td className="px-2 py-1 text-right font-mono text-xs">{(freq as number).toLocaleString()}</td>
                          <td className="px-2 py-1 text-center">
                            {isInAll ? (
                              <Tooltip content="In all datasets">
                                <CheckCircle2 className="w-3 h-3 text-green-500 mx-auto" />
                              </Tooltip>
                            ) : isShared ? (
                              <Tooltip content={`In ${presence.size} datasets`}>
                                <Circle className="w-3 h-3 text-orange-500 mx-auto fill-current" />
                              </Tooltip>
                            ) : (
                              <Tooltip content="Unique to this dataset">
                                <Circle className="w-3 h-3 text-muted-foreground mx-auto" />
                              </Tooltip>
                            )}
                          </td>
                        </tr>
                      )
                    })}
                  </tbody>
                </table>
              </div>
            </CardContent>
          </Card>
        ))}
      </div>

      {/* Legend */}
      <div className="flex items-center gap-4 text-xs text-muted-foreground">
        <span className="flex items-center gap-1">
          <CheckCircle2 className="w-3 h-3 text-green-500" />
          In all datasets
        </span>
        <span className="flex items-center gap-1">
          <Circle className="w-3 h-3 text-orange-500 fill-current" />
          Shared (2+ datasets)
        </span>
        <span className="flex items-center gap-1">
          <Circle className="w-3 h-3 text-muted-foreground" />
          Unique
        </span>
      </div>
    </div>
  )
}

// ============================================================================
// Overlap Comparison Tab
// ============================================================================

function OverlapComparison({
  comparisonData,
  overlap
}: {
  comparisonData: ComparisonData[]
  overlap: VocabularyOverlapData | null
}) {
  if (!overlap) {
    const isLoading = comparisonData.some(d => d.isLoading)

    return (
      <div className="h-full flex items-center justify-center text-muted-foreground">
        <div className="text-center">
          {isLoading ? (
            <>
              <Loader2 className="w-8 h-8 animate-spin mx-auto mb-4" />
              <p>Loading vocabulary data...</p>
            </>
          ) : (
            <>
              <AlertCircle className="w-8 h-8 mx-auto mb-4 opacity-50" />
              <p>Vocabulary data not available for comparison</p>
            </>
          )}
        </div>
      </div>
    )
  }

  return (
    <div className="space-y-6">
      {/* Pairwise Overlap Matrix */}
      <Card>
        <CardHeader bordered compact>
          <CardTitle className="text-sm">Pairwise Vocabulary Overlap</CardTitle>
        </CardHeader>
        <CardContent compact className="pt-3">
          <div className="overflow-x-auto">
            <table className="w-full text-sm">
              <thead>
                <tr>
                  <th className="text-left px-3 py-2 font-medium">Dataset Pair</th>
                  <th className="text-right px-3 py-2 font-medium">Overlap</th>
                  <th className="text-right px-3 py-2 font-medium">Jaccard Index</th>
                  <th className="px-3 py-2 font-medium">Visual</th>
                </tr>
              </thead>
              <tbody>
                {overlap.pairwiseOverlaps.map((pair, i) => (
                  <tr key={i} className="border-t hover:bg-muted/20">
                    <td className="px-3 py-2">
                      <span className="font-medium">{pair.dataset1}</span>
                      <span className="text-muted-foreground mx-2">+</span>
                      <span className="font-medium">{pair.dataset2}</span>
                    </td>
                    <td className="px-3 py-2 text-right font-mono">
                      {pair.overlap.toLocaleString()} glosses
                    </td>
                    <td className="px-3 py-2 text-right font-mono">
                      {(pair.jaccard * 100).toFixed(1)}%
                    </td>
                    <td className="px-3 py-2">
                      <div className="w-32 h-3 bg-muted rounded overflow-hidden">
                        <div
                          className="h-full bg-primary"
                          style={{ width: `${pair.jaccard * 100}%` }}
                        />
                      </div>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </CardContent>
      </Card>

      {/* Common Glosses */}
      <Card>
        <CardHeader bordered compact>
          <CardTitle className="text-sm flex items-center justify-between">
            <span>Common to All Datasets ({overlap.commonCount} glosses)</span>
            {overlap.commonCount > 50 && (
              <span className="text-xs text-muted-foreground font-normal">
                Showing first 50
              </span>
            )}
          </CardTitle>
        </CardHeader>
        <CardContent compact className="pt-3">
          {overlap.commonCount > 0 ? (
            <div className="flex flex-wrap gap-1 max-h-32 overflow-auto">
              {overlap.commonToAll.map(gloss => (
                <span
                  key={gloss}
                  className="px-2 py-1 bg-green-500/10 text-green-700 dark:text-green-400 text-xs font-mono rounded"
                >
                  {gloss}
                </span>
              ))}
            </div>
          ) : (
            <p className="text-sm text-muted-foreground">No glosses common to all selected datasets</p>
          )}
        </CardContent>
      </Card>

      {/* Unique Glosses */}
      <Card>
        <CardHeader bordered compact>
          <CardTitle className="text-sm">Unique Glosses per Dataset</CardTitle>
        </CardHeader>
        <CardContent compact className="pt-3 space-y-4">
          {overlap.uniqueGlosses.map(({ dataset, unique }) => (
            <div key={dataset}>
              <div className="flex items-center justify-between mb-2">
                <span className="font-medium text-sm">{dataset}</span>
                <span className="text-xs text-muted-foreground">
                  {unique.length.toLocaleString()} unique glosses
                </span>
              </div>
              {unique.length > 0 ? (
                <div className="flex flex-wrap gap-1 max-h-24 overflow-auto">
                  {unique.slice(0, 30).map(gloss => (
                    <span
                      key={gloss}
                      className="px-1.5 py-0.5 bg-muted text-muted-foreground text-xs font-mono rounded"
                    >
                      {gloss}
                    </span>
                  ))}
                  {unique.length > 30 && (
                    <span className="px-1.5 py-0.5 text-xs text-muted-foreground">
                      +{unique.length - 30} more
                    </span>
                  )}
                </div>
              ) : (
                <p className="text-xs text-muted-foreground">No unique glosses</p>
              )}
            </div>
          ))}
        </CardContent>
      </Card>

      {/* Venn-like Visualization */}
      <Card>
        <CardHeader bordered compact>
          <CardTitle className="text-sm">Vocabulary Distribution</CardTitle>
        </CardHeader>
        <CardContent compact className="pt-3">
          <div className="flex items-center justify-center gap-8 py-4">
            {comparisonData.map(d => {
              const vocabSize = d.vocabulary?.vocabulary_size || 0
              const uniqueCount = overlap.uniqueGlosses.find(u => u.dataset === d.datasetName)?.unique.length || 0
              const sharedCount = vocabSize - uniqueCount

              return (
                <div key={d.datasetId} className="text-center">
                  <div
                    className="mx-auto rounded-full bg-primary/20 border-2 border-primary flex items-center justify-center"
                    style={{
                      width: Math.max(80, Math.min(150, Math.sqrt(vocabSize) * 3)),
                      height: Math.max(80, Math.min(150, Math.sqrt(vocabSize) * 3)),
                    }}
                  >
                    <div className="text-center">
                      <div className="font-bold font-mono text-lg">{vocabSize.toLocaleString()}</div>
                      <div className="text-xs text-muted-foreground">total</div>
                    </div>
                  </div>
                  <div className="mt-2 font-medium text-sm">{d.datasetName}</div>
                  <div className="text-xs text-muted-foreground space-y-0.5">
                    <div className="flex items-center justify-center gap-1">
                      <Plus className="w-3 h-3 text-green-500" />
                      {uniqueCount.toLocaleString()} unique
                    </div>
                    <div className="flex items-center justify-center gap-1">
                      <GitCompare className="w-3 h-3 text-orange-500" />
                      {sharedCount.toLocaleString()} shared
                    </div>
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

export default DatasetComparison
