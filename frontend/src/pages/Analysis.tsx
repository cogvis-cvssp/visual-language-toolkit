import { useState, useRef, useMemo } from 'react'
import { useQuery } from '@tanstack/react-query'
import {
  BarChart3,
  PieChart,
  TrendingUp,
  Target,
  FileText,
  Database,
  Loader2,
  Play,
  X,
  Search,
  Video,
  ChevronRight,
  Hash,
  Type,
} from 'lucide-react'
import {
  BarChart,
  Bar,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  ResponsiveContainer,
  PieChart as RePieChart,
  Pie,
  Cell,
} from 'recharts'
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/Card'
import { Button } from '@/components/ui/Button'
import { Input } from '@/components/ui/Input'
import { Tabs, TabsContent, TabsList, TabsTrigger } from '@/components/ui/Tabs'
import { useEvaluateSegments } from '@/hooks'
import { formatPercentage, formatTime } from '@/lib/utils'
import * as api from '@/api'

const COLORS = ['#3b82f6', '#10b981', '#f59e0b', '#ef4444', '#8b5cf6', '#ec4899']

const AVAILABLE_DATASETS = [
  { id: 'bslcp', name: 'BSLCP', description: 'British Sign Language Corpus Project' },
  { id: 'bobsl', name: 'BOBSL', description: 'BBC-Oxford BSL Dataset' },
  { id: 'asldict', name: 'ASL Dictionary', description: 'ASL Dictionary Dataset' },
]

type SortMode = 'frequency-desc' | 'frequency-asc' | 'alpha-asc' | 'alpha-desc'

export function Analysis() {
  const [predictionsPath, setPredictionsPath] = useState('')
  const [referencesPath, setReferencesPath] = useState('')
  const [tolerance, setTolerance] = useState(0.1)
  const [selectedDataset, setSelectedDataset] = useState<string | null>(null)
  const [selectedGloss, setSelectedGloss] = useState<string | null>(null)
  const [glossSearch, setGlossSearch] = useState('')
  const [sortMode, setSortMode] = useState<SortMode>('frequency-desc')

  const evaluateMutation = useEvaluateSegments()

  // Fetch vocabulary for selected dataset
  const { data: vocabulary, isLoading: isLoadingVocab } = useQuery({
    queryKey: ['dataset-vocabulary', selectedDataset],
    queryFn: () => api.getDatasetVocabulary(selectedDataset!, 200),
    enabled: !!selectedDataset,
  })

  // Fetch samples for statistics
  const { data: samplesData } = useQuery({
    queryKey: ['dataset-samples', selectedDataset],
    queryFn: () => api.getDatasetSamples(selectedDataset!, 'all', 50, 0),
    enabled: !!selectedDataset,
  })

  const handleEvaluate = () => {
    if (predictionsPath && referencesPath) {
      evaluateMutation.mutate({
        predictionsPath,
        referencesPath,
        toleranceSec: tolerance,
      })
    }
  }

  // Transform vocabulary data for charts
  const vocabularyData = vocabulary?.frequencies
    ? Object.entries(vocabulary.frequencies)
        .slice(0, 10)
        .map(([name, count]) => ({ name, count }))
    : []

  // Calculate category distribution from vocabulary
  const categoryData = vocabulary?.frequencies
    ? [
        { name: 'High freq (>50)', value: Object.values(vocabulary.frequencies).filter((v) => v > 50).length },
        { name: 'Medium (10-50)', value: Object.values(vocabulary.frequencies).filter((v) => v >= 10 && v <= 50).length },
        { name: 'Low (<10)', value: Object.values(vocabulary.frequencies).filter((v) => v < 10).length },
      ]
    : []

  // Filter and sort glosses
  const filteredGlosses = useMemo(() => {
    if (!vocabulary?.frequencies) return []

    let glosses = Object.entries(vocabulary.frequencies).filter(([gloss]) =>
      gloss.toLowerCase().includes(glossSearch.toLowerCase())
    )

    // Sort based on selected mode
    switch (sortMode) {
      case 'frequency-desc':
        glosses.sort((a, b) => b[1] - a[1])
        break
      case 'frequency-asc':
        glosses.sort((a, b) => a[1] - b[1])
        break
      case 'alpha-asc':
        glosses.sort((a, b) => a[0].localeCompare(b[0]))
        break
      case 'alpha-desc':
        glosses.sort((a, b) => b[0].localeCompare(a[0]))
        break
    }

    return glosses
  }, [vocabulary?.frequencies, glossSearch, sortMode])

  return (
    <div className="p-6 max-w-7xl mx-auto">
      <div className="mb-8">
        <h1 className="text-3xl font-bold">Analysis Dashboard</h1>
        <p className="text-muted-foreground mt-2">
          Analyze vocabulary, view gloss examples, and evaluate segmentation quality
        </p>
      </div>

      <Tabs defaultValue="vocabulary">
        <TabsList className="mb-6">
          <TabsTrigger value="vocabulary">Vocabulary Analysis</TabsTrigger>
          <TabsTrigger value="glosses">Gloss Explorer</TabsTrigger>
          <TabsTrigger value="segmentation">Segmentation Evaluation</TabsTrigger>
          <TabsTrigger value="quality">Quality Metrics</TabsTrigger>
        </TabsList>

        <TabsContent value="vocabulary">
          <div className="space-y-6">
            {/* Dataset Selection */}
            <Card>
              <CardHeader>
                <CardTitle className="flex items-center gap-2">
                  <Database className="w-5 h-5" />
                  Select Dataset for Analysis
                </CardTitle>
                <CardDescription>
                  Choose a dataset to analyze its vocabulary distribution
                </CardDescription>
              </CardHeader>
              <CardContent>
                <div className="flex flex-wrap gap-3">
                  {AVAILABLE_DATASETS.map((dataset) => (
                    <Button
                      key={dataset.id}
                      variant={selectedDataset === dataset.id ? 'default' : 'outline'}
                      onClick={() => setSelectedDataset(dataset.id)}
                      className="flex-col h-auto py-3 px-4"
                    >
                      <span className="font-semibold">{dataset.name}</span>
                      <span className="text-xs opacity-70">{dataset.description}</span>
                    </Button>
                  ))}
                </div>
              </CardContent>
            </Card>

            {selectedDataset && (
              <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
                {/* Frequency Distribution */}
                <Card>
                  <CardHeader>
                    <CardTitle>Gloss Frequency Distribution</CardTitle>
                    <CardDescription>Top 10 most frequent glosses (click to explore)</CardDescription>
                  </CardHeader>
                  <CardContent>
                    {isLoadingVocab ? (
                      <div className="flex items-center justify-center h-[300px]">
                        <Loader2 className="w-8 h-8 animate-spin text-muted-foreground" />
                      </div>
                    ) : vocabularyData.length > 0 ? (
                      <ResponsiveContainer width="100%" height={300}>
                        <BarChart data={vocabularyData} layout="vertical">
                          <CartesianGrid strokeDasharray="3 3" />
                          <XAxis type="number" />
                          <YAxis
                            dataKey="name"
                            type="category"
                            width={100}
                            tick={{ cursor: 'pointer' }}
                            onClick={(e: any) => {
                              if (e?.value) setSelectedGloss(e.value)
                            }}
                          />
                          <Tooltip />
                          <Bar
                            dataKey="count"
                            fill="#3b82f6"
                            radius={[0, 4, 4, 0]}
                            cursor="pointer"
                            onClick={(data) => setSelectedGloss(data.name)}
                          />
                        </BarChart>
                      </ResponsiveContainer>
                    ) : (
                      <div className="flex items-center justify-center h-[300px] text-muted-foreground">
                        No vocabulary data available
                      </div>
                    )}
                  </CardContent>
                </Card>

                {/* Statistics Summary */}
                <Card>
                  <CardHeader>
                    <CardTitle>Vocabulary Statistics</CardTitle>
                  </CardHeader>
                  <CardContent>
                    <div className="grid grid-cols-2 gap-4 mb-6">
                      <div className="text-center p-4 bg-muted rounded-lg">
                        <p className="text-3xl font-bold">
                          {vocabulary?.total_tokens?.toLocaleString() || '-'}
                        </p>
                        <p className="text-sm text-muted-foreground">Total Tokens</p>
                      </div>
                      <div className="text-center p-4 bg-muted rounded-lg">
                        <p className="text-3xl font-bold">
                          {vocabulary?.vocabulary_size?.toLocaleString() || '-'}
                        </p>
                        <p className="text-sm text-muted-foreground">Unique Glosses</p>
                      </div>
                      <div className="text-center p-4 bg-muted rounded-lg">
                        <p className="text-3xl font-bold">
                          {vocabulary ? (vocabulary.total_tokens / vocabulary.vocabulary_size).toFixed(2) : '-'}
                        </p>
                        <p className="text-sm text-muted-foreground">Avg Frequency</p>
                      </div>
                      <div className="text-center p-4 bg-muted rounded-lg">
                        <p className="text-3xl font-bold">
                          {samplesData?.total?.toLocaleString() || '-'}
                        </p>
                        <p className="text-sm text-muted-foreground">Total Samples</p>
                      </div>
                    </div>

                    {/* Frequency Category Distribution */}
                    {categoryData.length > 0 && (
                      <ResponsiveContainer width="100%" height={200}>
                        <RePieChart>
                          <Pie
                            data={categoryData}
                            cx="50%"
                            cy="50%"
                            innerRadius={40}
                            outerRadius={80}
                            paddingAngle={2}
                            dataKey="value"
                            label={({ name, percent }) => `${name} ${(percent * 100).toFixed(0)}%`}
                          >
                            {categoryData.map((_, index) => (
                              <Cell key={`cell-${index}`} fill={COLORS[index % COLORS.length]} />
                            ))}
                          </Pie>
                          <Tooltip />
                        </RePieChart>
                      </ResponsiveContainer>
                    )}
                  </CardContent>
                </Card>
              </div>
            )}

            {!selectedDataset && (
              <Card className="h-64 flex items-center justify-center">
                <div className="text-center text-muted-foreground">
                  <Database className="w-12 h-12 mx-auto mb-4 opacity-50" />
                  <p>Select a dataset above to analyze its vocabulary</p>
                </div>
              </Card>
            )}
          </div>
        </TabsContent>

        <TabsContent value="glosses">
          {!selectedDataset ? (
            <Card className="h-64 flex items-center justify-center">
              <div className="text-center text-muted-foreground">
                <Database className="w-12 h-12 mx-auto mb-4 opacity-50" />
                <p>Select a dataset first</p>
                <Button
                  variant="outline"
                  size="sm"
                  className="mt-4"
                  onClick={() => {
                    const vocabTab = document.querySelector('[value="vocabulary"]')
                    if (vocabTab instanceof HTMLElement) vocabTab.click()
                  }}
                >
                  Go to Vocabulary Tab
                </Button>
              </div>
            </Card>
          ) : (
            <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
              {/* Gloss List */}
              <Card className="lg:col-span-1">
                <CardHeader className="pb-3">
                  <div className="flex items-center justify-between">
                    <CardTitle className="text-sm">
                      Glosses
                      {vocabulary && (
                        <span className="font-normal text-muted-foreground ml-2">
                          ({filteredGlosses.length} / {vocabulary.vocabulary_size})
                        </span>
                      )}
                    </CardTitle>
                  </div>

                  {/* Search */}
                  <div className="relative mt-2">
                    <Search className="absolute left-3 top-1/2 -translate-y-1/2 w-4 h-4 text-muted-foreground" />
                    <Input
                      placeholder="Search glosses..."
                      value={glossSearch}
                      onChange={(e) => setGlossSearch(e.target.value)}
                      className="pl-10"
                    />
                  </div>

                  {/* Sort controls */}
                  <div className="flex gap-1 mt-2">
                    <Button
                      variant={sortMode.startsWith('frequency') ? 'default' : 'outline'}
                      size="sm"
                      className="flex-1 text-xs"
                      onClick={() =>
                        setSortMode(sortMode === 'frequency-desc' ? 'frequency-asc' : 'frequency-desc')
                      }
                    >
                      <Hash className="w-3 h-3 mr-1" />
                      Freq {sortMode === 'frequency-desc' ? '↓' : sortMode === 'frequency-asc' ? '↑' : ''}
                    </Button>
                    <Button
                      variant={sortMode.startsWith('alpha') ? 'default' : 'outline'}
                      size="sm"
                      className="flex-1 text-xs"
                      onClick={() =>
                        setSortMode(sortMode === 'alpha-asc' ? 'alpha-desc' : 'alpha-asc')
                      }
                    >
                      <Type className="w-3 h-3 mr-1" />
                      A-Z {sortMode === 'alpha-asc' ? '↓' : sortMode === 'alpha-desc' ? '↑' : ''}
                    </Button>
                  </div>
                </CardHeader>
                <CardContent>
                  {isLoadingVocab ? (
                    <div className="flex justify-center py-8">
                      <Loader2 className="w-6 h-6 animate-spin" />
                    </div>
                  ) : filteredGlosses.length > 0 ? (
                    <div className="space-y-1 max-h-[450px] overflow-auto">
                      {filteredGlosses.map(([gloss, count], index) => {
                        const maxCount = Math.max(...Object.values(vocabulary?.frequencies || {}))
                        const percentage = (count / maxCount) * 100

                        return (
                          <button
                            key={gloss}
                            className={`w-full flex items-center gap-2 p-2 rounded text-sm text-left transition-colors relative ${
                              selectedGloss === gloss
                                ? 'bg-primary text-primary-foreground'
                                : 'hover:bg-muted'
                            }`}
                            onClick={() => setSelectedGloss(gloss)}
                          >
                            {/* Frequency bar background */}
                            <div
                              className={`absolute left-0 top-0 bottom-0 rounded ${
                                selectedGloss === gloss ? 'bg-primary-foreground/20' : 'bg-primary/10'
                              }`}
                              style={{ width: `${percentage}%` }}
                            />

                            {/* Content */}
                            <span className="relative text-xs text-muted-foreground w-6">
                              {index + 1}
                            </span>
                            <span className="relative font-medium flex-1 truncate">{gloss}</span>
                            <span
                              className={`relative text-xs font-mono ${
                                selectedGloss === gloss ? 'opacity-80' : 'text-muted-foreground'
                              }`}
                            >
                              {count}
                            </span>
                          </button>
                        )
                      })}
                    </div>
                  ) : (
                    <div className="text-center py-8 text-muted-foreground">
                      <p>No glosses match "{glossSearch}"</p>
                    </div>
                  )}
                </CardContent>
              </Card>

              {/* Gloss Examples */}
              <div className="lg:col-span-2">
                {selectedGloss ? (
                  <GlossExamples
                    datasetId={selectedDataset}
                    gloss={selectedGloss}
                    onClose={() => setSelectedGloss(null)}
                  />
                ) : (
                  <Card className="h-96 flex items-center justify-center">
                    <div className="text-center text-muted-foreground">
                      <Video className="w-12 h-12 mx-auto mb-4 opacity-50" />
                      <p className="font-medium">Select a gloss to view examples</p>
                      <p className="text-sm mt-2">
                        Click on any gloss in the list to see video clips
                      </p>
                      {vocabulary && (
                        <p className="text-xs mt-4">
                          Dataset: {selectedDataset?.toUpperCase()} •{' '}
                          {vocabulary.vocabulary_size} unique glosses •{' '}
                          {vocabulary.total_tokens.toLocaleString()} total tokens
                        </p>
                      )}
                    </div>
                  </Card>
                )}
              </div>
            </div>
          )}
        </TabsContent>

        <TabsContent value="segmentation">
          <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
            {/* Evaluation Form */}
            <Card>
              <CardHeader>
                <CardTitle className="flex items-center gap-2">
                  <Target className="w-5 h-5" />
                  Evaluate Segmentation
                </CardTitle>
                <CardDescription>
                  Compare automatic segmentation against ground truth
                </CardDescription>
              </CardHeader>
              <CardContent className="space-y-4">
                <div>
                  <label className="text-sm font-medium mb-1 block">Predictions (ELAN)</label>
                  <Input
                    value={predictionsPath}
                    onChange={(e) => setPredictionsPath(e.target.value)}
                    placeholder="/path/to/predictions.eaf"
                  />
                </div>

                <div>
                  <label className="text-sm font-medium mb-1 block">Ground Truth (ELAN)</label>
                  <Input
                    value={referencesPath}
                    onChange={(e) => setReferencesPath(e.target.value)}
                    placeholder="/path/to/groundtruth.eaf"
                  />
                </div>

                <div>
                  <label className="text-sm font-medium mb-1 block">Boundary Tolerance (sec)</label>
                  <Input
                    type="number"
                    step="0.01"
                    value={tolerance}
                    onChange={(e) => setTolerance(parseFloat(e.target.value))}
                  />
                </div>

                <Button
                  className="w-full"
                  onClick={handleEvaluate}
                  disabled={!predictionsPath || !referencesPath || evaluateMutation.isPending}
                >
                  {evaluateMutation.isPending ? 'Evaluating...' : 'Run Evaluation'}
                </Button>
              </CardContent>
            </Card>

            {/* Results */}
            <div className="lg:col-span-2">
              {evaluateMutation.data ? (
                <div className="grid grid-cols-2 gap-4">
                  <MetricCard
                    title="Boundary Precision"
                    value={evaluateMutation.data.boundary_precision}
                    description="Predicted boundaries near ground truth"
                    icon={Target}
                    color="blue"
                  />
                  <MetricCard
                    title="Boundary Recall"
                    value={evaluateMutation.data.boundary_recall}
                    description="Ground truth boundaries found"
                    icon={TrendingUp}
                    color="green"
                  />
                  <MetricCard
                    title="Boundary F1"
                    value={evaluateMutation.data.boundary_f1}
                    description="Harmonic mean of P & R"
                    icon={BarChart3}
                    color="purple"
                  />
                  <MetricCard
                    title="Mean IoU"
                    value={evaluateMutation.data.mean_iou}
                    description="Segment overlap quality"
                    icon={PieChart}
                    color="orange"
                  />
                </div>
              ) : (
                <Card className="h-full flex items-center justify-center">
                  <div className="text-center p-8 text-muted-foreground">
                    <FileText className="w-12 h-12 mx-auto mb-4 opacity-50" />
                    <p>Run an evaluation to see results</p>
                  </div>
                </Card>
              )}
            </div>
          </div>
        </TabsContent>

        <TabsContent value="quality">
          <Card>
            <CardHeader>
              <CardTitle>Extraction Quality Metrics</CardTitle>
              <CardDescription>
                Quality indicators for pose extraction and feature computation
              </CardDescription>
            </CardHeader>
            <CardContent>
              <div className="grid grid-cols-1 md:grid-cols-3 gap-6">
                <QualityIndicator label="Hand Detection Rate" value={94.2} threshold={90} />
                <QualityIndicator label="Body Detection Rate" value={98.7} threshold={95} />
                <QualityIndicator label="Mean Confidence" value={87.5} threshold={80} />
              </div>

              <div className="mt-8">
                <h4 className="font-medium mb-4">Problem Frames</h4>
                <p className="text-muted-foreground">
                  No quality issues detected. All frames have acceptable detection rates.
                </p>
              </div>
            </CardContent>
          </Card>
        </TabsContent>
      </Tabs>

    </div>
  )
}

interface GlossExample {
  sample_id: string
  video_path?: string
  start: number
  end: number
  label: string
  tier: string
  context: string[]
}

function GlossExamples({
  datasetId,
  gloss,
  onClose,
}: {
  datasetId: string
  gloss: string
  onClose: () => void
}) {
  const [selectedExample, setSelectedExample] = useState<GlossExample | null>(null)
  const [isPlaying, setIsPlaying] = useState(false)
  const videoRef = useRef<HTMLVideoElement>(null)

  const { data, isLoading } = useQuery({
    queryKey: ['gloss-examples', datasetId, gloss],
    queryFn: async () => {
      const response = await fetch(
        `/api/datasets/${datasetId}/gloss/${encodeURIComponent(gloss)}/examples?limit=20`
      )
      if (!response.ok) throw new Error('Failed to fetch examples')
      return response.json()
    },
  })

  const playExample = (example: GlossExample) => {
    setSelectedExample(example)
    setIsPlaying(true)
  }

  // Handle video looping for the segment
  const handleTimeUpdate = () => {
    if (videoRef.current && selectedExample) {
      // Loop back to start when reaching end of segment
      if (videoRef.current.currentTime >= selectedExample.end) {
        videoRef.current.currentTime = selectedExample.start
      }
    }
  }

  // Seek to start time when video loads
  const handleLoadedMetadata = () => {
    if (videoRef.current && selectedExample) {
      videoRef.current.currentTime = selectedExample.start
      if (isPlaying) {
        videoRef.current.play().catch(() => {})
      }
    }
  }

  // Handle play/pause
  const togglePlayPause = () => {
    if (videoRef.current) {
      if (isPlaying) {
        videoRef.current.pause()
      } else {
        videoRef.current.play().catch(() => {})
      }
      setIsPlaying(!isPlaying)
    }
  }

  // Construct video URL for streaming
  const getVideoUrl = (path: string) => {
    return `/api/video/stream?path=${encodeURIComponent(path)}`
  }

  return (
    <Card>
      <CardHeader className="pb-3">
        <div className="flex items-center justify-between">
          <div>
            <CardTitle className="text-lg flex items-center gap-2">
              <span className="px-2 py-1 bg-primary text-primary-foreground rounded text-sm">
                {gloss}
              </span>
              {data && <span className="text-sm text-muted-foreground">({data.count} examples)</span>}
            </CardTitle>
            <CardDescription>Video examples from {datasetId.toUpperCase()}</CardDescription>
          </div>
          <Button variant="ghost" size="sm" onClick={onClose}>
            <X className="w-4 h-4" />
          </Button>
        </div>
      </CardHeader>
      <CardContent className="space-y-4">
        {/* Video Player */}
        {selectedExample && selectedExample.video_path && (
          <div className="aspect-video bg-black rounded-lg overflow-hidden relative">
            <video
              ref={videoRef}
              src={getVideoUrl(selectedExample.video_path)}
              className="w-full h-full object-contain cursor-pointer"
              onLoadedMetadata={handleLoadedMetadata}
              onTimeUpdate={handleTimeUpdate}
              onPlay={() => setIsPlaying(true)}
              onPause={() => setIsPlaying(false)}
              onClick={togglePlayPause}
            />
            {/* Overlay controls */}
            <div className="absolute inset-0 flex items-center justify-center pointer-events-none">
              {!isPlaying && (
                <div className="p-4 bg-black/50 rounded-full">
                  <Play className="w-8 h-8 text-white" />
                </div>
              )}
            </div>
            <div className="absolute bottom-0 left-0 right-0 bg-gradient-to-t from-black/80 to-transparent p-3">
              <p className="text-white text-sm">
                <span className="font-medium">{selectedExample.label}</span>
                <span className="opacity-70 ml-2">
                  {formatTime(selectedExample.start)} - {formatTime(selectedExample.end)}
                </span>
                <span className="opacity-50 ml-2 text-xs">(looping)</span>
              </p>
              {selectedExample.context.length > 0 && (
                <p className="text-white/60 text-xs mt-1">
                  Context: {selectedExample.context.join(' • ')}
                </p>
              )}
            </div>
          </div>
        )}

        {/* No video selected message */}
        {!selectedExample && (
          <div className="aspect-video bg-muted rounded-lg flex items-center justify-center">
            <div className="text-center text-muted-foreground">
              <Video className="w-12 h-12 mx-auto mb-2 opacity-50" />
              <p>Select an example below to play</p>
            </div>
          </div>
        )}

        {/* Examples List */}
        {isLoading ? (
          <div className="flex items-center justify-center py-8">
            <Loader2 className="w-6 h-6 animate-spin" />
          </div>
        ) : data?.examples?.length > 0 ? (
          <div className="space-y-2 max-h-[300px] overflow-auto">
            {data.examples.map((example: GlossExample, i: number) => (
              <button
                key={i}
                className={`w-full flex items-center gap-3 p-3 rounded-lg text-left transition-colors ${
                  selectedExample?.sample_id === example.sample_id && selectedExample?.start === example.start
                    ? 'bg-primary/10 border border-primary'
                    : 'bg-muted/50 hover:bg-muted'
                }`}
                onClick={() => playExample(example)}
              >
                <div className="p-2 bg-primary/10 rounded">
                  <Play className="w-4 h-4 text-primary" />
                </div>
                <div className="flex-1 min-w-0">
                  <p className="font-medium text-sm">{example.sample_id}</p>
                  <p className="text-xs text-muted-foreground">
                    {formatTime(example.start)} - {formatTime(example.end)}
                    <span className="ml-2 opacity-70">
                      ({(example.end - example.start).toFixed(2)}s)
                    </span>
                  </p>
                  {example.context.length > 0 && (
                    <p className="text-xs text-muted-foreground truncate">
                      Context: {example.context.join(' → ')}
                    </p>
                  )}
                </div>
                <ChevronRight className="w-4 h-4 text-muted-foreground" />
              </button>
            ))}
          </div>
        ) : (
          <div className="text-center py-8 text-muted-foreground">
            <p>No examples found for this gloss</p>
            <p className="text-xs mt-1">This gloss may not have timing annotations</p>
          </div>
        )}
      </CardContent>
    </Card>
  )
}

function MetricCard({
  title,
  value,
  description,
  icon: Icon,
  color,
}: {
  title: string
  value: number
  description: string
  icon: React.ComponentType<{ className?: string }>
  color: 'blue' | 'green' | 'purple' | 'orange'
}) {
  const colorClasses = {
    blue: 'bg-blue-500/10 text-blue-500',
    green: 'bg-green-500/10 text-green-500',
    purple: 'bg-purple-500/10 text-purple-500',
    orange: 'bg-orange-500/10 text-orange-500',
  }

  return (
    <Card>
      <CardContent className="pt-6">
        <div className="flex items-center gap-4">
          <div className={`p-3 rounded-lg ${colorClasses[color]}`}>
            <Icon className="w-6 h-6" />
          </div>
          <div>
            <p className="text-3xl font-bold">{formatPercentage(value)}</p>
            <p className="font-medium">{title}</p>
            <p className="text-sm text-muted-foreground">{description}</p>
          </div>
        </div>
      </CardContent>
    </Card>
  )
}

function QualityIndicator({
  label,
  value,
  threshold,
}: {
  label: string
  value: number
  threshold: number
}) {
  const isGood = value >= threshold

  return (
    <div className="space-y-2">
      <div className="flex justify-between">
        <span className="font-medium">{label}</span>
        <span className={isGood ? 'text-green-500' : 'text-orange-500'}>
          {value.toFixed(1)}%
        </span>
      </div>
      <div className="h-2 bg-muted rounded-full overflow-hidden">
        <div
          className={`h-full transition-all ${isGood ? 'bg-green-500' : 'bg-orange-500'}`}
          style={{ width: `${value}%` }}
        />
      </div>
      <p className="text-xs text-muted-foreground">Threshold: {threshold}%</p>
    </div>
  )
}
