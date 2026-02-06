import { useState, useMemo, useCallback } from 'react'
import { useNavigate } from 'react-router-dom'
import {
  Layers,
  Search,
  ChevronRight,
  Play,
  FileText,
  Database,
  RefreshCw,
  Clock,
  Hash,
  User,
  ChevronLeft,
  Video,
  AlertCircle,
  Scissors,
} from 'lucide-react'
import { Button } from '@/components/ui/Button'
import { Input } from '@/components/ui/Input'
import { Tooltip } from '@/components/ui/Tooltip'
import { Card, CardContent, CardHeader, CardTitle } from '@/components/ui/Card'
import { MultiTierTimeline } from '@/components/MultiTierTimeline'
import { VideoPlayer } from '@/components/VideoPlayer'
import {
  useAnnotationDatasets,
  useAnnotationSamples,
  useAnnotationSample,
} from '@/hooks'
import * as api from '@/api'
import type { Segment } from '@/types'
import { formatTime, cn } from '@/lib/utils'
import { useAppStore } from '@/stores/appStore'

export function AnnotationBrowser() {
  const navigate = useNavigate()
  const { loadInViewer, loadInSegmenter } = useAppStore()

  // Selection state
  const [selectedDataset, setSelectedDataset] = useState<string | null>(null)
  const [selectedSampleId, setSelectedSampleId] = useState<string | null>(null)
  const [selectedSegment, setSelectedSegment] = useState<Segment | undefined>()

  // Filter/pagination state
  const [searchQuery, setSearchQuery] = useState('')
  const [split, setSplit] = useState<string>('all')
  const [page, setPage] = useState(0)
  const [minConfidence, setMinConfidence] = useState(0)

  // Playback state
  const [currentTime, setCurrentTime] = useState(0)
  const [isPlaying, setIsPlaying] = useState(false)
  const [duration, setDuration] = useState(0)

  const limit = 50

  // Fetch datasets with unified annotations
  const { data: datasetsResponse, isLoading: datasetsLoading, refetch: refetchDatasets } = useAnnotationDatasets()

  // Fetch samples for selected dataset
  const { data: samplesResponse, isLoading: samplesLoading } = useAnnotationSamples(
    selectedDataset || '',
    { split: split !== 'all' ? split : undefined, limit, offset: page * limit, enabled: !!selectedDataset }
  )

  // Fetch selected sample details
  const { data: sampleData, isLoading: sampleLoading } = useAnnotationSample(
    selectedDataset || '',
    selectedSampleId || '',
    !!selectedDataset && !!selectedSampleId
  )

  // Filter datasets by search
  const filteredDatasets = useMemo(() => {
    if (!datasetsResponse?.datasets) return []
    if (!searchQuery) return datasetsResponse.datasets
    const query = searchQuery.toLowerCase()
    return datasetsResponse.datasets.filter(d =>
      d.name.toLowerCase().includes(query)
    )
  }, [datasetsResponse?.datasets, searchQuery])

  // Filter samples by search
  const filteredSamples = useMemo(() => {
    if (!samplesResponse?.samples) return []
    if (!searchQuery) return samplesResponse.samples
    const query = searchQuery.toLowerCase()
    return samplesResponse.samples.filter(s =>
      s.sample_id.toLowerCase().includes(query)
    )
  }, [samplesResponse?.samples, searchQuery])

  // Get selected dataset info
  const selectedDatasetInfo = useMemo(() => {
    if (!selectedDataset || !datasetsResponse?.datasets) return null
    return datasetsResponse.datasets.find(d => d.name.toLowerCase() === selectedDataset.toLowerCase())
  }, [selectedDataset, datasetsResponse?.datasets])

  // Handlers
  const handleSelectDataset = useCallback((name: string) => {
    setSelectedDataset(name.toLowerCase())
    setSelectedSampleId(null)
    setSelectedSegment(undefined)
    setPage(0)
  }, [])

  const handleSelectSample = useCallback((sampleId: string) => {
    setSelectedSampleId(sampleId)
    setSelectedSegment(undefined)
    setCurrentTime(0)
    setIsPlaying(false)
  }, [])

  const handleSegmentClick = useCallback((segment: Segment) => {
    setSelectedSegment(segment)
    setCurrentTime(segment.start)
  }, [])

  const handleSeek = useCallback((time: number) => {
    setCurrentTime(time)
  }, [])

  const handleOpenInViewer = useCallback(() => {
    if (sampleData?.video_relative_path && selectedDatasetInfo) {
      // Construct full video path
      const videoPath = `/vol/research/datasets/mixedmode/${selectedDatasetInfo.name.toUpperCase()}/${sampleData.video_relative_path}`
      loadInViewer(videoPath)
      navigate('/viewer')
    }
  }, [sampleData, selectedDatasetInfo, loadInViewer, navigate])

  const handleOpenInSegmenter = useCallback(() => {
    if (sampleData?.video_relative_path && selectedDatasetInfo) {
      // Construct full video path
      const videoPath = `/vol/research/datasets/mixedmode/${selectedDatasetInfo.name.toUpperCase()}/${sampleData.video_relative_path}`
      loadInSegmenter(videoPath)
      navigate('/segmenter')
    }
  }, [sampleData, selectedDatasetInfo, loadInSegmenter, navigate])

  const totalPages = samplesResponse ? Math.ceil(samplesResponse.total / limit) : 0

  return (
    <div className="h-[calc(100vh-4rem)] flex flex-col bg-background">
      {/* Header */}
      <div className="flex-shrink-0 border-b bg-muted/30 px-4 py-2">
        <div className="flex items-center justify-between">
          <div className="flex items-center gap-3">
            <Layers className="w-5 h-5 text-primary" />
            <h1 className="text-lg font-semibold">Annotation Browser</h1>
            <span className="text-xs text-muted-foreground font-mono">
              {datasetsResponse?.total_datasets || 0} datasets with unified annotations
            </span>
          </div>
          <div className="flex items-center gap-2">
            <Tooltip content="Refresh datasets">
              <Button
                variant="ghost"
                size="sm"
                onClick={() => refetchDatasets()}
                className="h-7 px-2"
              >
                <RefreshCw className={cn('w-4 h-4', datasetsLoading && 'animate-spin')} />
              </Button>
            </Tooltip>
          </div>
        </div>
      </div>

      {/* Main content */}
      <div className="flex-1 flex overflow-hidden">
        {/* Left panel: Dataset & Sample list */}
        <div className="w-80 border-r flex flex-col overflow-hidden">
          {/* Search */}
          <div className="flex-shrink-0 border-b px-3 py-2">
            <div className="relative">
              <Search className="absolute left-2.5 top-1/2 -translate-y-1/2 w-4 h-4 text-muted-foreground" />
              <Input
                placeholder="Search datasets or samples..."
                value={searchQuery}
                onChange={(e) => setSearchQuery(e.target.value)}
                className="pl-9 h-8 text-sm font-mono"
              />
            </div>
          </div>

          {/* Dataset list */}
          <div className="flex-shrink-0 border-b">
            <div className="px-3 py-1.5 bg-muted/50 text-xs font-medium text-muted-foreground flex items-center gap-2">
              <Database className="w-3 h-3" />
              DATASETS
            </div>
            <div className="max-h-48 overflow-auto">
              {datasetsLoading ? (
                <div className="p-4 text-center text-sm text-muted-foreground">
                  Loading datasets...
                </div>
              ) : filteredDatasets.length === 0 ? (
                <div className="p-4 text-center text-sm text-muted-foreground">
                  <AlertCircle className="w-6 h-6 mx-auto mb-2 opacity-50" />
                  No datasets with unified annotations found
                </div>
              ) : (
                filteredDatasets.map(dataset => (
                  <button
                    key={dataset.name}
                    className={cn(
                      'w-full flex items-center gap-2 px-3 py-2 text-left hover:bg-muted/50 transition-colors border-b border-border/50 last:border-0',
                      selectedDataset?.toLowerCase() === dataset.name.toLowerCase() && 'bg-primary/10'
                    )}
                    onClick={() => handleSelectDataset(dataset.name)}
                  >
                    <Database className="w-4 h-4 text-muted-foreground flex-shrink-0" />
                    <div className="flex-1 min-w-0">
                      <div className="font-medium text-sm truncate">{dataset.name}</div>
                      <div className="flex items-center gap-2 text-[10px] text-muted-foreground">
                        <span>{dataset.total_samples.toLocaleString()} samples</span>
                        <span>{dataset.tiers.length} tiers</span>
                      </div>
                    </div>
                    <ChevronRight className={cn(
                      'w-4 h-4 text-muted-foreground flex-shrink-0 transition-transform',
                      selectedDataset?.toLowerCase() === dataset.name.toLowerCase() && 'rotate-90 text-primary'
                    )} />
                  </button>
                ))
              )}
            </div>
          </div>

          {/* Sample list */}
          {selectedDataset && (
            <>
              <div className="flex-shrink-0 border-b px-3 py-1.5 bg-muted/50">
                <div className="flex items-center justify-between">
                  <span className="text-xs font-medium text-muted-foreground flex items-center gap-2">
                    <FileText className="w-3 h-3" />
                    SAMPLES
                  </span>
                  <select
                    className="h-5 text-[10px] font-mono bg-background border rounded px-1"
                    value={split}
                    onChange={(e) => { setSplit(e.target.value); setPage(0) }}
                  >
                    <option value="all">All splits</option>
                    <option value="train">Train</option>
                    <option value="val">Val</option>
                    <option value="test">Test</option>
                    <option value="public_test">Public Test</option>
                  </select>
                </div>
              </div>

              <div className="flex-1 overflow-auto">
                {samplesLoading ? (
                  <div className="p-4 text-center text-sm text-muted-foreground">
                    Loading samples...
                  </div>
                ) : filteredSamples.length === 0 ? (
                  <div className="p-4 text-center text-sm text-muted-foreground">
                    No samples found
                  </div>
                ) : (
                  filteredSamples.map(sample => (
                    <button
                      key={sample.sample_id}
                      className={cn(
                        'w-full flex items-center gap-2 px-3 py-2 text-left hover:bg-muted/50 transition-colors border-b border-border/50',
                        selectedSampleId === sample.sample_id && 'bg-primary/10'
                      )}
                      onClick={() => handleSelectSample(sample.sample_id)}
                    >
                      <FileText className="w-4 h-4 text-muted-foreground flex-shrink-0" />
                      <div className="flex-1 min-w-0">
                        <div className="font-mono text-xs truncate">{sample.sample_id}</div>
                        <div className="flex items-center gap-2 text-[10px] text-muted-foreground">
                          <span className="flex items-center gap-0.5">
                            <Hash className="w-2.5 h-2.5" />
                            {sample.num_segments}
                          </span>
                          {sample.duration_sec && (
                            <span className="flex items-center gap-0.5">
                              <Clock className="w-2.5 h-2.5" />
                              {sample.duration_sec.toFixed(1)}s
                            </span>
                          )}
                          {sample.signer_id && (
                            <span className="flex items-center gap-0.5">
                              <User className="w-2.5 h-2.5" />
                              {sample.signer_id}
                            </span>
                          )}
                        </div>
                      </div>
                    </button>
                  ))
                )}
              </div>

              {/* Pagination */}
              {totalPages > 1 && (
                <div className="flex-shrink-0 border-t px-3 py-2 flex items-center justify-between">
                  <Button
                    variant="ghost"
                    size="sm"
                    onClick={() => setPage(Math.max(0, page - 1))}
                    disabled={page === 0}
                    className="h-6 px-2"
                  >
                    <ChevronLeft className="w-3 h-3" />
                  </Button>
                  <span className="text-xs font-mono">
                    {page + 1} / {totalPages}
                  </span>
                  <Button
                    variant="ghost"
                    size="sm"
                    onClick={() => setPage(page + 1)}
                    disabled={page >= totalPages - 1}
                    className="h-6 px-2"
                  >
                    <ChevronRight className="w-3 h-3" />
                  </Button>
                </div>
              )}
            </>
          )}
        </div>

        {/* Right panel: Sample viewer */}
        <div className="flex-1 flex flex-col overflow-hidden">
          {sampleData ? (
            <>
              {/* Sample header */}
              <div className="flex-shrink-0 border-b px-4 py-2 bg-muted/30">
                <div className="flex items-center justify-between">
                  <div>
                    <h2 className="font-mono text-sm font-medium">{sampleData.sample_id}</h2>
                    <div className="flex items-center gap-3 text-xs text-muted-foreground mt-0.5">
                      <span>{sampleData.dataset}</span>
                      {sampleData.split && (
                        <span className="px-1.5 py-0.5 bg-muted rounded text-[10px]">
                          {sampleData.split}
                        </span>
                      )}
                      {sampleData.signer_id && (
                        <span className="flex items-center gap-1">
                          <User className="w-3 h-3" />
                          {sampleData.signer_id}
                        </span>
                      )}
                      <span>{sampleData.segments.length} segments</span>
                      <span>{sampleData.tiers.length} tiers</span>
                    </div>
                  </div>
                  <div className="flex items-center gap-2">
                    {sampleData.video_relative_path && (
                      <>
                        <Button variant="outline" size="sm" onClick={handleOpenInViewer}>
                          <Play className="w-3 h-3 mr-1" />
                          Viewer
                        </Button>
                        <Button variant="outline" size="sm" onClick={handleOpenInSegmenter}>
                          <Scissors className="w-3 h-3 mr-1" />
                          Segmenter
                        </Button>
                      </>
                    )}
                  </div>
                </div>
              </div>

              {/* Content area */}
              <div className="flex-1 overflow-auto p-4 space-y-4">
                {/* Video preview (if available) */}
                {sampleData.video_relative_path && selectedDatasetInfo && (
                  <Card variant="technical">
                    <CardHeader className="py-2 px-3">
                      <CardTitle className="text-xs font-mono flex items-center gap-2">
                        <Video className="w-3 h-3" />
                        VIDEO
                      </CardTitle>
                    </CardHeader>
                    <CardContent className="p-0">
                      <div className="aspect-video bg-black max-h-64">
                        <VideoPlayer
                          src={api.getVideoStreamUrl(
                            `/vol/research/datasets/mixedmode/${selectedDatasetInfo.name.toUpperCase()}/${sampleData.video_relative_path}`
                          )}
                          currentTime={currentTime}
                          isPlaying={isPlaying}
                          onTimeUpdate={setCurrentTime}
                          onPlayPause={setIsPlaying}
                          onDurationChange={setDuration}
                          className="w-full h-full object-contain"
                        />
                      </div>
                    </CardContent>
                  </Card>
                )}

                {/* Multi-tier timeline */}
                <Card variant="technical">
                  <CardHeader className="py-2 px-3">
                    <CardTitle className="text-xs font-mono flex items-center gap-2">
                      <Layers className="w-3 h-3" />
                      ANNOTATION TIMELINE
                      <span className="text-muted-foreground font-normal ml-2">
                        {sampleData.tiers.join(', ')}
                      </span>
                    </CardTitle>
                  </CardHeader>
                  <CardContent className="p-4">
                    <div className="ml-24">
                      <MultiTierTimeline
                        duration={sampleData.duration_sec || duration || Math.max(...sampleData.segments.map(s => s.end), 1)}
                        currentTime={currentTime}
                        segments={sampleData.segments}
                        onSeek={handleSeek}
                        onSegmentClick={handleSegmentClick}
                        selectedSegment={selectedSegment}
                        showLabels
                        showConfidence
                        minConfidence={minConfidence}
                        onMinConfidenceChange={setMinConfidence}
                      />
                    </div>
                  </CardContent>
                </Card>

                {/* Selected segment details */}
                {selectedSegment && (
                  <Card variant="technical" className="border-primary/50">
                    <CardHeader className="py-2 px-3">
                      <CardTitle className="text-xs font-mono flex items-center gap-2">
                        SELECTED SEGMENT
                      </CardTitle>
                    </CardHeader>
                    <CardContent className="p-3">
                      <div className="grid grid-cols-2 md:grid-cols-4 gap-3 text-xs">
                        <div>
                          <div className="text-muted-foreground mb-1">Label</div>
                          <div className="font-mono font-medium">{selectedSegment.label || '(empty)'}</div>
                        </div>
                        <div>
                          <div className="text-muted-foreground mb-1">Tier</div>
                          <div className="font-mono">{selectedSegment.tier}</div>
                        </div>
                        <div>
                          <div className="text-muted-foreground mb-1">Time</div>
                          <div className="font-mono">
                            {formatTime(selectedSegment.start)} - {formatTime(selectedSegment.end)}
                          </div>
                        </div>
                        <div>
                          <div className="text-muted-foreground mb-1">Duration</div>
                          <div className="font-mono">
                            {(selectedSegment.end - selectedSegment.start).toFixed(3)}s
                          </div>
                        </div>
                        {selectedSegment.confidence !== undefined && (
                          <div>
                            <div className="text-muted-foreground mb-1">Confidence</div>
                            <div className="font-mono flex items-center gap-2">
                              {Math.round(selectedSegment.confidence * 100)}%
                              <div className="w-16 h-1.5 bg-muted rounded overflow-hidden">
                                <div
                                  className="h-full bg-primary"
                                  style={{ width: `${selectedSegment.confidence * 100}%` }}
                                />
                              </div>
                            </div>
                          </div>
                        )}
                      </div>
                      <div className="flex gap-2 mt-3 pt-3 border-t">
                        <Button
                          variant="outline"
                          size="sm"
                          onClick={() => setCurrentTime(selectedSegment.start)}
                        >
                          Go to Start
                        </Button>
                        <Button
                          variant="outline"
                          size="sm"
                          onClick={() => setCurrentTime(selectedSegment.end)}
                        >
                          Go to End
                        </Button>
                      </div>
                    </CardContent>
                  </Card>
                )}

                {/* Glosses and text */}
                {(sampleData.glosses?.length || sampleData.text) && (
                  <Card variant="technical">
                    <CardHeader className="py-2 px-3">
                      <CardTitle className="text-xs font-mono">CONTENT</CardTitle>
                    </CardHeader>
                    <CardContent className="p-3 space-y-3">
                      {sampleData.glosses && sampleData.glosses.length > 0 && (
                        <div>
                          <div className="text-xs text-muted-foreground mb-1">Glosses</div>
                          <div className="flex flex-wrap gap-1">
                            {sampleData.glosses.slice(0, 100).map((gloss, i) => (
                              <span
                                key={i}
                                className="px-1.5 py-0.5 bg-blue-500/10 text-blue-600 text-xs rounded font-mono"
                              >
                                {gloss}
                              </span>
                            ))}
                            {sampleData.glosses.length > 100 && (
                              <span className="text-xs text-muted-foreground">
                                +{sampleData.glosses.length - 100} more
                              </span>
                            )}
                          </div>
                        </div>
                      )}
                      {sampleData.text && (
                        <div>
                          <div className="text-xs text-muted-foreground mb-1">Translation/Text</div>
                          <p className="text-sm">{sampleData.text}</p>
                        </div>
                      )}
                    </CardContent>
                  </Card>
                )}

                {/* Metadata */}
                {Object.keys(sampleData.metadata).length > 0 && (
                  <Card variant="technical">
                    <CardHeader className="py-2 px-3">
                      <CardTitle className="text-xs font-mono">METADATA</CardTitle>
                    </CardHeader>
                    <CardContent className="p-3">
                      <pre className="text-xs font-mono bg-muted/50 p-2 rounded overflow-auto max-h-32">
                        {JSON.stringify(sampleData.metadata, null, 2)}
                      </pre>
                    </CardContent>
                  </Card>
                )}
              </div>
            </>
          ) : selectedDataset && !selectedSampleId ? (
            <div className="flex-1 flex items-center justify-center text-muted-foreground">
              <div className="text-center">
                <FileText className="w-12 h-12 mx-auto mb-3 opacity-30" />
                <p className="text-sm">Select a sample to view annotations</p>
              </div>
            </div>
          ) : sampleLoading ? (
            <div className="flex-1 flex items-center justify-center text-muted-foreground">
              <div className="text-center">
                <RefreshCw className="w-8 h-8 mx-auto mb-3 animate-spin opacity-50" />
                <p className="text-sm">Loading sample...</p>
              </div>
            </div>
          ) : (
            <div className="flex-1 flex items-center justify-center text-muted-foreground">
              <div className="text-center">
                <Database className="w-12 h-12 mx-auto mb-3 opacity-30" />
                <p className="text-sm">Select a dataset to browse annotations</p>
                <p className="text-xs mt-1">
                  {datasetsResponse?.total_datasets || 0} datasets available
                </p>
              </div>
            </div>
          )}
        </div>
      </div>
    </div>
  )
}
