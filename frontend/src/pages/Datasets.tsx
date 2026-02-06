import { useState, useMemo, useEffect, useCallback, useRef } from 'react'
import { useNavigate, useParams } from 'react-router-dom'
import { useQuery } from '@tanstack/react-query'
import {
  Database,
  Search,
  ChevronRight,
  Play,
  Pause,
  FileText,
  User,
  Video,
  X,
  Filter,
  Clock,
  AlertCircle,
  RefreshCw,
  Download,
  BarChart3,
  GitCompare,
  Eye,
  Hash,
  Languages,
  Layers,
  CheckSquare,
  Square,
  Maximize2,
  List,
  ChevronLeft,
  Settings,
  Zap,
  ExternalLink,
  Scissors,
  FolderPlus,
} from 'lucide-react'
import { Button } from '@/components/ui/Button'
import { Input } from '@/components/ui/Input'
import { Tooltip } from '@/components/ui/Tooltip'
import { DatasetComparison } from '@/components/DatasetComparison'
import { FeatureConnectionWizard } from '@/components/FeatureConnectionWizard'
import { DatasetConnectionWizard } from '@/components/DatasetConnectionWizard'
import { FeatureAvailabilityMatrix } from '@/components/FeatureAvailabilityMatrix'
import { ExtractionPlanPreview } from '@/components/ExtractionPlanPreview'
import * as api from '@/api'
import type { FeatureConnectionConfig } from '@/types'
import { useAnnotationDatasets, useAnnotationSamples, useAnnotationSample } from '@/hooks'
import { MultiTierTimeline } from '@/components/MultiTierTimeline'
import { VideoPlayer } from '@/components/VideoPlayer'
import type { SampleInfo, SampleDetail, Segment, VocabularyStats, DatasetSamplesResponse } from '@/types'
import { formatTime, cn } from '@/lib/utils'
import { useAppStore } from '@/stores/appStore'

// Note: loadInSegmenter is imported below in DatasetDetailPanel

// Comprehensive fallback dataset information for research display
const FALLBACK_DATASETS = [
  {
    id: 'bslcp',
    name: 'BSLCP',
    fullName: 'British Sign Language Corpus Project',
    language: 'BSL',
    tasks: ['continuous', 'translation'],
    sampleCount: 12600,
    vocabularySize: 4200,
    duration: 150,
    signers: 249,
  },
  {
    id: 'bobsl',
    name: 'BOBSL',
    fullName: 'BBC-Oxford British Sign Language Dataset',
    language: 'BSL',
    tasks: ['continuous', 'recognition'],
    sampleCount: 86000,
    vocabularySize: 2200,
    duration: 1400,
    signers: 39,
  },
  {
    id: 'how2sign',
    name: 'How2Sign',
    fullName: 'How2Sign Large-Scale ASL Dataset',
    language: 'ASL',
    tasks: ['continuous', 'translation'],
    sampleCount: 35000,
    vocabularySize: 16000,
    duration: 79,
    signers: 11,
  },
  {
    id: 'wlasl',
    name: 'WLASL',
    fullName: 'Word-Level ASL Dataset',
    language: 'ASL',
    tasks: ['isolated', 'recognition'],
    sampleCount: 21083,
    vocabularySize: 2000,
    duration: 25,
    signers: 119,
  },
  {
    id: 'asldict',
    name: 'ASL-LEX',
    fullName: 'ASL Dictionary Dataset',
    language: 'ASL',
    tasks: ['isolated', 'recognition'],
    sampleCount: 19000,
    vocabularySize: 2700,
    duration: 30,
    signers: 100,
  },
  {
    id: 'asl_citizen',
    name: 'ASL Citizen',
    fullName: 'ASL Citizen Crowdsourced Dataset',
    language: 'ASL',
    tasks: ['isolated', 'recognition'],
    sampleCount: 83000,
    vocabularySize: 2700,
    duration: 40,
    signers: 52,
  },
  {
    id: 'phoenix',
    name: 'Phoenix-2014T',
    fullName: 'RWTH Phoenix Weather Corpus',
    language: 'DGS',
    tasks: ['continuous', 'translation'],
    sampleCount: 8247,
    vocabularySize: 1066,
    duration: 11,
    signers: 9,
  },
  {
    id: 'csl_daily',
    name: 'CSL-Daily',
    fullName: 'Chinese Sign Language Daily Life Dataset',
    language: 'CSL',
    tasks: ['continuous', 'translation'],
    sampleCount: 20654,
    vocabularySize: 2000,
    duration: 23,
    signers: 10,
  },
  {
    id: 'ytsl',
    name: 'YouTube-ASL',
    fullName: 'YouTube ASL Dataset',
    language: 'ASL',
    tasks: ['continuous', 'recognition'],
    sampleCount: 11000,
    vocabularySize: 3500,
    duration: 984,
    signers: 2519,
  },
  {
    id: 'msasl',
    name: 'MS-ASL',
    fullName: 'Microsoft ASL Dataset',
    language: 'ASL',
    tasks: ['isolated', 'recognition'],
    sampleCount: 25513,
    vocabularySize: 1000,
    duration: 20,
    signers: 222,
  },
]

interface DatasetDisplay {
  id: string
  name: string
  fullName: string
  language: string
  tasks: string[]
  sampleCount: number
  vocabularySize: number
  duration: number
  signers: number
  root?: string
  hasUnifiedAnnotations?: boolean
  isConnected?: boolean
  connection?: api.DatasetConnection
}

export function Datasets() {
  const navigate = useNavigate()
  const { datasetName: urlDatasetName } = useParams<{ datasetName?: string }>()
  const { setDataSource, addNotification } = useAppStore()

  // Filter state
  const [searchQuery, setSearchQuery] = useState('')
  const [languageFilter, setLanguageFilter] = useState<string>('all')
  const [taskFilter, setTaskFilter] = useState<string>('all')

  // Selection state - initialize from URL param if present
  const [selectedDatasetId, setSelectedDatasetId] = useState<string | null>(urlDatasetName?.toLowerCase() || null)
  const [selectedSampleId, setSelectedSampleId] = useState<string | null>(null)
  const [selectedSampleIds, setSelectedSampleIds] = useState<Set<string>>(new Set())

  // Navigation state
  const [datasetListIndex, setDatasetListIndex] = useState(0)
  const [, setSampleListIndex] = useState(0)

  // Panel state
  const [showDetailPanel, setShowDetailPanel] = useState(true)
  const [detailView, setDetailView] = useState<'dataset' | 'sample' | 'features' | 'annotations'>('dataset')

  // Comparison state
  const [showComparison, setShowComparison] = useState(false)
  const [comparisonDatasets, setComparisonDatasets] = useState<string[]>([])

  // Connection wizard state
  const [showConnectionWizard, setShowConnectionWizard] = useState(false)
  const [connectionWizardDataset, setConnectionWizardDataset] = useState<string | undefined>()

  // Refs for keyboard navigation
  const datasetListRef = useRef<HTMLDivElement>(null)

  // Dynamic dataset loading from API
  const { data: apiDatasets, isLoading: datasetsLoading, error: datasetsError, refetch: refetchDatasets } = useQuery({
    queryKey: ['datasets-list'],
    queryFn: api.listDatasets,
    staleTime: 5 * 60 * 1000,
    retry: 1,
  })

  // Check which datasets have unified annotations
  const { data: unifiedAnnotations } = useAnnotationDatasets()

  // Fetch connected datasets
  const { data: connectedDatasets, refetch: refetchConnections } = useQuery({
    queryKey: ['dataset-connections'],
    queryFn: api.listDatasetConnections,
    staleTime: 60 * 1000,
  })

  // Validate dataset accessibility (this actually checks if paths exist)
  const { data: validationResult, refetch: refetchValidation } = useQuery({
    queryKey: ['dataset-validation'],
    queryFn: api.validateDatasetConnections,
    staleTime: 2 * 60 * 1000, // Cache for 2 minutes
    retry: 1,
  })

  // Set of dataset names that have unified annotations
  const datasetsWithAnnotations = useMemo(() => {
    if (!unifiedAnnotations?.datasets) return new Set<string>()
    return new Set(unifiedAnnotations.datasets.map(d => d.name.toLowerCase()))
  }, [unifiedAnnotations])

  // Helper to check if a dataset is actually accessible (path exists and is readable)
  const isDatasetAccessible = useCallback((datasetId: string): boolean => {
    if (!validationResult) return false
    const id = datasetId.toLowerCase()
    // Check both builtin and user connections
    const builtinStatus = validationResult.builtin?.[id]
    const userStatus = validationResult.user?.[id]
    return builtinStatus?.accessible === true || userStatus?.accessible === true
  }, [validationResult])

  // Transform API datasets or use fallback
  const datasets: DatasetDisplay[] = useMemo(() => {
    if (apiDatasets && apiDatasets.length > 0) {
      return apiDatasets.map(d => {
        const connection = connectedDatasets?.[d.name.toLowerCase()] || connectedDatasets?.[d.name]
        const datasetId = d.name.toLowerCase()
        // Use validation result for accurate connection status
        const accessible = isDatasetAccessible(datasetId)
        return {
          id: datasetId,
          name: d.name,
          fullName: d.name,
          language: d.languages[0] || 'Unknown',
          tasks: d.tasks.map(t => t.toLowerCase()),
          sampleCount: d.total_samples,
          vocabularySize: 0,
          duration: 0,
          signers: 0,
          root: d.root || connection?.video_root,
          hasUnifiedAnnotations: datasetsWithAnnotations.has(datasetId),
          isConnected: accessible, // Use actual accessibility check
          connection,
        }
      })
    }
    return FALLBACK_DATASETS.map(d => {
      const connection = connectedDatasets?.[d.id] || connectedDatasets?.[d.name.toLowerCase()]
      const accessible = isDatasetAccessible(d.id)
      return {
        ...d,
        hasUnifiedAnnotations: datasetsWithAnnotations.has(d.id),
        isConnected: accessible, // Use actual accessibility check
        connection,
        root: connection?.video_root,
      }
    })
  }, [apiDatasets, datasetsWithAnnotations, connectedDatasets, isDatasetAccessible])

  // Sync URL parameter with selection
  useEffect(() => {
    if (urlDatasetName && datasets.length > 0) {
      const matchingDataset = datasets.find(
        d => d.id === urlDatasetName.toLowerCase() || d.name.toLowerCase() === urlDatasetName.toLowerCase()
      )
      if (matchingDataset && selectedDatasetId !== matchingDataset.id) {
        setSelectedDatasetId(matchingDataset.id)
        setDetailView('dataset')
        setShowDetailPanel(true)
      }
    }
  }, [urlDatasetName, datasets])

  // Filter datasets
  const filteredDatasets = useMemo(() => {
    return datasets.filter((dataset) => {
      const matchesSearch =
        searchQuery === '' ||
        dataset.name.toLowerCase().includes(searchQuery.toLowerCase()) ||
        dataset.fullName.toLowerCase().includes(searchQuery.toLowerCase()) ||
        dataset.language.toLowerCase().includes(searchQuery.toLowerCase())
      const matchesLanguage = languageFilter === 'all' || dataset.language === languageFilter
      const matchesTask = taskFilter === 'all' || dataset.tasks.includes(taskFilter)
      return matchesSearch && matchesLanguage && matchesTask
    })
  }, [datasets, searchQuery, languageFilter, taskFilter])

  // Get unique languages and tasks for filters
  const allLanguages = useMemo(() => [...new Set(datasets.map(d => d.language))].sort(), [datasets])
  const allTasks = useMemo(() => [...new Set(datasets.flatMap(d => d.tasks))].sort(), [datasets])

  // Selected dataset
  const selectedDataset = useMemo(
    () => datasets.find(d => d.id === selectedDatasetId) || null,
    [datasets, selectedDatasetId]
  )

  // Keyboard navigation
  useEffect(() => {
    const handleKeyDown = (e: KeyboardEvent) => {
      // Don't handle if typing in input
      if ((e.target as HTMLElement).tagName === 'INPUT') return

      if (e.key === 'ArrowDown') {
        e.preventDefault()
        if (selectedDatasetId && detailView === 'sample') {
          setSampleListIndex(prev => prev + 1)
        } else {
          setDatasetListIndex(prev => Math.min(prev + 1, filteredDatasets.length - 1))
          const newDataset = filteredDatasets[Math.min(datasetListIndex + 1, filteredDatasets.length - 1)]
          if (newDataset) {
            setSelectedDatasetId(newDataset.id)
            setDetailView('dataset')
          }
        }
      } else if (e.key === 'ArrowUp') {
        e.preventDefault()
        if (selectedDatasetId && detailView === 'sample') {
          setSampleListIndex(prev => Math.max(prev - 1, 0))
        } else {
          setDatasetListIndex(prev => Math.max(prev - 1, 0))
          const newDataset = filteredDatasets[Math.max(datasetListIndex - 1, 0)]
          if (newDataset) {
            setSelectedDatasetId(newDataset.id)
            setDetailView('dataset')
          }
        }
      } else if (e.key === 'Enter' && selectedDatasetId) {
        setDetailView('sample')
        setShowDetailPanel(true)
      } else if (e.key === 'Escape') {
        if (selectedSampleId) {
          setSelectedSampleId(null)
        } else if (detailView === 'sample') {
          setDetailView('dataset')
        }
      } else if (e.key === 'ArrowRight' && selectedDatasetId) {
        setDetailView('sample')
      } else if (e.key === 'ArrowLeft') {
        setDetailView('dataset')
      }
    }

    window.addEventListener('keydown', handleKeyDown)
    return () => window.removeEventListener('keydown', handleKeyDown)
  }, [filteredDatasets, datasetListIndex, selectedDatasetId, detailView, selectedSampleId])

  // Navigate to analysis page with selected gloss
  const handleGlossClick = useCallback((gloss: string) => {
    navigate(`/analysis?gloss=${encodeURIComponent(gloss)}&dataset=${selectedDatasetId}`)
  }, [navigate, selectedDatasetId])

  // Handle dataset selection
  const handleSelectDataset = useCallback((datasetId: string) => {
    setSelectedDatasetId(datasetId)
    setSelectedSampleId(null)
    setSelectedSampleIds(new Set())
    setDetailView('dataset')
    setSampleListIndex(0)
  }, [])

  // Handle sample selection
  const handleSelectSample = useCallback((sampleId: string) => {
    setSelectedSampleId(sampleId)
    setDetailView('sample')
  }, [])

  // Toggle sample in multi-select
  const toggleSampleSelect = useCallback((sampleId: string, e: React.MouseEvent) => {
    e.stopPropagation()
    setSelectedSampleIds(prev => {
      const next = new Set(prev)
      if (next.has(sampleId)) {
        next.delete(sampleId)
      } else {
        next.add(sampleId)
      }
      return next
    })
  }, [])

  // Browse samples in a dataset
  const handleBrowseDataset = useCallback((datasetId: string) => {
    setSelectedDatasetId(datasetId)
    setDetailView('sample')
    setShowDetailPanel(true)
  }, [])

  // Analyze a dataset
  const handleAnalyzeDataset = useCallback((datasetId: string) => {
    navigate(`/analysis?dataset=${datasetId}`)
  }, [navigate])

  // Compare datasets - open comparison modal with the selected dataset
  const handleCompareDatasets = useCallback((datasetId: string) => {
    setComparisonDatasets([datasetId])
    setShowComparison(true)
  }, [])

  // Open comparison modal from header (no pre-selection)
  const handleOpenCompareModal = useCallback(() => {
    setComparisonDatasets([])
    setShowComparison(true)
  }, [])

  // Load dataset for extraction
  const handleLoadForExtraction = useCallback(async (dataset: DatasetDisplay) => {
    try {
      addNotification('info', `Loading ${dataset.name} for extraction...`)

      // Load videos from the dataset
      const response = await api.loadDatasetForExtraction(dataset.name)

      // Set the data source
      setDataSource({
        type: 'dataset',
        datasetId: dataset.id,
        datasetName: dataset.name,
        rootPath: dataset.root,
        videos: response.videos.map(v => ({
          path: v.path,
          name: v.name,
          size_mb: v.size_mb || 0,
        })),
      })

      addNotification('success', `${response.videos.length} videos loaded from ${dataset.name}`)
      navigate('/extract')
    } catch (error) {
      // Fallback: set data source without videos (user can scan manually)
      setDataSource({
        type: 'dataset',
        datasetId: dataset.id,
        datasetName: dataset.name,
        rootPath: dataset.root,
        videos: [],
      })
      addNotification('warning', `Dataset loaded but videos need to be scanned manually`)
      navigate('/extract')
    }
  }, [setDataSource, addNotification, navigate])

  // Open connection wizard for a dataset
  const handleConnectDataset = useCallback((datasetName?: string) => {
    setConnectionWizardDataset(datasetName)
    setShowConnectionWizard(true)
  }, [])

  // Handle connection wizard completion
  const handleConnectionComplete = useCallback(() => {
    setShowConnectionWizard(false)
    setConnectionWizardDataset(undefined)
    refetchConnections()
    refetchDatasets()
    refetchValidation() // Also refresh accessibility status
    addNotification('success', 'Dataset connected successfully')
  }, [refetchConnections, refetchDatasets, refetchValidation, addNotification])

  return (
    <div className="h-[calc(100vh-4rem)] flex flex-col bg-background">
      {/* Header Bar */}
      <div className="flex-shrink-0 border-b bg-muted/30 px-4 py-2">
        <div className="flex items-center justify-between">
          <div className="flex items-center gap-3">
            <Database className="w-5 h-5 text-primary" />
            <h1 className="text-lg font-semibold">Dataset Browser</h1>
            <span className="text-xs text-muted-foreground font-mono">
              {filteredDatasets.length} datasets
            </span>
            {datasetsError && (
              <span className="text-xs text-orange-500 flex items-center gap-1">
                <AlertCircle className="w-3 h-3" />
                Using cached data
              </span>
            )}
          </div>
          <div className="flex items-center gap-2">
            <Tooltip content="Compare datasets">
              <Button
                variant="outline"
                size="sm"
                onClick={handleOpenCompareModal}
                className="h-7 px-3"
              >
                <GitCompare className="w-4 h-4 mr-1" />
                Compare
              </Button>
            </Tooltip>
            <Tooltip content="Refresh datasets (Ctrl+R)">
              <Button
                variant="ghost"
                size="sm"
                onClick={() => refetchDatasets()}
                className="h-7 px-2"
              >
                <RefreshCw className={cn('w-4 h-4', datasetsLoading && 'animate-spin')} />
              </Button>
            </Tooltip>
            <Tooltip content="Toggle detail panel">
              <Button
                variant="ghost"
                size="sm"
                onClick={() => setShowDetailPanel(!showDetailPanel)}
                className="h-7 px-2"
              >
                <Maximize2 className="w-4 h-4" />
              </Button>
            </Tooltip>
          </div>
        </div>
      </div>

      {/* Filter Bar */}
      <div className="flex-shrink-0 border-b px-4 py-2 flex items-center gap-3 bg-background">
        <div className="relative flex-shrink-0 w-64">
          <Search className="absolute left-2.5 top-1/2 -translate-y-1/2 w-4 h-4 text-muted-foreground" />
          <Input
            placeholder="Search datasets..."
            value={searchQuery}
            onChange={(e) => setSearchQuery(e.target.value)}
            className="pl-9 h-8 text-sm font-mono"
          />
        </div>

        <div className="flex items-center gap-2">
          <Filter className="w-4 h-4 text-muted-foreground" />

          <select
            className="h-8 rounded border bg-background px-2 text-sm font-mono focus:outline-none focus:ring-1 focus:ring-primary"
            value={languageFilter}
            onChange={(e) => setLanguageFilter(e.target.value)}
          >
            <option value="all">All Languages</option>
            {allLanguages.map(lang => (
              <option key={lang} value={lang}>{lang}</option>
            ))}
          </select>

          <select
            className="h-8 rounded border bg-background px-2 text-sm font-mono focus:outline-none focus:ring-1 focus:ring-primary"
            value={taskFilter}
            onChange={(e) => setTaskFilter(e.target.value)}
          >
            <option value="all">All Tasks</option>
            {allTasks.map(task => (
              <option key={task} value={task}>{task}</option>
            ))}
          </select>
        </div>

        <div className="flex-1" />

        <div className="text-xs text-muted-foreground font-mono">
          Use arrow keys to navigate
        </div>
      </div>

      {/* Main Content - Split Panel */}
      <div className="flex-1 flex overflow-hidden">
        {/* Dataset Grid */}
        <div
          ref={datasetListRef}
          className={cn(
            'border-r overflow-auto',
            showDetailPanel ? 'w-1/2' : 'w-full'
          )}
        >
          {datasetsLoading ? (
            <div className="p-4">
              <DatasetGridSkeleton />
            </div>
          ) : filteredDatasets.length === 0 ? (
            <div className="flex items-center justify-center h-full text-muted-foreground">
              <div className="text-center">
                <Database className="w-12 h-12 mx-auto mb-3 opacity-30" />
                <p className="text-sm">No datasets match your filters</p>
              </div>
            </div>
          ) : (
            <div className="p-3">
              <DatasetGrid
                datasets={filteredDatasets}
                selectedId={selectedDatasetId}
                onSelect={handleSelectDataset}
                onBrowse={handleBrowseDataset}
                onAnalyze={handleAnalyzeDataset}
                onCompare={handleCompareDatasets}
                onConnect={handleConnectDataset}
              />
            </div>
          )}
        </div>

        {/* Detail Panel */}
        {showDetailPanel && (
          <div className="flex-1 flex flex-col overflow-hidden">
            {selectedDataset ? (
              <DatasetDetailPanel
                dataset={selectedDataset}
                selectedSampleId={selectedSampleId}
                selectedSampleIds={selectedSampleIds}
                onSelectSample={handleSelectSample}
                onToggleSampleSelect={toggleSampleSelect}
                onGlossClick={handleGlossClick}
                onClose={() => setSelectedSampleId(null)}
                onLoadForExtraction={handleLoadForExtraction}
                onAnalyze={() => handleAnalyzeDataset(selectedDataset.id)}
                onCompare={() => handleCompareDatasets(selectedDataset.id)}
                onConnect={() => handleConnectDataset(selectedDataset.name)}
                detailView={detailView}
                setDetailView={setDetailView}
              />
            ) : (
              <div className="flex items-center justify-center h-full text-muted-foreground border-l">
                <div className="text-center">
                  <Database className="w-12 h-12 mx-auto mb-3 opacity-30" />
                  <p className="text-sm">Select a dataset to view details</p>
                  <p className="text-xs mt-1">Use arrow keys or click to navigate</p>
                </div>
              </div>
            )}
          </div>
        )}
      </div>

      {/* Dataset Comparison Modal */}
      <DatasetComparison
        isOpen={showComparison}
        onClose={() => setShowComparison(false)}
        initialDatasets={comparisonDatasets}
        availableDatasets={datasets}
      />

      {/* Dataset Connection Wizard Modal */}
      {showConnectionWizard && (
        <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/50">
          <DatasetConnectionWizard
            initialName={connectionWizardDataset}
            onComplete={handleConnectionComplete}
            onCancel={() => {
              setShowConnectionWizard(false)
              setConnectionWizardDataset(undefined)
            }}
          />
        </div>
      )}
    </div>
  )
}

// Dataset Grid Component
function DatasetGrid({
  datasets,
  selectedId,
  onSelect,
  onBrowse,
  onAnalyze,
  onCompare,
  onConnect,
}: {
  datasets: DatasetDisplay[]
  selectedId: string | null
  onSelect: (id: string) => void
  onBrowse: (id: string) => void
  onAnalyze: (id: string) => void
  onCompare: (id: string) => void
  onConnect: (name: string) => void
}) {
  return (
    <div className="grid grid-cols-1 md:grid-cols-2 xl:grid-cols-3 gap-2">
      {datasets.map((dataset) => (
        <DatasetCard
          key={dataset.id}
          dataset={dataset}
          isSelected={selectedId === dataset.id}
          onSelect={() => onSelect(dataset.id)}
          onBrowse={() => onBrowse(dataset.id)}
          onAnalyze={() => onAnalyze(dataset.id)}
          onCompare={() => onCompare(dataset.id)}
          onConnect={() => onConnect(dataset.name)}
        />
      ))}
    </div>
  )
}

// Dataset Card Component
function DatasetCard({
  dataset,
  isSelected,
  onSelect,
  onBrowse,
  onAnalyze,
  onCompare,
  onConnect,
}: {
  dataset: DatasetDisplay
  isSelected: boolean
  onSelect: () => void
  onBrowse: () => void
  onAnalyze: () => void
  onCompare: () => void
  onConnect: () => void
}) {
  return (
    <div
      className={cn(
        'border rounded p-3 cursor-pointer transition-all',
        'hover:border-primary/50 hover:bg-muted/30',
        isSelected && 'border-primary bg-primary/5 ring-1 ring-primary'
      )}
      onClick={onSelect}
    >
      {/* Header */}
      <div className="flex items-start justify-between mb-2">
        <div className="flex-1 min-w-0">
          <div className="flex items-center gap-2">
            <span className="font-semibold text-sm truncate">{dataset.name}</span>
            <span className="px-1.5 py-0.5 bg-primary/10 text-primary text-xs font-mono rounded">
              {dataset.language}
            </span>
          </div>
          <p className="text-xs text-muted-foreground truncate mt-0.5">
            {dataset.fullName}
          </p>
        </div>
        <ChevronRight className={cn(
          'w-4 h-4 text-muted-foreground flex-shrink-0 transition-transform',
          isSelected && 'rotate-90 text-primary'
        )} />
      </div>

      {/* Stats Grid */}
      <div className="grid grid-cols-4 gap-1 text-xs">
        <div className="text-center p-1.5 bg-muted/50 rounded">
          <div className="font-mono font-medium">{dataset.sampleCount.toLocaleString()}</div>
          <div className="text-muted-foreground text-[10px]">samples</div>
        </div>
        <div className="text-center p-1.5 bg-muted/50 rounded">
          <div className="font-mono font-medium">{dataset.vocabularySize.toLocaleString()}</div>
          <div className="text-muted-foreground text-[10px]">vocab</div>
        </div>
        <div className="text-center p-1.5 bg-muted/50 rounded">
          <div className="font-mono font-medium">{dataset.duration}h</div>
          <div className="text-muted-foreground text-[10px]">hours</div>
        </div>
        <div className="text-center p-1.5 bg-muted/50 rounded">
          <div className="font-mono font-medium">{dataset.signers}</div>
          <div className="text-muted-foreground text-[10px]">signers</div>
        </div>
      </div>

      {/* Task Tags */}
      <div className="flex gap-1 mt-2 flex-wrap">
        {dataset.tasks.map(task => (
          <span
            key={task}
            className={cn(
              'px-1.5 py-0.5 text-[10px] font-medium rounded',
              task === 'isolated' ? 'bg-blue-500/10 text-blue-600' : 'bg-green-500/10 text-green-600'
            )}
          >
            {task}
          </span>
        ))}
        {dataset.hasUnifiedAnnotations && (
          <Tooltip content="Unified annotations available (pre-converted JSON format)">
            <span className="px-1.5 py-0.5 text-[10px] font-medium rounded bg-purple-500/10 text-purple-600 flex items-center gap-0.5">
              <Layers className="w-2.5 h-2.5" />
              unified
            </span>
          </Tooltip>
        )}
        {dataset.isConnected ? (
          <Tooltip content="Dataset paths configured - ready to use">
            <span className="px-1.5 py-0.5 text-[10px] font-medium rounded bg-green-500/10 text-green-600 flex items-center gap-0.5">
              <Database className="w-2.5 h-2.5" />
              connected
            </span>
          </Tooltip>
        ) : (
          <Tooltip content="Click to configure dataset paths">
            <button
              onClick={(e) => { e.stopPropagation(); onConnect() }}
              className="px-1.5 py-0.5 text-[10px] font-medium rounded bg-orange-500/10 text-orange-600 flex items-center gap-0.5 hover:bg-orange-500/20 transition-colors"
            >
              <AlertCircle className="w-2.5 h-2.5" />
              not connected
            </button>
          </Tooltip>
        )}
      </div>

      {/* Quick Actions (shown on hover/select) */}
      {isSelected && (
        <div className="flex gap-1 mt-2 pt-2 border-t">
          {!dataset.isConnected && (
            <Button
              variant="default"
              size="sm"
              className="h-6 px-2 text-xs flex-1"
              onClick={(e) => { e.stopPropagation(); onConnect() }}
            >
              <Database className="w-3 h-3 mr-1" />
              Connect
            </Button>
          )}
          <Button
            variant="ghost"
            size="sm"
            className="h-6 px-2 text-xs flex-1"
            onClick={(e) => { e.stopPropagation(); onBrowse() }}
          >
            <Eye className="w-3 h-3 mr-1" />
            Browse
          </Button>
          <Button
            variant="ghost"
            size="sm"
            className="h-6 px-2 text-xs flex-1"
            onClick={(e) => { e.stopPropagation(); onAnalyze() }}
          >
            <BarChart3 className="w-3 h-3 mr-1" />
            Analyze
          </Button>
          <Button
            variant="ghost"
            size="sm"
            className="h-6 px-2 text-xs flex-1"
            onClick={(e) => { e.stopPropagation(); onCompare() }}
          >
            <GitCompare className="w-3 h-3 mr-1" />
            Compare
          </Button>
        </div>
      )}
    </div>
  )
}

// Dataset Detail Panel
function DatasetDetailPanel({
  dataset,
  selectedSampleId,
  selectedSampleIds,
  onSelectSample,
  onToggleSampleSelect,
  onGlossClick,
  onClose,
  onLoadForExtraction,
  onAnalyze,
  onCompare,
  onConnect,
  detailView,
  setDetailView,
}: {
  dataset: DatasetDisplay
  selectedSampleId: string | null
  selectedSampleIds: Set<string>
  onSelectSample: (id: string) => void
  onToggleSampleSelect: (id: string, e: React.MouseEvent) => void
  onGlossClick: (gloss: string) => void
  onClose: () => void
  onLoadForExtraction: (dataset: DatasetDisplay) => void
  onAnalyze: () => void
  onCompare: () => void
  onConnect: () => void
  detailView: 'dataset' | 'sample' | 'features' | 'annotations'
  setDetailView: (view: 'dataset' | 'sample' | 'features' | 'annotations') => void
}) {
  const [split, setSplit] = useState('all')
  const [page, setPage] = useState(0)
  const [sampleSearch, setSampleSearch] = useState('')
  const limit = 50

  // Fetch samples
  const { data: samplesData, isLoading: samplesLoading } = useQuery({
    queryKey: ['dataset-samples', dataset.id, split, page],
    queryFn: () => api.getDatasetSamples(dataset.id, split, limit, page * limit),
  })

  // Fetch vocabulary
  const { data: vocabulary, isLoading: vocabLoading } = useQuery({
    queryKey: ['dataset-vocabulary', dataset.id],
    queryFn: () => api.getDatasetVocabulary(dataset.id, 200),
  })

  // Fetch sample detail
  const { data: sampleDetail } = useQuery({
    queryKey: ['dataset-sample', dataset.id, selectedSampleId],
    queryFn: () => api.getDatasetSample(dataset.id, selectedSampleId!),
    enabled: !!selectedSampleId,
  })

  // Filter samples by search
  const filteredSamples = useMemo(() => {
    if (!samplesData?.samples) return []
    if (!sampleSearch) return samplesData.samples
    return samplesData.samples.filter(s =>
      s.id.toLowerCase().includes(sampleSearch.toLowerCase())
    )
  }, [samplesData?.samples, sampleSearch])

  const totalPages = samplesData ? Math.ceil(samplesData.total / limit) : 0
  const panelNavigate = useNavigate()
  const { loadInViewer, addRecentItem, loadInSegmenter, addToWorkspace, isInWorkspace } = useAppStore()

  // Handle play sample in viewer
  const handlePlaySampleInViewer = useCallback((sample: SampleDetail) => {
    if (sample.video_path) {
      // Use loadInViewer to set all paths and add to recent items
      loadInViewer(sample.video_path)
      // Add to recent items with dataset context
      addRecentItem({
        type: 'video',
        path: sample.video_path,
        name: sample.id,
        datasetId: dataset.id,
      })
      panelNavigate('/viewer')
    }
  }, [loadInViewer, addRecentItem, panelNavigate, dataset.id])

  // Handle open sample in segmenter for annotation editing
  const handleOpenInSegmenter = useCallback((sample: SampleDetail) => {
    if (sample.video_path) {
      loadInSegmenter(sample.video_path)
      panelNavigate('/segmenter')
    }
  }, [loadInSegmenter, panelNavigate])

  // Handle add sample to workspace
  const handleAddToWorkspace = useCallback((sample: SampleDetail) => {
    if (sample.video_path) {
      addToWorkspace(
        {
          path: sample.video_path,
          name: sample.id,
          size_mb: 0,
        },
        { id: dataset.id, name: dataset.name }
      )
    }
  }, [addToWorkspace, dataset.id, dataset.name])

  // Handle analyze sample glosses
  const handleAnalyzeSampleGlosses = useCallback((sample: SampleDetail) => {
    const firstGloss = sample.glosses[0]
    if (firstGloss) {
      panelNavigate(`/analysis/concordance?dataset=${dataset.id}&gloss=${encodeURIComponent(firstGloss)}`)
    } else {
      panelNavigate(`/analysis?dataset=${dataset.id}`)
    }
  }, [panelNavigate, dataset.id])

  return (
    <div className="flex flex-col h-full">
      {/* Panel Header */}
      <div className="flex-shrink-0 border-b bg-muted/30 px-4 py-2">
        <div className="flex items-center justify-between">
          <div className="flex items-center gap-2">
            <Database className="w-4 h-4 text-primary" />
            <span className="font-semibold text-sm">{dataset.name}</span>
            <span className="text-xs text-muted-foreground font-mono">
              {dataset.fullName}
            </span>
          </div>
          <div className="flex items-center gap-1">
            {!dataset.isConnected && (
              <>
                <Button
                  variant="default"
                  size="sm"
                  onClick={onConnect}
                  className="h-7 px-3 text-xs font-medium"
                >
                  <Database className="w-3 h-3 mr-1" />
                  Connect
                </Button>
                <div className="w-px h-5 bg-border mx-1" />
              </>
            )}
            <Button
              variant={dataset.isConnected ? "default" : "outline"}
              size="sm"
              onClick={() => onLoadForExtraction(dataset)}
              className="h-7 px-3 text-xs font-medium"
              disabled={!dataset.isConnected}
              title={!dataset.isConnected ? "Connect dataset first to enable extraction" : undefined}
            >
              <Zap className="w-3 h-3 mr-1" />
              Extract
            </Button>
            <div className="w-px h-5 bg-border mx-1" />
            <Button
              variant={detailView === 'dataset' ? 'secondary' : 'ghost'}
              size="sm"
              onClick={() => setDetailView('dataset')}
              className="h-7 px-2 text-xs"
            >
              <BarChart3 className="w-3 h-3 mr-1" />
              Stats
            </Button>
            <Button
              variant={detailView === 'sample' ? 'secondary' : 'ghost'}
              size="sm"
              onClick={() => setDetailView('sample')}
              className="h-7 px-2 text-xs"
            >
              <List className="w-3 h-3 mr-1" />
              Samples
            </Button>
            <Button
              variant={detailView === 'features' ? 'secondary' : 'ghost'}
              size="sm"
              onClick={() => setDetailView('features')}
              className="h-7 px-2 text-xs"
            >
              <Layers className="w-3 h-3 mr-1" />
              Features
            </Button>
            {dataset.hasUnifiedAnnotations && (
              <Button
                variant={detailView === 'annotations' ? 'secondary' : 'ghost'}
                size="sm"
                onClick={() => setDetailView('annotations')}
                className="h-7 px-2 text-xs"
              >
                <Layers className="w-3 h-3 mr-1" />
                Annotations
              </Button>
            )}
          </div>
        </div>
      </div>

      {/* Content */}
      <div className="flex-1 overflow-hidden flex">
        {detailView === 'dataset' ? (
          // Dataset Statistics View
          <div className="flex-1 overflow-auto p-4">
            <DatasetStatistics
              dataset={dataset}
              vocabulary={vocabulary}
              vocabLoading={vocabLoading}
              samplesData={samplesData}
              onGlossClick={onGlossClick}
              onStartExtraction={() => onLoadForExtraction(dataset)}
              onAnalyze={onAnalyze}
              onCompare={onCompare}
              onConnect={onConnect}
            />
          </div>
        ) : detailView === 'features' ? (
          // Features View
          <DatasetFeaturesView
            dataset={dataset}
            onLoadForExtraction={() => onLoadForExtraction(dataset)}
          />
        ) : detailView === 'annotations' ? (
          // Unified Annotations View
          <DatasetAnnotationsView
            dataset={dataset}
          />
        ) : (
          // Sample Browser View
          <div className="flex-1 flex overflow-hidden">
            {/* Sample List */}
            <div className="w-1/2 border-r flex flex-col overflow-hidden">
              {/* Sample List Header */}
              <div className="flex-shrink-0 border-b px-3 py-2 bg-muted/20">
                <div className="flex items-center gap-2 mb-2">
                  <div className="relative flex-1">
                    <Search className="absolute left-2 top-1/2 -translate-y-1/2 w-3 h-3 text-muted-foreground" />
                    <Input
                      placeholder="Filter samples..."
                      value={sampleSearch}
                      onChange={(e) => setSampleSearch(e.target.value)}
                      className="pl-7 h-7 text-xs font-mono"
                    />
                  </div>
                  <select
                    className="h-7 rounded border bg-background px-2 text-xs font-mono focus:outline-none focus:ring-1 focus:ring-primary"
                    value={split}
                    onChange={(e) => { setSplit(e.target.value); setPage(0) }}
                  >
                    <option value="all">All Splits</option>
                    <option value="train">Train</option>
                    <option value="val">Val</option>
                    <option value="test">Test</option>
                  </select>
                </div>
                <div className="flex items-center justify-between text-xs text-muted-foreground">
                  <span className="font-mono">
                    {samplesData?.total || 0} samples
                    {selectedSampleIds.size > 0 && ` (${selectedSampleIds.size} selected)`}
                  </span>
                  <div className="flex items-center gap-1">
                    <Button
                      variant="ghost"
                      size="sm"
                      onClick={() => setPage(Math.max(0, page - 1))}
                      disabled={page === 0}
                      className="h-6 w-6 p-0"
                    >
                      <ChevronLeft className="w-3 h-3" />
                    </Button>
                    <span className="font-mono w-20 text-center">
                      {page + 1} / {totalPages || 1}
                    </span>
                    <Button
                      variant="ghost"
                      size="sm"
                      onClick={() => setPage(page + 1)}
                      disabled={page >= totalPages - 1}
                      className="h-6 w-6 p-0"
                    >
                      <ChevronRight className="w-3 h-3" />
                    </Button>
                  </div>
                </div>
              </div>

              {/* Sample List Content */}
              <div className="flex-1 overflow-auto">
                {samplesLoading ? (
                  <SampleListSkeleton />
                ) : samplesData?.error ? (
                  <div className="p-4 text-center text-muted-foreground">
                    <AlertCircle className="w-8 h-8 mx-auto mb-2 opacity-50" />
                    <p className="text-sm">Dataset not available</p>
                    <p className="text-xs mt-1">{samplesData.error}</p>
                  </div>
                ) : filteredSamples.length === 0 ? (
                  <div className="p-4 text-center text-muted-foreground">
                    <FileText className="w-8 h-8 mx-auto mb-2 opacity-50" />
                    <p className="text-sm">No samples found</p>
                  </div>
                ) : (
                  <SampleList
                    samples={filteredSamples}
                    selectedId={selectedSampleId}
                    selectedIds={selectedSampleIds}
                    onSelect={onSelectSample}
                    onToggleSelect={onToggleSampleSelect}
                  />
                )}
              </div>

              {/* Sample List Actions */}
              {selectedSampleIds.size > 0 && (
                <div className="flex-shrink-0 border-t px-3 py-2 bg-muted/20">
                  <div className="flex items-center gap-2">
                    <span className="text-xs text-muted-foreground">
                      {selectedSampleIds.size} selected
                    </span>
                    <div className="flex-1" />
                    <Button variant="outline" size="sm" className="h-6 px-2 text-xs">
                      <Zap className="w-3 h-3 mr-1" />
                      Extract
                    </Button>
                    <Button variant="outline" size="sm" className="h-6 px-2 text-xs">
                      <Download className="w-3 h-3 mr-1" />
                      Export
                    </Button>
                  </div>
                </div>
              )}
            </div>

            {/* Sample Detail */}
            <div className="w-1/2 overflow-auto">
              {selectedSampleId && sampleDetail ? (
                <SampleDetailView
                  sample={sampleDetail}
                  onClose={onClose}
                  onGlossClick={onGlossClick}
                  onPlayInViewer={() => handlePlaySampleInViewer(sampleDetail)}
                  onAnalyze={() => handleAnalyzeSampleGlosses(sampleDetail)}
                  onOpenInSegmenter={() => handleOpenInSegmenter(sampleDetail)}
                  onAddToWorkspace={() => handleAddToWorkspace(sampleDetail)}
                  isInWorkspace={isInWorkspace(sampleDetail.video_path || '')}
                />
              ) : (
                <div className="flex items-center justify-center h-full text-muted-foreground">
                  <div className="text-center">
                    <FileText className="w-10 h-10 mx-auto mb-2 opacity-30" />
                    <p className="text-sm">Select a sample to view details</p>
                  </div>
                </div>
              )}
            </div>
          </div>
        )}
      </div>
    </div>
  )
}

// Dataset Statistics Component
function DatasetStatistics({
  dataset,
  vocabulary,
  vocabLoading,
  samplesData,
  onGlossClick,
  onStartExtraction,
  onAnalyze,
  onCompare,
  onConnect,
}: {
  dataset: DatasetDisplay
  vocabulary: VocabularyStats | undefined
  vocabLoading: boolean
  samplesData: DatasetSamplesResponse | undefined
  onGlossClick: (gloss: string) => void
  onStartExtraction: () => void
  onAnalyze: () => void
  onCompare: () => void
  onConnect: () => void
}) {
  return (
    <div className="space-y-6">
      {/* Full Statistics */}
      <div>
        <h3 className="text-sm font-semibold mb-3 flex items-center gap-2">
          <BarChart3 className="w-4 h-4" />
          Statistics
        </h3>
        <div className="grid grid-cols-2 md:grid-cols-4 gap-3">
          <StatCard
            icon={<Hash className="w-4 h-4" />}
            label="Total Samples"
            value={samplesData?.total || dataset.sampleCount}
          />
          <StatCard
            icon={<Languages className="w-4 h-4" />}
            label="Vocabulary Size"
            value={vocabulary?.vocabulary_size || dataset.vocabularySize}
          />
          <StatCard
            icon={<Clock className="w-4 h-4" />}
            label="Total Hours"
            value={`${dataset.duration}h`}
            isString
          />
          <StatCard
            icon={<User className="w-4 h-4" />}
            label="Signers"
            value={dataset.signers}
          />
          <StatCard
            icon={<Layers className="w-4 h-4" />}
            label="Total Tokens"
            value={vocabulary?.total_tokens || 0}
          />
          <StatCard
            icon={<BarChart3 className="w-4 h-4" />}
            label="Avg Frequency"
            value={vocabulary ? (vocabulary.total_tokens / vocabulary.vocabulary_size).toFixed(1) : '-'}
            isString
          />
        </div>
      </div>

      {/* Vocabulary Preview */}
      <div>
        <h3 className="text-sm font-semibold mb-3 flex items-center gap-2">
          <FileText className="w-4 h-4" />
          Vocabulary Preview
          {vocabulary && (
            <span className="text-xs text-muted-foreground font-normal">
              (top 50 by frequency)
            </span>
          )}
        </h3>
        {vocabLoading ? (
          <div className="grid grid-cols-4 gap-1">
            {[...Array(20)].map((_, i) => (
              <div key={i} className="h-8 bg-muted rounded animate-pulse" />
            ))}
          </div>
        ) : vocabulary?.frequencies ? (
          <div className="flex flex-wrap gap-1 max-h-48 overflow-auto p-2 bg-muted/30 rounded border">
            {Object.entries(vocabulary.frequencies)
              .slice(0, 50)
              .map(([gloss, count]) => (
                <button
                  key={gloss}
                  onClick={() => onGlossClick(gloss)}
                  className="inline-flex items-center gap-1 px-2 py-1 bg-background border rounded text-xs hover:border-primary hover:bg-primary/5 transition-colors"
                >
                  <span className="font-medium truncate max-w-24">{gloss}</span>
                  <span className="text-muted-foreground font-mono">{count as number}</span>
                </button>
              ))}
          </div>
        ) : (
          <div className="text-sm text-muted-foreground p-4 bg-muted/30 rounded border text-center">
            Vocabulary not available for this dataset
          </div>
        )}
      </div>

      {/* Connection Status */}
      {!dataset.isConnected && (
        <div className="p-4 bg-orange-500/10 border border-orange-500/30 rounded">
          <div className="flex items-start gap-3">
            <AlertCircle className="w-5 h-5 text-orange-500 flex-shrink-0 mt-0.5" />
            <div className="flex-1">
              <h4 className="text-sm font-semibold text-orange-700 dark:text-orange-400 mb-1">
                Dataset Not Connected
              </h4>
              <p className="text-xs text-muted-foreground mb-2">
                This dataset needs to be connected before you can use it. Connection tells VLTK where to find the data files on your system.
              </p>
              <div className="text-xs text-muted-foreground mb-3 space-y-1">
                <p className="font-medium">How connection works:</p>
                <ul className="list-disc list-inside space-y-0.5 pl-1">
                  <li><span className="text-orange-600 dark:text-orange-400">Video Path</span> - Directory containing video files (.mp4, .mov, etc.)</li>
                  <li><span className="text-blue-600 dark:text-blue-400">Annotation Path</span> - Optional: ELAN files (.eaf), JSON, or CSV annotations</li>
                  <li><span className="text-green-600 dark:text-green-400">Feature Path</span> - Optional: Pre-extracted features (.h5, .npy files)</li>
                </ul>
                <p className="mt-2 italic">VLTK will scan these directories to discover available files and enable playback, analysis, and extraction.</p>
              </div>
              <Button size="sm" onClick={onConnect}>
                <Database className="w-4 h-4 mr-2" />
                Connect Dataset
              </Button>
            </div>
          </div>
        </div>
      )}

      {/* Actions */}
      <div>
        <h3 className="text-sm font-semibold mb-3 flex items-center gap-2">
          <Settings className="w-4 h-4" />
          Actions
        </h3>
        <div className="flex flex-wrap gap-2">
          {!dataset.isConnected && (
            <Button variant="default" size="sm" onClick={onConnect}>
              <Database className="w-4 h-4 mr-2" />
              Connect Dataset
            </Button>
          )}
          <Button
            variant="outline"
            size="sm"
            onClick={onStartExtraction}
            disabled={!dataset.isConnected}
            title={!dataset.isConnected ? "Connect dataset first" : undefined}
          >
            <Zap className="w-4 h-4 mr-2" />
            Start Extraction
          </Button>
          <Button variant="outline" size="sm" onClick={onCompare}>
            <GitCompare className="w-4 h-4 mr-2" />
            Compare with...
          </Button>
          <Button variant="outline" size="sm" onClick={onAnalyze}>
            <BarChart3 className="w-4 h-4 mr-2" />
            Full Analysis
          </Button>
        </div>
      </div>
    </div>
  )
}

// Stat Card Component
function StatCard({
  icon,
  label,
  value,
  isString = false,
}: {
  icon: React.ReactNode
  label: string
  value: number | string
  isString?: boolean
}) {
  return (
    <div className="p-3 bg-muted/30 rounded border">
      <div className="flex items-center gap-2 text-muted-foreground mb-1">
        {icon}
        <span className="text-xs">{label}</span>
      </div>
      <div className="text-lg font-mono font-semibold">
        {isString ? value : typeof value === 'number' ? value.toLocaleString() : value}
      </div>
    </div>
  )
}

// Sample List Component
function SampleList({
  samples,
  selectedId,
  selectedIds,
  onSelect,
  onToggleSelect,
}: {
  samples: SampleInfo[]
  selectedId: string | null
  selectedIds: Set<string>
  onSelect: (id: string) => void
  onToggleSelect: (id: string, e: React.MouseEvent) => void
}) {
  return (
    <div className="divide-y">
      {samples.map((sample) => (
        <div
          key={sample.id}
          className={cn(
            'flex items-center gap-2 px-3 py-2 cursor-pointer hover:bg-muted/50 transition-colors',
            selectedId === sample.id && 'bg-primary/10'
          )}
          onClick={() => onSelect(sample.id)}
        >
          {/* Checkbox */}
          <button
            onClick={(e) => onToggleSelect(sample.id, e)}
            className="flex-shrink-0"
          >
            {selectedIds.has(sample.id) ? (
              <CheckSquare className="w-4 h-4 text-primary" />
            ) : (
              <Square className="w-4 h-4 text-muted-foreground hover:text-primary" />
            )}
          </button>

          {/* Icon */}
          <div className={cn(
            'flex-shrink-0 w-6 h-6 rounded flex items-center justify-center',
            sample.has_video ? 'bg-blue-500/10 text-blue-500' : 'bg-muted text-muted-foreground'
          )}>
            {sample.has_video ? (
              <Video className="w-3 h-3" />
            ) : (
              <FileText className="w-3 h-3" />
            )}
          </div>

          {/* Sample Info */}
          <div className="flex-1 min-w-0">
            <div className="font-mono text-xs truncate">{sample.id}</div>
            <div className="flex items-center gap-2 text-[10px] text-muted-foreground">
              {sample.signer_id && (
                <span className="flex items-center gap-0.5">
                  <User className="w-2.5 h-2.5" />
                  {sample.signer_id}
                </span>
              )}
              <span>{sample.num_glosses} glosses</span>
              {sample.duration_sec && (
                <span className="flex items-center gap-0.5">
                  <Clock className="w-2.5 h-2.5" />
                  {sample.duration_sec.toFixed(1)}s
                </span>
              )}
            </div>
          </div>

          {/* Arrow */}
          <ChevronRight className={cn(
            'w-3 h-3 text-muted-foreground flex-shrink-0',
            selectedId === sample.id && 'text-primary'
          )} />
        </div>
      ))}
    </div>
  )
}

// Sample Detail View Component
function SampleDetailView({
  sample,
  onClose,
  onGlossClick,
  onPlayInViewer,
  onAnalyze,
  onOpenInSegmenter,
  onAddToWorkspace,
  isInWorkspace,
}: {
  sample: SampleDetail
  onClose: () => void
  onGlossClick: (gloss: string) => void
  onPlayInViewer?: () => void
  onAnalyze?: () => void
  onOpenInSegmenter?: () => void
  onAddToWorkspace?: () => void
  isInWorkspace?: boolean
}) {
  const [selectedSegment, setSelectedSegment] = useState<Segment | null>(null)
  const [isPlaying, setIsPlaying] = useState(false)
  const videoRef = useRef<HTMLVideoElement>(null)

  const handlePlayPause = () => {
    if (videoRef.current) {
      if (isPlaying) {
        videoRef.current.pause()
      } else {
        videoRef.current.play()
      }
      setIsPlaying(!isPlaying)
    }
  }

  const handleSegmentClick = (segment: Segment) => {
    setSelectedSegment(segment)
    if (videoRef.current && sample.has_video) {
      videoRef.current.currentTime = segment.start
    }
  }

  return (
    <div className="flex flex-col h-full">
      {/* Header */}
      <div className="flex-shrink-0 border-b px-3 py-2 bg-muted/20">
        <div className="flex items-center justify-between">
          <div className="flex items-center gap-2">
            <FileText className="w-4 h-4 text-primary" />
            <span className="font-mono text-sm font-medium truncate">{sample.id}</span>
          </div>
          <Button variant="ghost" size="sm" onClick={onClose} className="h-6 w-6 p-0">
            <X className="w-4 h-4" />
          </Button>
        </div>
        {sample.signer_id && (
          <div className="flex items-center gap-1 text-xs text-muted-foreground mt-1">
            <User className="w-3 h-3" />
            Signer: {sample.signer_id}
          </div>
        )}
      </div>

      {/* Content */}
      <div className="flex-1 overflow-auto p-3 space-y-4">
        {/* Video Player */}
        {sample.has_video && sample.video_path && (
          <div className="relative">
            <div className="aspect-video bg-black rounded overflow-hidden">
              <video
                ref={videoRef}
                src={api.getVideoStreamUrl(sample.video_path)}
                className="w-full h-full object-contain"
                onPlay={() => setIsPlaying(true)}
                onPause={() => setIsPlaying(false)}
              />
            </div>
            <div className="absolute bottom-2 left-2 right-2 flex items-center gap-2">
              <Button
                variant="secondary"
                size="sm"
                onClick={handlePlayPause}
                className="h-7 px-2"
              >
                {isPlaying ? <Pause className="w-3 h-3" /> : <Play className="w-3 h-3" />}
              </Button>
            </div>
          </div>
        )}

        {/* Annotation Timeline (visual representation) */}
        {sample.segments.length > 0 && (
          <div>
            <h4 className="text-xs font-semibold mb-2 flex items-center gap-1">
              <Layers className="w-3 h-3" />
              Annotation Timeline
            </h4>
            <div className="h-8 bg-muted rounded relative overflow-hidden">
              {sample.segments.slice(0, 50).map((segment, i) => {
                const maxTime = Math.max(...sample.segments.map(s => s.end))
                const left = (segment.start / maxTime) * 100
                const width = ((segment.end - segment.start) / maxTime) * 100
                return (
                  <Tooltip key={i} content={`${segment.label || '(no label)'}: ${formatTime(segment.start)} - ${formatTime(segment.end)}`}>
                    <div
                      className={cn(
                        'absolute top-1 bottom-1 rounded cursor-pointer transition-opacity',
                        'bg-primary/60 hover:bg-primary',
                        selectedSegment === segment && 'ring-2 ring-primary ring-offset-1'
                      )}
                      style={{ left: `${left}%`, width: `${Math.max(width, 0.5)}%` }}
                      onClick={() => handleSegmentClick(segment)}
                    />
                  </Tooltip>
                )
              })}
            </div>
          </div>
        )}

        {/* Gloss List */}
        <div>
          <h4 className="text-xs font-semibold mb-2 flex items-center justify-between">
            <span className="flex items-center gap-1">
              <FileText className="w-3 h-3" />
              Glosses ({sample.num_total_glosses})
            </span>
            <span className="text-muted-foreground font-normal">Click to analyze</span>
          </h4>
          <div className="flex flex-wrap gap-1 p-2 bg-muted/30 rounded border max-h-24 overflow-auto">
            {sample.glosses.slice(0, 100).map((gloss, i) => (
              <button
                key={i}
                onClick={() => onGlossClick(gloss)}
                className="px-1.5 py-0.5 bg-primary/10 text-primary text-xs rounded hover:bg-primary/20 transition-colors font-mono"
              >
                {gloss}
              </button>
            ))}
            {sample.glosses.length > 100 && (
              <span className="text-xs text-muted-foreground">+{sample.num_total_glosses - 100} more</span>
            )}
          </div>
        </div>

        {/* Segment List with Timing */}
        <div>
          <h4 className="text-xs font-semibold mb-2 flex items-center gap-1">
            <Clock className="w-3 h-3" />
            Segments ({sample.num_total_segments})
          </h4>
          <div className="border rounded overflow-hidden">
            <div className="max-h-48 overflow-auto divide-y">
              {sample.segments.slice(0, 100).map((segment, i) => (
                <div
                  key={i}
                  className={cn(
                    'flex items-center gap-2 px-2 py-1.5 text-xs cursor-pointer hover:bg-muted/50 transition-colors',
                    selectedSegment === segment && 'bg-primary/10'
                  )}
                  onClick={() => handleSegmentClick(segment)}
                >
                  <span className="font-mono text-muted-foreground w-24 flex-shrink-0">
                    {formatTime(segment.start)} - {formatTime(segment.end)}
                  </span>
                  <span className="font-medium truncate flex-1">
                    {segment.label || '(no label)'}
                  </span>
                  <span className="text-muted-foreground text-[10px] flex-shrink-0">
                    {segment.tier}
                  </span>
                </div>
              ))}
            </div>
          </div>
          {sample.segments.length > 100 && (
            <p className="text-xs text-muted-foreground mt-1 text-center">
              +{sample.num_total_segments - 100} more segments
            </p>
          )}
        </div>

        {/* Selected Segment Detail */}
        {selectedSegment && (
          <div className="p-3 bg-primary/5 border border-primary/30 rounded">
            <h4 className="text-xs font-semibold mb-2">Selected Segment</h4>
            <div className="grid grid-cols-2 gap-2 text-xs">
              <div>
                <span className="text-muted-foreground">Label:</span>
                {selectedSegment.label ? (
                  <button
                    className="ml-1 font-medium text-primary hover:underline"
                    onClick={() => onGlossClick(selectedSegment.label!)}
                  >
                    {selectedSegment.label}
                  </button>
                ) : (
                  <span className="ml-1 font-medium">(none)</span>
                )}
              </div>
              <div>
                <span className="text-muted-foreground">Tier:</span>
                <span className="ml-1 font-mono">{selectedSegment.tier}</span>
              </div>
              <div>
                <span className="text-muted-foreground">Duration:</span>
                <span className="ml-1 font-mono">{(selectedSegment.end - selectedSegment.start).toFixed(3)}s</span>
              </div>
              {selectedSegment.confidence !== undefined && (
                <div>
                  <span className="text-muted-foreground">Confidence:</span>
                  <span className="ml-1 font-mono">{(selectedSegment.confidence * 100).toFixed(1)}%</span>
                </div>
              )}
            </div>
            {sample.has_video && (
              <Button variant="outline" size="sm" className="mt-2 h-6 text-xs" onClick={handlePlayPause}>
                <Play className="w-3 h-3 mr-1" />
                Play Segment
              </Button>
            )}
          </div>
        )}

        {/* Metadata */}
        {Object.keys(sample.metadata).length > 0 && (
          <div>
            <h4 className="text-xs font-semibold mb-2 flex items-center gap-1">
              <Settings className="w-3 h-3" />
              Metadata
            </h4>
            <pre className="text-xs font-mono bg-muted/50 p-2 rounded border overflow-auto max-h-32">
              {JSON.stringify(sample.metadata, null, 2)}
            </pre>
          </div>
        )}

        {/* Actions */}
        <div className="flex gap-2 pt-2 border-t">
          <Button
            variant={isInWorkspace ? "secondary" : "outline"}
            size="sm"
            className="flex-1 h-7 text-xs"
            onClick={onAddToWorkspace}
            disabled={!sample.has_video || isInWorkspace}
            title={isInWorkspace ? "Already in workspace" : "Add video to workspace for use across tools"}
          >
            <FolderPlus className="w-3 h-3 mr-1" />
            {isInWorkspace ? 'In Workspace' : 'Add to Workspace'}
          </Button>
        </div>
        <div className="flex gap-2 pt-1">
          <Button
            variant="outline"
            size="sm"
            className="flex-1 h-7 text-xs"
            onClick={onPlayInViewer}
            disabled={!sample.has_video}
            title="Open in full viewer with pose overlay support"
          >
            <ExternalLink className="w-3 h-3 mr-1" />
            Viewer
          </Button>
          <Button
            variant="outline"
            size="sm"
            className="flex-1 h-7 text-xs"
            onClick={onOpenInSegmenter}
            disabled={!sample.has_video}
            title="Open in Segmenter for annotation editing"
          >
            <Scissors className="w-3 h-3 mr-1" />
            Segmenter
          </Button>
          <Button
            variant="outline"
            size="sm"
            className="flex-1 h-7 text-xs"
            onClick={onAnalyze}
          >
            <BarChart3 className="w-3 h-3 mr-1" />
            Analyze
          </Button>
        </div>
      </div>
    </div>
  )
}

// Dataset Annotations View Component - Shows unified annotations for datasets
function DatasetAnnotationsView({
  dataset,
}: {
  dataset: DatasetDisplay
}) {
  const navigate = useNavigate()
  const { loadInViewer, loadInSegmenter, addToWorkspace, isInWorkspace } = useAppStore()

  // Selection state
  const [selectedSampleId, setSelectedSampleId] = useState<string | null>(null)
  const [selectedSegment, setSelectedSegment] = useState<Segment | undefined>()

  // Filter/pagination state
  const [annotationSearch, setAnnotationSearch] = useState('')
  const [annotationSplit, setAnnotationSplit] = useState<string>('all')
  const [annotationPage, setAnnotationPage] = useState(0)
  const [minConfidence, setMinConfidence] = useState(0)

  // Playback state
  const [currentTime, setCurrentTime] = useState(0)
  const [isPlaying, setIsPlaying] = useState(false)
  const [duration, setDuration] = useState(0)

  const limit = 50

  // Fetch samples for this dataset's unified annotations
  const { data: samplesResponse, isLoading: samplesLoading } = useAnnotationSamples(
    dataset.id,
    { split: annotationSplit !== 'all' ? annotationSplit : undefined, limit, offset: annotationPage * limit, enabled: dataset.hasUnifiedAnnotations === true }
  )

  // Fetch selected sample details
  const { data: sampleData, isLoading: sampleLoading } = useAnnotationSample(
    dataset.id,
    selectedSampleId || '',
    !!selectedSampleId
  )

  // Filter samples by search
  const filteredSamples = useMemo(() => {
    if (!samplesResponse?.samples) return []
    if (!annotationSearch) return samplesResponse.samples
    const query = annotationSearch.toLowerCase()
    return samplesResponse.samples.filter((s: { sample_id: string }) =>
      s.sample_id.toLowerCase().includes(query)
    )
  }, [samplesResponse?.samples, annotationSearch])

  const totalPages = samplesResponse ? Math.ceil(samplesResponse.total / limit) : 0

  // Handlers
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
    if (sampleData?.video_relative_path && dataset.root) {
      const videoPath = `${dataset.root}/${sampleData.video_relative_path}`
      loadInViewer(videoPath)
      navigate('/viewer')
    }
  }, [sampleData, dataset.root, loadInViewer, navigate])

  const handleOpenInSegmenter = useCallback(() => {
    if (sampleData?.video_relative_path && dataset.root) {
      const videoPath = `${dataset.root}/${sampleData.video_relative_path}`
      loadInSegmenter(videoPath)
      navigate('/segmenter')
    }
  }, [sampleData, dataset.root, loadInSegmenter, navigate])

  const handleAddToWorkspace = useCallback(() => {
    if (sampleData?.video_relative_path && dataset.root) {
      const videoPath = `${dataset.root}/${sampleData.video_relative_path}`
      addToWorkspace(
        {
          path: videoPath,
          name: sampleData.sample_id,
          size_mb: 0,
        },
        { id: dataset.id, name: dataset.name }
      )
    }
  }, [sampleData, dataset, addToWorkspace])

  // Check if current video is in workspace
  const videoPath = sampleData?.video_relative_path && dataset.root
    ? `${dataset.root}/${sampleData.video_relative_path}`
    : ''
  const videoInWorkspace = isInWorkspace(videoPath)

  if (!dataset.hasUnifiedAnnotations) {
    return (
      <div className="flex-1 flex items-center justify-center text-muted-foreground">
        <div className="text-center">
          <Layers className="w-12 h-12 mx-auto mb-3 opacity-30" />
          <p className="text-sm">No unified annotations available for this dataset</p>
          <p className="text-xs mt-1">Convert ELAN files to unified format to enable this view</p>
        </div>
      </div>
    )
  }

  return (
    <div className="flex-1 flex overflow-hidden">
      {/* Sample List */}
      <div className="w-80 border-r flex flex-col overflow-hidden">
        {/* Sample List Header */}
        <div className="flex-shrink-0 border-b px-3 py-2 bg-muted/20">
          <div className="flex items-center gap-2 mb-2">
            <div className="relative flex-1">
              <Search className="absolute left-2 top-1/2 -translate-y-1/2 w-3 h-3 text-muted-foreground" />
              <Input
                placeholder="Filter samples..."
                value={annotationSearch}
                onChange={(e) => setAnnotationSearch(e.target.value)}
                className="pl-7 h-7 text-xs font-mono"
              />
            </div>
            <select
              className="h-7 rounded border bg-background px-2 text-xs font-mono focus:outline-none focus:ring-1 focus:ring-primary"
              value={annotationSplit}
              onChange={(e) => { setAnnotationSplit(e.target.value); setAnnotationPage(0) }}
            >
              <option value="all">All Splits</option>
              <option value="train">Train</option>
              <option value="val">Val</option>
              <option value="test">Test</option>
            </select>
          </div>
          <div className="flex items-center justify-between text-xs text-muted-foreground">
            <span className="font-mono">
              {samplesResponse?.total || 0} annotated samples
            </span>
          </div>
        </div>

        {/* Sample List Content */}
        <div className="flex-1 overflow-auto">
          {samplesLoading ? (
            <div className="p-4 text-center text-sm text-muted-foreground">
              Loading samples...
            </div>
          ) : filteredSamples.length === 0 ? (
            <div className="p-4 text-center text-sm text-muted-foreground">
              <FileText className="w-8 h-8 mx-auto mb-2 opacity-50" />
              No samples found
            </div>
          ) : (
            <div className="divide-y">
              {filteredSamples.map((sample: { sample_id: string; num_segments: number; duration_sec?: number; signer_id?: string }) => (
                <button
                  key={sample.sample_id}
                  className={cn(
                    'w-full flex items-center gap-2 px-3 py-2 text-left hover:bg-muted/50 transition-colors',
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
              ))}
            </div>
          )}
        </div>

        {/* Pagination */}
        {totalPages > 1 && (
          <div className="flex-shrink-0 border-t px-3 py-2 flex items-center justify-between">
            <Button
              variant="ghost"
              size="sm"
              onClick={() => setAnnotationPage(Math.max(0, annotationPage - 1))}
              disabled={annotationPage === 0}
              className="h-6 px-2"
            >
              <ChevronLeft className="w-3 h-3" />
            </Button>
            <span className="text-xs font-mono">
              {annotationPage + 1} / {totalPages}
            </span>
            <Button
              variant="ghost"
              size="sm"
              onClick={() => setAnnotationPage(annotationPage + 1)}
              disabled={annotationPage >= totalPages - 1}
              className="h-6 px-2"
            >
              <ChevronRight className="w-3 h-3" />
            </Button>
          </div>
        )}
      </div>

      {/* Sample Viewer */}
      <div className="flex-1 flex flex-col overflow-hidden">
        {sampleData ? (
          <>
            {/* Sample header */}
            <div className="flex-shrink-0 border-b px-4 py-2 bg-muted/30">
              <div className="flex items-center justify-between">
                <div>
                  <h2 className="font-mono text-sm font-medium">{sampleData.sample_id}</h2>
                  <div className="flex items-center gap-3 text-xs text-muted-foreground mt-0.5">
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
                    <span>{sampleData.segments?.length || 0} segments</span>
                    <span>{sampleData.tiers?.length || 0} tiers</span>
                  </div>
                </div>
                <div className="flex items-center gap-2">
                  {sampleData.video_relative_path && (
                    <>
                      <Button
                        variant={videoInWorkspace ? "secondary" : "outline"}
                        size="sm"
                        onClick={handleAddToWorkspace}
                        disabled={videoInWorkspace}
                        title={videoInWorkspace ? "Already in workspace" : "Add to workspace"}
                      >
                        <FolderPlus className="w-3 h-3 mr-1" />
                        {videoInWorkspace ? 'In Workspace' : 'Add'}
                      </Button>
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
              {sampleData.video_relative_path && dataset.root && (
                <div className="aspect-video bg-black max-h-64 rounded overflow-hidden">
                  <VideoPlayer
                    src={api.getVideoStreamUrl(`${dataset.root}/${sampleData.video_relative_path}`)}
                    currentTime={currentTime}
                    isPlaying={isPlaying}
                    onTimeUpdate={setCurrentTime}
                    onPlayPause={setIsPlaying}
                    onDurationChange={setDuration}
                    className="w-full h-full object-contain"
                  />
                </div>
              )}

              {/* Multi-tier timeline */}
              {sampleData.segments && sampleData.segments.length > 0 && (
                <div>
                  <h4 className="text-xs font-semibold mb-2 flex items-center gap-2">
                    <Layers className="w-3 h-3" />
                    ANNOTATION TIMELINE
                    {sampleData.tiers && (
                      <span className="text-muted-foreground font-normal ml-2">
                        {sampleData.tiers.join(', ')}
                      </span>
                    )}
                  </h4>
                  <MultiTierTimeline
                    duration={sampleData.duration_sec || duration || Math.max(...sampleData.segments.map((s: Segment) => s.end), 1)}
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
              )}

              {/* Selected segment details */}
              {selectedSegment && (
                <div className="p-3 bg-primary/5 border border-primary/30 rounded">
                  <h4 className="text-xs font-semibold mb-2">Selected Segment</h4>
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
                </div>
              )}
            </div>
          </>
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
              <FileText className="w-12 h-12 mx-auto mb-3 opacity-30" />
              <p className="text-sm">Select a sample to view annotations</p>
            </div>
          </div>
        )}
      </div>
    </div>
  )
}

// Dataset Features View Component
function DatasetFeaturesView({
  dataset,
  onLoadForExtraction,
}: {
  dataset: DatasetDisplay
  onLoadForExtraction: () => void
}) {
  const [showConnectionWizard, setShowConnectionWizard] = useState(false)
  const [showExtractionPlan, setShowExtractionPlan] = useState(false)
  const [targetFeatures, setTargetFeatures] = useState<string[]>([])
  const { addNotification } = useAppStore()

  // Fetch feature config for this dataset
  const { data: featureConfig, isLoading: configLoading, refetch: refetchConfig } = useQuery({
    queryKey: ['featureConfig', dataset.id],
    queryFn: () => api.getFeatureConfig(dataset.id),
  })

  // Fetch feature summary
  const { data: featureSummary } = useQuery({
    queryKey: ['featureSummary', dataset.id],
    queryFn: () => api.getFeatureSummary(dataset.id),
    enabled: !!featureConfig,
  })

  const handleConnectionComplete = (_config: FeatureConnectionConfig) => {
    setShowConnectionWizard(false)
    refetchConfig()
    addNotification('success', `Features connected for ${dataset.name}`)
  }

  const handleExtractClick = (_sampleIds: string[], featureTypes: string[]) => {
    setTargetFeatures(featureTypes.length > 0 ? featureTypes : ['segments'])
    setShowExtractionPlan(true)
  }

  if (showConnectionWizard) {
    return (
      <div className="flex-1 overflow-auto p-4">
        <FeatureConnectionWizard
          datasetName={dataset.id}
          onComplete={handleConnectionComplete}
          onCancel={() => setShowConnectionWizard(false)}
        />
      </div>
    )
  }

  if (showExtractionPlan) {
    return (
      <div className="flex-1 overflow-auto p-4">
        <ExtractionPlanPreview
          datasetName={dataset.id}
          targetFeatures={targetFeatures}
          onClose={() => setShowExtractionPlan(false)}
          onJobStarted={(jobId) => {
            addNotification('info', `Extraction job started: ${jobId}`)
            setShowExtractionPlan(false)
          }}
        />
      </div>
    )
  }

  // No feature config yet - show connect button with explanatory text
  if (!featureConfig && !configLoading) {
    return (
      <div className="flex-1 flex items-center justify-center">
        <div className="text-center p-8 max-w-lg">
          <Layers className="w-12 h-12 mx-auto mb-4 text-muted-foreground opacity-50" />
          <h3 className="text-lg font-semibold mb-2">No Features Connected</h3>
          <p className="text-sm text-muted-foreground mb-6">
            Features are pre-extracted pose data (hand shapes, body poses) from videos.
            You can connect existing features or extract new ones.
          </p>

          {/* Explanatory cards */}
          <div className="text-left bg-muted/30 rounded-lg p-4 mb-6 text-xs space-y-3">
            <div className="flex items-start gap-3">
              <div className="p-1.5 bg-purple-500/10 rounded">
                <Layers className="w-4 h-4 text-purple-500" />
              </div>
              <div>
                <div className="font-semibold mb-0.5">Connect Features</div>
                <div className="text-muted-foreground">
                  Link to an existing directory of pre-extracted features (e.g., from the research network).
                  Use this if features have already been extracted for this dataset.
                </div>
              </div>
            </div>
            <div className="flex items-start gap-3">
              <div className="p-1.5 bg-orange-500/10 rounded">
                <Zap className="w-4 h-4 text-orange-500" />
              </div>
              <div>
                <div className="font-semibold mb-0.5">Extract New</div>
                <div className="text-muted-foreground">
                  Run the extraction pipeline on dataset videos to create new features.
                  Use this to extract pose data using MediaPipe, WiLoR, or SMPL-X.
                </div>
              </div>
            </div>
          </div>

          <div className="flex gap-2 justify-center">
            <Button onClick={() => setShowConnectionWizard(true)}>
              <Layers className="w-4 h-4 mr-2" />
              Connect Features
            </Button>
            <Button variant="outline" onClick={onLoadForExtraction}>
              <Zap className="w-4 h-4 mr-2" />
              Extract New
            </Button>
          </div>
        </div>
      </div>
    )
  }

  return (
    <div className="flex-1 overflow-auto p-4 space-y-4">
      {/* Feature Summary Cards */}
      {featureSummary && (
        <div className="grid grid-cols-2 md:grid-cols-4 gap-3">
          <div className="p-3 bg-muted/30 rounded border">
            <div className="text-xs text-muted-foreground mb-1">Total Samples</div>
            <div className="text-lg font-mono font-semibold">
              {featureSummary.total_samples.toLocaleString()}
            </div>
          </div>
          {['wilor', 'smpl', 'mediapipe', 'segments'].map(ft => (
            <div key={ft} className="p-3 bg-muted/30 rounded border">
              <div className="text-xs text-muted-foreground mb-1 capitalize">{ft}</div>
              <div className="text-lg font-mono font-semibold">
                {(featureSummary.feature_counts[ft] || 0).toLocaleString()}
                <span className="text-xs text-muted-foreground ml-1">
                  ({featureSummary.total_samples > 0
                    ? Math.round(((featureSummary.feature_counts[ft] || 0) / featureSummary.total_samples) * 100)
                    : 0}%)
                </span>
              </div>
            </div>
          ))}
        </div>
      )}

      {/* Feature Connection Info */}
      {featureConfig && (
        <div className="p-3 bg-muted/30 rounded border">
          <div className="flex items-center justify-between mb-2">
            <h4 className="text-xs font-semibold flex items-center gap-2">
              <Layers className="w-4 h-4" />
              Connected Sources
            </h4>
            <Button
              variant="ghost"
              size="sm"
              className="h-6 px-2 text-xs"
              onClick={() => setShowConnectionWizard(true)}
            >
              <Settings className="w-3 h-3 mr-1" />
              Edit
            </Button>
          </div>
          <div className="space-y-1">
            {featureConfig.feature_sources.map((source, i) => (
              <div key={i} className="text-xs font-mono text-muted-foreground truncate">
                {source.path}
              </div>
            ))}
          </div>
          {featureConfig.last_scan && (
            <div className="text-[10px] text-muted-foreground mt-2">
              Last scan: {new Date(featureConfig.last_scan).toLocaleString()}
            </div>
          )}
        </div>
      )}

      {/* Feature Availability Matrix */}
      {featureConfig && (
        <FeatureAvailabilityMatrix
          datasetName={dataset.id}
          onExtractClick={handleExtractClick}
        />
      )}

      {/* Quick Actions */}
      <div className="flex gap-2">
        <Button variant="outline" size="sm" onClick={() => setShowConnectionWizard(true)}>
          <Layers className="w-4 h-4 mr-2" />
          {featureConfig ? 'Add Source' : 'Connect Features'}
        </Button>
        <Button
          variant="outline"
          size="sm"
          onClick={() => handleExtractClick([], ['segments'])}
          disabled={!featureConfig}
        >
          <Download className="w-4 h-4 mr-2" />
          Extract Segments
        </Button>
        <Button variant="outline" size="sm" onClick={onLoadForExtraction}>
          <Zap className="w-4 h-4 mr-2" />
          Full Extraction
        </Button>
      </div>
    </div>
  )
}

// Skeleton Components
function DatasetGridSkeleton() {
  return (
    <div className="grid grid-cols-1 md:grid-cols-2 xl:grid-cols-3 gap-2">
      {[...Array(9)].map((_, i) => (
        <div key={i} className="border rounded p-3 animate-pulse">
          <div className="flex items-start justify-between mb-2">
            <div className="flex-1">
              <div className="h-4 bg-muted rounded w-20 mb-1" />
              <div className="h-3 bg-muted rounded w-32" />
            </div>
          </div>
          <div className="grid grid-cols-4 gap-1">
            {[1, 2, 3, 4].map((j) => (
              <div key={j} className="h-10 bg-muted rounded" />
            ))}
          </div>
        </div>
      ))}
    </div>
  )
}

function SampleListSkeleton() {
  return (
    <div className="divide-y">
      {[...Array(10)].map((_, i) => (
        <div key={i} className="flex items-center gap-2 px-3 py-2 animate-pulse">
          <div className="w-4 h-4 bg-muted rounded" />
          <div className="w-6 h-6 bg-muted rounded" />
          <div className="flex-1">
            <div className="h-3 bg-muted rounded w-24 mb-1" />
            <div className="h-2 bg-muted rounded w-32" />
          </div>
        </div>
      ))}
    </div>
  )
}
