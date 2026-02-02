import { useState, useCallback, useEffect, useMemo } from 'react'
import { useNavigate } from 'react-router-dom'
import { useQuery } from '@tanstack/react-query'
import {
  Database,
  FileVideo,
  FolderOpen,
  Upload,
  CheckCircle,
  Clock,
  HardDrive,
  Film,
  Eye,
  RefreshCw,
  Folder,
  Activity,
  Hand,
  Box,
  Layers,
  AlertCircle,
  Search,
  Play,
  X,
  Loader2,
  Settings,
  User,
  Zap,
  Scissors,
} from 'lucide-react'
import { Button } from '@/components/ui/Button'
import { Input } from '@/components/ui/Input'
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/Card'
import { Progress } from '@/components/ui/Progress'
import { Tooltip } from '@/components/ui/Tooltip'
import { DataSourceSelector } from '@/components/DataSourceSelector'
import { useAppStore } from '@/stores/appStore'
import { formatFileSize, formatDuration, cn } from '@/lib/utils'
import * as api from '@/api'

// ============================================================================
// Types
// ============================================================================

interface FeatureFile {
  type: 'mediapipe' | 'wilor' | 'nlf' | 'smpl' | 'segments' | 'angles' | 'hamer'
  path: string
  exists: boolean
}

interface VideoFeatureEntry {
  videoName: string
  videoPath?: string
  features: FeatureFile[]
  hasMediaPipe: boolean
  hasWilor: boolean
  hasNlf: boolean
  hasSegments: boolean
  featureCount: number
}

type ViewMode = 'source' | 'workspace'

// ============================================================================
// Feature type configurations
// ============================================================================

const FEATURE_TYPES = {
  mediapipe: {
    label: 'MediaPipe',
    shortLabel: 'MP',
    icon: User,
    color: 'text-blue-500',
    bgColor: 'bg-blue-500/10',
    borderColor: 'border-blue-500/30',
    description: '2D pose landmarks',
  },
  wilor: {
    label: 'WiLoR',
    shortLabel: 'WL',
    icon: Hand,
    color: 'text-purple-500',
    bgColor: 'bg-purple-500/10',
    borderColor: 'border-purple-500/30',
    description: '3D MANO hand mesh',
  },
  nlf: {
    label: 'NLF',
    shortLabel: 'NLF',
    icon: Box,
    color: 'text-green-500',
    bgColor: 'bg-green-500/10',
    borderColor: 'border-green-500/30',
    description: 'SMPL-X body mesh',
  },
  smpl: {
    label: 'SMPL',
    shortLabel: 'SM',
    icon: Box,
    color: 'text-emerald-500',
    bgColor: 'bg-emerald-500/10',
    borderColor: 'border-emerald-500/30',
    description: 'SMPL body model',
  },
  segments: {
    label: 'Segments',
    shortLabel: 'SG',
    icon: Layers,
    color: 'text-orange-500',
    bgColor: 'bg-orange-500/10',
    borderColor: 'border-orange-500/30',
    description: 'Sign boundaries',
  },
  angles: {
    label: 'Angles',
    shortLabel: 'AG',
    icon: Activity,
    color: 'text-cyan-500',
    bgColor: 'bg-cyan-500/10',
    borderColor: 'border-cyan-500/30',
    description: 'Joint angles',
  },
  hamer: {
    label: 'HaMeR',
    shortLabel: 'HM',
    icon: Hand,
    color: 'text-pink-500',
    bgColor: 'bg-pink-500/10',
    borderColor: 'border-pink-500/30',
    description: 'HaMeR hand features',
  },
} as const

type FeatureType = keyof typeof FEATURE_TYPES

// ============================================================================
// Main Component
// ============================================================================

export function Data() {
  const navigate = useNavigate()
  const {
    dataSource,
    clearDataSource,
    outputPath,
    setOutputPath,
    setCurrentVideoPath,
    setCurrentPosePath,
    setCurrentSegmentsPath,
    addExtractedFeatures,
    addNotification,
    loadInSegmenter,
  } = useAppStore()

  // Local state
  const [viewMode, setViewMode] = useState<ViewMode>('workspace')
  const [featureScanPath, setFeatureScanPath] = useState(outputPath || '')
  const [searchQuery, setSearchQuery] = useState('')
  const [selectedFeatureTypes, setSelectedFeatureTypes] = useState<Set<FeatureType>>(new Set())
  const [selectedVideo, setSelectedVideo] = useState<VideoFeatureEntry | null>(null)
  const [isScanning, setIsScanning] = useState(false)
  const [scannedFeatures, setScannedFeatures] = useState<Record<string, Record<string, string>>>({})

  // Sync feature scan path with output path
  useEffect(() => {
    if (outputPath && !featureScanPath) {
      setFeatureScanPath(outputPath)
    }
  }, [outputPath])

  // Auto-scan when path changes
  const { data: scanResult, refetch: refetchScan, isLoading: isScanLoading } = useQuery({
    queryKey: ['feature-scan', featureScanPath],
    queryFn: () => api.scanFeatureDirectory(featureScanPath),
    enabled: !!featureScanPath && featureScanPath.length > 3,
    staleTime: 30000, // 30 seconds
    retry: false,
  })

  // Update scanned features when scan completes
  useEffect(() => {
    if (scanResult?.features) {
      setScannedFeatures(scanResult.features)
    }
  }, [scanResult])

  // Detect features for current data source videos
  const { data: detectedFeatures, refetch: refetchDetection, isLoading: isDetecting } = useQuery({
    queryKey: ['feature-detect', dataSource.videos.map(v => v.path), featureScanPath],
    queryFn: () => api.detectFeatures(
      dataSource.videos.map(v => v.path),
      featureScanPath || undefined
    ),
    enabled: dataSource.type !== 'none' && dataSource.videos.length > 0,
    staleTime: 60000, // 1 minute
    retry: false,
  })

  // Process features into video entries
  const videoFeatureEntries = useMemo((): VideoFeatureEntry[] => {
    // Merge scanned features with detected features
    const entriesMap = new Map<string, VideoFeatureEntry>()

    // Add from detected features (for data source videos)
    if (detectedFeatures?.features) {
      for (const detected of detectedFeatures.features) {
        const features: FeatureFile[] = []

        if (detected.mediapipe) features.push({ type: 'mediapipe', path: detected.mediapipe, exists: true })
        if (detected.wilor) features.push({ type: 'wilor', path: detected.wilor, exists: true })
        if (detected.nlf) features.push({ type: 'nlf', path: detected.nlf, exists: true })
        if (detected.smpl) features.push({ type: 'smpl', path: detected.smpl, exists: true })
        if (detected.segments) features.push({ type: 'segments', path: detected.segments, exists: true })
        if (detected.angles) features.push({ type: 'angles', path: detected.angles, exists: true })
        if (detected.hamer) features.push({ type: 'hamer', path: detected.hamer, exists: true })

        entriesMap.set(detected.video_name, {
          videoName: detected.video_name,
          videoPath: detected.video_path,
          features,
          hasMediaPipe: !!detected.mediapipe,
          hasWilor: !!detected.wilor,
          hasNlf: !!detected.nlf,
          hasSegments: !!detected.segments,
          featureCount: features.length,
        })
      }
    }

    // Add from scanned features (for workspace directory)
    for (const [videoName, featureMap] of Object.entries(scannedFeatures)) {
      if (entriesMap.has(videoName)) continue

      const features: FeatureFile[] = []
      for (const [featureType, path] of Object.entries(featureMap)) {
        if (featureType in FEATURE_TYPES) {
          features.push({ type: featureType as FeatureType, path, exists: true })
        }
      }

      entriesMap.set(videoName, {
        videoName,
        videoPath: undefined, // Unknown video path for scanned-only features
        features,
        hasMediaPipe: !!featureMap.mediapipe,
        hasWilor: !!featureMap.wilor,
        hasNlf: !!featureMap.nlf,
        hasSegments: !!featureMap.segments,
        featureCount: features.length,
      })
    }

    // Add data source videos without features
    for (const video of dataSource.videos) {
      const baseName = video.name.replace(/\.[^.]+$/, '')
      if (!entriesMap.has(baseName) && !entriesMap.has(video.name)) {
        entriesMap.set(video.name, {
          videoName: video.name,
          videoPath: video.path,
          features: [],
          hasMediaPipe: false,
          hasWilor: false,
          hasNlf: false,
          hasSegments: false,
          featureCount: 0,
        })
      }
    }

    return Array.from(entriesMap.values())
  }, [detectedFeatures, scannedFeatures, dataSource.videos])

  // Filter entries based on search and feature type filters
  const filteredEntries = useMemo(() => {
    return videoFeatureEntries.filter(entry => {
      // Search filter
      if (searchQuery && !entry.videoName.toLowerCase().includes(searchQuery.toLowerCase())) {
        return false
      }

      // Feature type filter
      if (selectedFeatureTypes.size > 0) {
        const entryFeatureTypes = new Set(entry.features.map(f => f.type))
        for (const requiredType of selectedFeatureTypes) {
          if (!entryFeatureTypes.has(requiredType)) return false
        }
      }

      return true
    })
  }, [videoFeatureEntries, searchQuery, selectedFeatureTypes])

  // Calculate statistics
  const stats = useMemo(() => {
    const total = videoFeatureEntries.length
    const withFeatures = videoFeatureEntries.filter(e => e.featureCount > 0).length
    const withMediaPipe = videoFeatureEntries.filter(e => e.hasMediaPipe).length
    const withWilor = videoFeatureEntries.filter(e => e.hasWilor).length
    const withNlf = videoFeatureEntries.filter(e => e.hasNlf).length
    const withSegments = videoFeatureEntries.filter(e => e.hasSegments).length

    return {
      total,
      withFeatures,
      withMediaPipe,
      withWilor,
      withNlf,
      withSegments,
      coveragePercent: total > 0 ? (withFeatures / total) * 100 : 0,
    }
  }, [videoFeatureEntries])

  // Handlers
  const handleScan = useCallback(async () => {
    if (!featureScanPath) return
    setIsScanning(true)
    try {
      await refetchScan()
      await refetchDetection()
      addNotification('success', 'Feature scan completed')
    } catch (error) {
      addNotification('error', `Scan failed: ${error}`)
    } finally {
      setIsScanning(false)
    }
  }, [featureScanPath, refetchScan, refetchDetection, addNotification])

  const handleLoadInViewer = useCallback((entry: VideoFeatureEntry) => {
    // Set video path
    if (entry.videoPath) {
      setCurrentVideoPath(entry.videoPath)
    }

    // Find and set pose path (prefer mediapipe, then wilor, then nlf)
    const poseFeature = entry.features.find(f => f.type === 'mediapipe')
      || entry.features.find(f => f.type === 'wilor')
      || entry.features.find(f => f.type === 'nlf')
    if (poseFeature) {
      setCurrentPosePath(poseFeature.path)
    }

    // Find and set segments path
    const segmentFeature = entry.features.find(f => f.type === 'segments')
    if (segmentFeature) {
      setCurrentSegmentsPath(segmentFeature.path)
    }

    // Update extracted features in store
    addExtractedFeatures({
      videoPath: entry.videoPath || '',
      mediapipe: entry.features.find(f => f.type === 'mediapipe')?.path,
      wilor: entry.features.find(f => f.type === 'wilor')?.path,
      nlf: entry.features.find(f => f.type === 'nlf')?.path,
      segments: entry.features.find(f => f.type === 'segments')?.path,
    })

    // Navigate to viewer
    navigate('/viewer')
  }, [navigate, setCurrentVideoPath, setCurrentPosePath, setCurrentSegmentsPath, addExtractedFeatures])

  const handleExtract = useCallback((entry: VideoFeatureEntry) => {
    // Navigate to extract page with video pre-selected
    if (entry.videoPath) {
      // Store the video path to pre-select it in extraction
      navigate('/extract')
    }
  }, [navigate])

  const handleLoadInSegmenter = useCallback((entry: VideoFeatureEntry) => {
    if (!entry.videoPath) return

    // Find segment/elan file, angles, and hamer features
    const segmentFeature = entry.features.find(f => f.type === 'segments')
    const anglesFeature = entry.features.find(f => f.type === 'angles')
    const hamerFeature = entry.features.find(f => f.type === 'hamer')

    loadInSegmenter(
      entry.videoPath,
      segmentFeature?.path,
      anglesFeature?.path,
      hamerFeature?.path
    )
    navigate('/segmenter')
  }, [loadInSegmenter, navigate])

  const toggleFeatureTypeFilter = useCallback((type: FeatureType) => {
    setSelectedFeatureTypes(prev => {
      const next = new Set(prev)
      if (next.has(type)) {
        next.delete(type)
      } else {
        next.add(type)
      }
      return next
    })
  }, [])

  // Data source info helper
  const getDataSourceInfo = () => {
    switch (dataSource.type) {
      case 'dataset':
        return {
          icon: Database,
          label: 'Dataset',
          color: 'text-blue-500 bg-blue-500/10',
        }
      case 'local':
        return {
          icon: FolderOpen,
          label: 'Local Directory',
          color: 'text-green-500 bg-green-500/10',
        }
      case 'uploaded':
        return {
          icon: Upload,
          label: 'Uploaded Files',
          color: 'text-purple-500 bg-purple-500/10',
        }
      default:
        return {
          icon: FileVideo,
          label: 'No Source',
          color: 'text-muted-foreground bg-muted',
        }
    }
  }

  const sourceInfo = getDataSourceInfo()
  const SourceIcon = sourceInfo.icon
  const hasDataSource = dataSource.type !== 'none'
  const isLoading = isScanning || isScanLoading || isDetecting

  return (
    <div className="h-full flex flex-col bg-background">
      {/* Header */}
      <div className="shrink-0 border-b bg-card/50">
        <div className="flex items-center gap-4 px-6 py-4">
          <div className="flex items-center gap-3">
            <div className="p-2 rounded-lg bg-primary/10">
              <Database className="w-5 h-5 text-primary" />
            </div>
            <div>
              <h1 className="text-xl font-semibold">Data Workspace</h1>
              <p className="text-sm text-muted-foreground">
                Browse and manage extracted features
              </p>
            </div>
          </div>

          <div className="flex-1" />

          {/* View mode toggle */}
          <div className="flex items-center gap-1 bg-muted p-1 rounded-lg">
            <button
              className={cn(
                'px-3 py-1.5 text-sm font-medium rounded-md transition-colors',
                viewMode === 'workspace'
                  ? 'bg-background text-foreground shadow-sm'
                  : 'text-muted-foreground hover:text-foreground'
              )}
              onClick={() => setViewMode('workspace')}
            >
              <Folder className="w-4 h-4 inline mr-2" />
              Workspace
            </button>
            <button
              className={cn(
                'px-3 py-1.5 text-sm font-medium rounded-md transition-colors',
                viewMode === 'source'
                  ? 'bg-background text-foreground shadow-sm'
                  : 'text-muted-foreground hover:text-foreground'
              )}
              onClick={() => setViewMode('source')}
            >
              <Settings className="w-4 h-4 inline mr-2" />
              Data Source
            </button>
          </div>

          {/* Refresh button */}
          <Button
            variant="outline"
            size="sm"
            onClick={handleScan}
            disabled={isLoading || !featureScanPath}
          >
            {isLoading ? (
              <Loader2 className="w-4 h-4 mr-2 animate-spin" />
            ) : (
              <RefreshCw className="w-4 h-4 mr-2" />
            )}
            Refresh
          </Button>
        </div>
      </div>

      {/* Main content */}
      <div className="flex-1 overflow-hidden flex">
        {viewMode === 'source' ? (
          // Data Source Management View
          <div className="flex-1 overflow-auto p-6 max-w-5xl mx-auto">
            {/* Current Data Source Info */}
            {hasDataSource && (
              <Card className="mb-8">
                <CardHeader>
                  <div className="flex items-center justify-between">
                    <div className="flex items-center gap-3">
                      <div className={`p-2 rounded-lg ${sourceInfo.color}`}>
                        <SourceIcon className="w-5 h-5" />
                      </div>
                      <div>
                        <CardTitle className="text-lg">
                          {dataSource.datasetName || dataSource.rootPath?.split('/').pop() || 'Uploaded Videos'}
                        </CardTitle>
                        <CardDescription className="flex items-center gap-1">
                          <span className={`px-2 py-0.5 rounded text-xs ${sourceInfo.color}`}>
                            {sourceInfo.label}
                          </span>
                        </CardDescription>
                      </div>
                    </div>
                    <Button variant="outline" onClick={clearDataSource}>
                      Clear & Choose New
                    </Button>
                  </div>
                </CardHeader>
                <CardContent>
                  {/* Statistics Grid */}
                  <div className="grid grid-cols-2 md:grid-cols-4 gap-4 mb-6">
                    <StatCard
                      icon={Film}
                      label="Videos"
                      value={dataSource.videos.length.toString()}
                      color="blue"
                    />
                    <StatCard
                      icon={HardDrive}
                      label="Total Size"
                      value={formatFileSize(dataSource.videos.reduce((sum, v) => sum + (v.size_mb || 0), 0) * 1024 * 1024)}
                      color="green"
                    />
                    <StatCard
                      icon={Clock}
                      label="Duration"
                      value={formatDuration(dataSource.videos.reduce((sum, v) => sum + (v.duration_sec || 0), 0))}
                      color="purple"
                    />
                    <StatCard
                      icon={CheckCircle}
                      label="With Features"
                      value={`${stats.withFeatures} / ${stats.total}`}
                      color="orange"
                    />
                  </div>

                  {/* Path Info */}
                  {dataSource.rootPath && (
                    <div className="p-3 bg-muted rounded-lg">
                      <p className="text-xs text-muted-foreground mb-1">Source Path</p>
                      <p className="font-mono text-sm truncate">{dataSource.rootPath}</p>
                    </div>
                  )}
                </CardContent>
              </Card>
            )}

            {/* Data Source Selector */}
            <DataSourceSelector onComplete={() => setViewMode('workspace')} />
          </div>
        ) : (
          // Workspace View (Feature Browser)
          <>
            {/* Left sidebar - Feature browser */}
            <div className="w-96 border-r flex flex-col bg-card/30">
              {/* Search and filters */}
              <div className="p-4 border-b space-y-3">
                {/* Workspace path input */}
                <div className="space-y-1.5">
                  <label className="text-xs font-medium text-muted-foreground uppercase tracking-wide">
                    Feature Directory
                  </label>
                  <div className="flex gap-2">
                    <Input
                      value={featureScanPath}
                      onChange={(e) => setFeatureScanPath(e.target.value)}
                      placeholder="/path/to/features"
                      className="font-mono text-sm h-9"
                    />
                    <Button
                      variant="outline"
                      size="sm"
                      onClick={() => {
                        setOutputPath(featureScanPath)
                        handleScan()
                      }}
                      disabled={isLoading || !featureScanPath}
                      className="h-9 shrink-0"
                    >
                      {isLoading ? (
                        <Loader2 className="w-4 h-4 animate-spin" />
                      ) : (
                        <Search className="w-4 h-4" />
                      )}
                    </Button>
                  </div>
                </div>

                {/* Search videos */}
                <div className="relative">
                  <Search className="absolute left-3 top-1/2 -translate-y-1/2 w-4 h-4 text-muted-foreground" />
                  <Input
                    value={searchQuery}
                    onChange={(e) => setSearchQuery(e.target.value)}
                    placeholder="Search videos..."
                    className="pl-9 h-9"
                  />
                  {searchQuery && (
                    <button
                      className="absolute right-3 top-1/2 -translate-y-1/2"
                      onClick={() => setSearchQuery('')}
                    >
                      <X className="w-4 h-4 text-muted-foreground hover:text-foreground" />
                    </button>
                  )}
                </div>

                {/* Feature type filters */}
                <div className="flex flex-wrap gap-1.5">
                  {(Object.keys(FEATURE_TYPES) as FeatureType[]).map((type) => {
                    const config = FEATURE_TYPES[type]
                    const Icon = config.icon
                    const isActive = selectedFeatureTypes.has(type)
                    return (
                      <Tooltip key={type} content={config.description}>
                        <button
                          className={cn(
                            'flex items-center gap-1 px-2 py-1 text-xs font-medium rounded border transition-colors',
                            isActive
                              ? `${config.bgColor} ${config.color} ${config.borderColor}`
                              : 'bg-background border-border text-muted-foreground hover:text-foreground'
                          )}
                          onClick={() => toggleFeatureTypeFilter(type)}
                        >
                          <Icon className="w-3 h-3" />
                          {config.shortLabel}
                        </button>
                      </Tooltip>
                    )
                  })}
                </div>
              </div>

              {/* Coverage summary */}
              <div className="p-4 border-b bg-muted/30">
                <div className="flex items-center justify-between mb-2">
                  <span className="text-sm font-medium">Feature Coverage</span>
                  <span className="text-sm text-muted-foreground">
                    {stats.withFeatures} / {stats.total} videos
                  </span>
                </div>
                <Progress value={stats.coveragePercent} className="h-2" />
                <div className="flex items-center gap-3 mt-3 text-xs text-muted-foreground">
                  <span className="flex items-center gap-1">
                    <User className="w-3 h-3 text-blue-500" />
                    {stats.withMediaPipe}
                  </span>
                  <span className="flex items-center gap-1">
                    <Hand className="w-3 h-3 text-purple-500" />
                    {stats.withWilor}
                  </span>
                  <span className="flex items-center gap-1">
                    <Box className="w-3 h-3 text-green-500" />
                    {stats.withNlf}
                  </span>
                  <span className="flex items-center gap-1">
                    <Layers className="w-3 h-3 text-orange-500" />
                    {stats.withSegments}
                  </span>
                </div>
              </div>

              {/* Video list */}
              <div className="flex-1 overflow-auto">
                {filteredEntries.length === 0 ? (
                  <div className="p-8 text-center text-muted-foreground">
                    {!featureScanPath ? (
                      <>
                        <Folder className="w-12 h-12 mx-auto mb-3 opacity-30" />
                        <p className="text-sm font-medium mb-1">No workspace configured</p>
                        <p className="text-xs">Enter a feature directory path above</p>
                      </>
                    ) : isLoading ? (
                      <>
                        <Loader2 className="w-12 h-12 mx-auto mb-3 animate-spin opacity-30" />
                        <p className="text-sm">Scanning features...</p>
                      </>
                    ) : (
                      <>
                        <AlertCircle className="w-12 h-12 mx-auto mb-3 opacity-30" />
                        <p className="text-sm font-medium mb-1">No features found</p>
                        <p className="text-xs">Check the path or run extraction first</p>
                      </>
                    )}
                  </div>
                ) : (
                  <div className="divide-y divide-border">
                    {filteredEntries.map((entry) => (
                      <VideoFeatureRow
                        key={entry.videoName}
                        entry={entry}
                        isSelected={selectedVideo?.videoName === entry.videoName}
                        onSelect={() => setSelectedVideo(entry)}
                        onLoadInViewer={() => handleLoadInViewer(entry)}
                      />
                    ))}
                  </div>
                )}
              </div>
            </div>

            {/* Right panel - Feature details */}
            <div className="flex-1 overflow-auto p-6">
              {selectedVideo ? (
                <FeatureDetailPanel
                  entry={selectedVideo}
                  onLoadInViewer={() => handleLoadInViewer(selectedVideo)}
                  onLoadInSegmenter={() => handleLoadInSegmenter(selectedVideo)}
                  onExtract={() => handleExtract(selectedVideo)}
                  onClose={() => setSelectedVideo(null)}
                />
              ) : (
                <div className="h-full flex items-center justify-center">
                  <div className="text-center max-w-md">
                    <FileVideo className="w-16 h-16 mx-auto mb-4 text-muted-foreground/30" />
                    <h3 className="text-lg font-medium mb-2">Select a Video</h3>
                    <p className="text-sm text-muted-foreground mb-6">
                      Choose a video from the list to view its extracted features and load it in the viewer.
                    </p>
                    {!hasDataSource && (
                      <Button variant="outline" onClick={() => setViewMode('source')}>
                        <Database className="w-4 h-4 mr-2" />
                        Configure Data Source
                      </Button>
                    )}
                  </div>
                </div>
              )}
            </div>
          </>
        )}
      </div>
    </div>
  )
}

// ============================================================================
// Sub-Components
// ============================================================================

function StatCard({
  icon: Icon,
  label,
  value,
  color,
}: {
  icon: React.ComponentType<{ className?: string }>
  label: string
  value: string
  color: 'blue' | 'green' | 'purple' | 'orange'
}) {
  const colorClasses = {
    blue: 'text-blue-500 bg-blue-500/10',
    green: 'text-green-500 bg-green-500/10',
    purple: 'text-purple-500 bg-purple-500/10',
    orange: 'text-orange-500 bg-orange-500/10',
  }

  return (
    <div className="flex items-center gap-3 p-3 bg-muted/50 rounded-lg">
      <div className={`p-2 rounded-lg ${colorClasses[color]}`}>
        <Icon className="w-4 h-4" />
      </div>
      <div>
        <p className="text-lg font-bold">{value}</p>
        <p className="text-xs text-muted-foreground">{label}</p>
      </div>
    </div>
  )
}

function VideoFeatureRow({
  entry,
  isSelected,
  onSelect,
  onLoadInViewer,
}: {
  entry: VideoFeatureEntry
  isSelected: boolean
  onSelect: () => void
  onLoadInViewer: () => void
}) {
  return (
    <div
      className={cn(
        'flex items-center gap-3 px-4 py-3 cursor-pointer transition-colors group',
        isSelected ? 'bg-primary/10 border-l-2 border-l-primary' : 'hover:bg-muted/50'
      )}
      onClick={onSelect}
    >
      {/* Icon */}
      <div className={cn(
        'p-1.5 rounded',
        entry.featureCount > 0 ? 'bg-green-500/10' : 'bg-muted'
      )}>
        {entry.featureCount > 0 ? (
          <CheckCircle className="w-4 h-4 text-green-500" />
        ) : (
          <FileVideo className="w-4 h-4 text-muted-foreground" />
        )}
      </div>

      {/* Video name */}
      <div className="flex-1 min-w-0">
        <p className="font-mono text-sm truncate">{entry.videoName}</p>
        <div className="flex items-center gap-1 mt-1">
          {entry.features.map((feature) => {
            const config = FEATURE_TYPES[feature.type]
            const Icon = config.icon
            return (
              <Tooltip key={feature.type} content={config.label}>
                <span className={cn('p-0.5 rounded', config.bgColor)}>
                  <Icon className={cn('w-3 h-3', config.color)} />
                </span>
              </Tooltip>
            )
          })}
          {entry.featureCount === 0 && (
            <span className="text-xs text-muted-foreground">No features</span>
          )}
        </div>
      </div>

      {/* Quick actions */}
      <div className="flex items-center gap-1 opacity-0 group-hover:opacity-100 transition-opacity">
        {entry.featureCount > 0 && (
          <Tooltip content="Load in Viewer">
            <Button
              variant="ghost"
              size="icon"
              className="h-7 w-7"
              onClick={(e) => {
                e.stopPropagation()
                onLoadInViewer()
              }}
            >
              <Play className="w-4 h-4" />
            </Button>
          </Tooltip>
        )}
      </div>
    </div>
  )
}

function FeatureDetailPanel({
  entry,
  onLoadInViewer,
  onLoadInSegmenter,
  onExtract,
  onClose,
}: {
  entry: VideoFeatureEntry
  onLoadInViewer: () => void
  onLoadInSegmenter: () => void
  onExtract: () => void
  onClose: () => void
}) {
  return (
    <div className="space-y-6">
      {/* Header */}
      <div className="flex items-start justify-between">
        <div>
          <h2 className="text-xl font-semibold mb-1">{entry.videoName}</h2>
          {entry.videoPath && (
            <p className="text-sm text-muted-foreground font-mono truncate max-w-xl">
              {entry.videoPath}
            </p>
          )}
        </div>
        <Button variant="ghost" size="icon" onClick={onClose}>
          <X className="w-5 h-5" />
        </Button>
      </div>

      {/* Quick stats */}
      <div className="flex items-center gap-4">
        <div className={cn(
          'flex items-center gap-2 px-3 py-1.5 rounded-full text-sm font-medium',
          entry.featureCount > 0 ? 'bg-green-500/10 text-green-500' : 'bg-muted text-muted-foreground'
        )}>
          {entry.featureCount > 0 ? (
            <>
              <CheckCircle className="w-4 h-4" />
              {entry.featureCount} feature type{entry.featureCount !== 1 ? 's' : ''} extracted
            </>
          ) : (
            <>
              <AlertCircle className="w-4 h-4" />
              No features extracted
            </>
          )}
        </div>
      </div>

      {/* Features grid */}
      <div>
        <h3 className="text-sm font-medium mb-3">Extracted Features</h3>
        <div className="grid grid-cols-2 gap-3">
          {(Object.keys(FEATURE_TYPES) as FeatureType[]).map((type) => {
            const config = FEATURE_TYPES[type]
            const Icon = config.icon
            const feature = entry.features.find(f => f.type === type)
            const hasFeature = !!feature

            return (
              <Card
                key={type}
                className={cn(
                  'transition-colors',
                  hasFeature ? config.borderColor : 'border-border opacity-50'
                )}
              >
                <CardContent className="p-4">
                  <div className="flex items-start gap-3">
                    <div className={cn(
                      'p-2 rounded-lg',
                      hasFeature ? config.bgColor : 'bg-muted'
                    )}>
                      <Icon className={cn('w-5 h-5', hasFeature ? config.color : 'text-muted-foreground')} />
                    </div>
                    <div className="flex-1 min-w-0">
                      <div className="flex items-center justify-between">
                        <p className="font-medium text-sm">{config.label}</p>
                        {hasFeature ? (
                          <CheckCircle className="w-4 h-4 text-green-500" />
                        ) : (
                          <X className="w-4 h-4 text-muted-foreground" />
                        )}
                      </div>
                      <p className="text-xs text-muted-foreground mt-0.5">{config.description}</p>
                      {hasFeature && feature && (
                        <p className="text-xs font-mono text-muted-foreground mt-2 truncate" title={feature.path}>
                          {feature.path.split('/').pop()}
                        </p>
                      )}
                    </div>
                  </div>
                </CardContent>
              </Card>
            )
          })}
        </div>
      </div>

      {/* Actions */}
      <div className="flex items-center gap-3 pt-4 border-t">
        {entry.featureCount > 0 ? (
          <>
            <Button onClick={onLoadInViewer}>
              <Eye className="w-4 h-4 mr-2" />
              Load in Viewer
            </Button>
            <Button variant="outline" onClick={onLoadInSegmenter}>
              <Scissors className="w-4 h-4 mr-2" />
              Open in Segmenter
            </Button>
            <Button variant="outline" onClick={onExtract}>
              <Zap className="w-4 h-4 mr-2" />
              Re-extract Features
            </Button>
          </>
        ) : (
          <Button onClick={onExtract}>
            <Zap className="w-4 h-4 mr-2" />
            Extract Features
          </Button>
        )}
      </div>

      {/* Feature file paths (expandable) */}
      {entry.features.length > 0 && (
        <div className="pt-4 border-t">
          <h3 className="text-sm font-medium mb-3">Feature File Paths</h3>
          <div className="space-y-2 bg-muted/50 rounded-lg p-3">
            {entry.features.map((feature) => {
              const config = FEATURE_TYPES[feature.type]
              return (
                <div key={feature.type} className="flex items-center gap-2 text-sm">
                  <span className={cn('font-medium', config.color)}>{config.label}:</span>
                  <code className="text-xs font-mono text-muted-foreground truncate flex-1" title={feature.path}>
                    {feature.path}
                  </code>
                </div>
              )
            })}
          </div>
        </div>
      )}
    </div>
  )
}
