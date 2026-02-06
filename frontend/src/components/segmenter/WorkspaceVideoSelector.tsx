/**
 * WorkspaceVideoSelector Component
 *
 * Allows users to select videos from their workspace or connected datasets
 * and auto-populate feature paths for the Segmenter tool.
 */

import { useState, useMemo, useCallback } from 'react'
import { useQuery } from '@tanstack/react-query'
import {
  FileVideo,
  Search,
  CheckCircle,
  X,
  Loader2,
  Activity,
  Hand,
  Layers,
  FolderOpen,
  Database,
  ChevronDown,
} from 'lucide-react'
import { useAppStore } from '@/stores/appStore'
import { Input } from '@/components/ui/Input'
import { Tooltip } from '@/components/ui/Tooltip'
import { cn } from '@/lib/utils'
import * as api from '@/api'

// ============================================================================
// Types
// ============================================================================

interface DetectedFeatures {
  video_name: string
  video_path?: string
  angles?: string
  hamer?: string
  segments?: string
  elan?: string
  mediapipe?: string
  wilor?: string
  nlf?: string
}

export interface WorkspaceVideoSelectorProps {
  /** Called when a video is selected with its detected features */
  onSelect: (video: {
    videoPath: string
    elanPath?: string
    anglesPath?: string
    hamerPath?: string
  }) => void
  /** Currently selected video path */
  selectedVideoPath?: string
  /** Feature scan directory path */
  featureScanPath?: string
  /** Custom class name */
  className?: string
}

// ============================================================================
// Feature Badge Component
// ============================================================================

interface FeatureBadgeProps {
  type: 'angles' | 'hamer' | 'segments' | 'elan'
  available: boolean
}

function FeatureBadge({ type, available }: FeatureBadgeProps) {
  const configs = {
    angles: { icon: Activity, label: 'Angles', color: 'text-cyan-500 bg-cyan-500/10' },
    hamer: { icon: Hand, label: 'HaMeR', color: 'text-pink-500 bg-pink-500/10' },
    segments: { icon: Layers, label: 'Segments', color: 'text-orange-500 bg-orange-500/10' },
    elan: { icon: FileVideo, label: 'ELAN', color: 'text-emerald-500 bg-emerald-500/10' },
  }

  const config = configs[type]
  const Icon = config.icon

  if (!available) return null

  return (
    <Tooltip content={config.label}>
      <span className={cn('p-0.5 rounded', config.color)}>
        <Icon className="w-3 h-3" />
      </span>
    </Tooltip>
  )
}

// ============================================================================
// Source Mode Types
// ============================================================================

type SourceMode = 'workspace' | 'dataset'

// ============================================================================
// Main Component
// ============================================================================

export function WorkspaceVideoSelector({
  onSelect,
  selectedVideoPath,
  featureScanPath,
  className,
}: WorkspaceVideoSelectorProps) {
  const { dataSource, outputPath } = useAppStore()
  const [searchQuery, setSearchQuery] = useState('')
  const [sourceMode, setSourceMode] = useState<SourceMode>('workspace')
  const [selectedDataset, setSelectedDataset] = useState<string | null>(null)
  const [showDatasetDropdown, setShowDatasetDropdown] = useState(false)

  // Get the effective scan path
  const scanPath = featureScanPath || outputPath || ''

  // Fetch available datasets
  const { data: datasets } = useQuery({
    queryKey: ['datasets-list'],
    queryFn: api.listDatasets,
    staleTime: 5 * 60 * 1000,
  })

  // Fetch dataset validation status to filter to only accessible datasets
  const { data: validationResult } = useQuery({
    queryKey: ['dataset-validation'],
    queryFn: api.validateDatasetConnections,
    staleTime: 2 * 60 * 1000,
  })

  // Filter to only connected/accessible datasets
  const accessibleDatasets = useMemo(() => {
    if (!datasets || !validationResult) return []
    return datasets.filter(d => {
      const id = d.name.toLowerCase()
      const builtinStatus = validationResult.builtin?.[id]
      const userStatus = validationResult.user?.[id]
      return builtinStatus?.accessible === true || userStatus?.accessible === true
    })
  }, [datasets, validationResult])

  // Fetch videos from selected dataset
  const { data: datasetVideos, isLoading: isLoadingDatasetVideos } = useQuery({
    queryKey: ['dataset-videos', selectedDataset],
    queryFn: () => api.loadDatasetForExtraction(selectedDataset!),
    enabled: sourceMode === 'dataset' && !!selectedDataset,
    staleTime: 60000,
  })

  // Fetch detected features for workspace videos
  const { data: detectedFeatures, isLoading: isLoadingWorkspace } = useQuery({
    queryKey: ['feature-detect-segmenter', dataSource.videos.map(v => v.path), scanPath],
    queryFn: () => api.detectFeatures(
      dataSource.videos.map(v => v.path),
      scanPath || undefined
    ),
    enabled: sourceMode === 'workspace' && dataSource.type !== 'none' && dataSource.videos.length > 0,
    staleTime: 60000,
    retry: false,
  })

  // Determine loading state based on mode
  const isLoading = sourceMode === 'workspace' ? isLoadingWorkspace : isLoadingDatasetVideos

  // Build video list with detected features
  const videoList = useMemo(() => {
    if (sourceMode === 'dataset') {
      // Dataset videos
      if (!datasetVideos?.videos) return []
      return datasetVideos.videos.map(video => ({
        name: video.name,
        path: video.path,
        angles: undefined as string | undefined,
        hamer: undefined as string | undefined,
        segments: undefined as string | undefined,
        elan: undefined as string | undefined,
        hasFeatures: false,
      }))
    }

    // Workspace videos
    const featureMap = new Map<string, DetectedFeatures>()

    // Map detected features by video name
    if (detectedFeatures?.features) {
      for (const detected of detectedFeatures.features) {
        featureMap.set(detected.video_name, detected)
      }
    }

    // Combine with workspace videos
    return dataSource.videos.map(video => {
      const baseName = video.name.replace(/\.[^.]+$/, '')
      const features = featureMap.get(baseName) || featureMap.get(video.name)

      return {
        name: video.name,
        path: video.path,
        angles: features?.angles,
        hamer: features?.hamer,
        segments: features?.segments,
        elan: features?.elan,
        hasFeatures: !!(features?.angles || features?.hamer || features?.segments || features?.elan),
      }
    })
  }, [sourceMode, dataSource.videos, detectedFeatures, datasetVideos])

  // Filter by search query
  const filteredVideos = useMemo(() => {
    if (!searchQuery.trim()) return videoList
    const query = searchQuery.toLowerCase()
    return videoList.filter(v => v.name.toLowerCase().includes(query))
  }, [videoList, searchQuery])

  // Handle video selection
  const handleSelect = useCallback((video: typeof videoList[0]) => {
    onSelect({
      videoPath: video.path,
      elanPath: video.elan || video.segments,
      anglesPath: video.angles,
      hamerPath: video.hamer,
    })
  }, [onSelect])

  // Check if we have any source available
  const hasWorkspace = dataSource.type !== 'none' && dataSource.videos.length > 0
  const hasDatasets = accessibleDatasets.length > 0

  // If nothing available, show combined message
  if (!hasWorkspace && !hasDatasets) {
    return (
      <div className={cn('p-6 text-center', className)}>
        <FolderOpen className="w-10 h-10 mx-auto mb-3 text-muted-foreground/30" />
        <p className="text-sm text-muted-foreground mb-2">No video sources available</p>
        <p className="text-xs text-muted-foreground">
          Configure a workspace in Local Files or connect a dataset in Datasets
        </p>
      </div>
    )
  }

  // Auto-switch to datasets if workspace is empty but datasets exist
  const effectiveMode = sourceMode === 'workspace' && !hasWorkspace && hasDatasets ? 'dataset' : sourceMode

  return (
    <div className={cn('flex flex-col', className)}>
      {/* Source mode toggle */}
      <div className="px-3 pt-3 pb-2 border-b bg-muted/30">
        <div className="flex items-center gap-2">
          <span className="text-xs text-muted-foreground font-medium">Source:</span>
          <div className="flex items-center gap-1 bg-background p-0.5 rounded border">
            <button
              className={cn(
                'flex items-center gap-1.5 px-2 py-1 text-xs font-medium rounded transition-colors',
                effectiveMode === 'workspace'
                  ? 'bg-primary text-primary-foreground'
                  : 'text-muted-foreground hover:text-foreground'
              )}
              onClick={() => setSourceMode('workspace')}
              disabled={!hasWorkspace}
            >
              <FolderOpen className="w-3 h-3" />
              Workspace
            </button>
            <button
              className={cn(
                'flex items-center gap-1.5 px-2 py-1 text-xs font-medium rounded transition-colors',
                effectiveMode === 'dataset'
                  ? 'bg-primary text-primary-foreground'
                  : 'text-muted-foreground hover:text-foreground'
              )}
              onClick={() => setSourceMode('dataset')}
              disabled={!hasDatasets}
            >
              <Database className="w-3 h-3" />
              Dataset
            </button>
          </div>
        </div>

        {/* Dataset selector (when in dataset mode) */}
        {effectiveMode === 'dataset' && (
          <div className="mt-2 relative">
            <button
              className="w-full flex items-center justify-between px-3 py-2 text-sm border rounded bg-background hover:bg-muted/50 transition-colors"
              onClick={() => setShowDatasetDropdown(!showDatasetDropdown)}
            >
              <span className={cn(
                'font-mono',
                selectedDataset ? 'text-foreground' : 'text-muted-foreground'
              )}>
                {selectedDataset?.toUpperCase() || 'Select a dataset...'}
              </span>
              <ChevronDown className={cn(
                'w-4 h-4 text-muted-foreground transition-transform',
                showDatasetDropdown && 'rotate-180'
              )} />
            </button>

            {showDatasetDropdown && (
              <div className="absolute z-10 top-full left-0 right-0 mt-1 bg-background border rounded shadow-lg max-h-48 overflow-auto">
                {accessibleDatasets.map(dataset => (
                  <button
                    key={dataset.name}
                    className={cn(
                      'w-full flex items-center gap-2 px-3 py-2 text-sm text-left hover:bg-muted/50 transition-colors',
                      selectedDataset === dataset.name && 'bg-primary/10'
                    )}
                    onClick={() => {
                      setSelectedDataset(dataset.name)
                      setShowDatasetDropdown(false)
                    }}
                  >
                    <Database className="w-4 h-4 text-muted-foreground" />
                    <span className="font-mono">{dataset.name.toUpperCase()}</span>
                    {dataset.total_samples > 0 && (
                      <span className="text-xs text-muted-foreground ml-auto">
                        {dataset.total_samples} samples
                      </span>
                    )}
                  </button>
                ))}
              </div>
            )}
          </div>
        )}
      </div>

      {/* Search input */}
      <div className="p-3 border-b">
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
        <div className="flex items-center justify-between mt-2 text-xs text-muted-foreground">
          <span>{filteredVideos.length} videos</span>
          {effectiveMode === 'workspace' && (
            <span>{filteredVideos.filter(v => v.hasFeatures).length} with features</span>
          )}
        </div>
      </div>

      {/* Video list */}
      <div className="flex-1 overflow-auto max-h-64">
        {/* Dataset mode: need to select a dataset first */}
        {effectiveMode === 'dataset' && !selectedDataset ? (
          <div className="p-6 text-center text-muted-foreground">
            <Database className="w-8 h-8 mx-auto mb-2 opacity-50" />
            <p className="text-sm">Select a dataset above</p>
          </div>
        ) : isLoading ? (
          <div className="p-6 text-center">
            <Loader2 className="w-6 h-6 mx-auto animate-spin text-muted-foreground" />
            <p className="text-sm text-muted-foreground mt-2">
              {effectiveMode === 'dataset' ? 'Loading videos...' : 'Scanning features...'}
            </p>
          </div>
        ) : filteredVideos.length === 0 ? (
          <div className="p-6 text-center text-muted-foreground">
            <p className="text-sm">
              {searchQuery ? 'No videos match your search' : 'No videos available'}
            </p>
          </div>
        ) : (
          <div className="divide-y">
            {filteredVideos.map((video) => {
              const isSelected = selectedVideoPath === video.path
              return (
                <button
                  key={video.path}
                  onClick={() => handleSelect(video)}
                  className={cn(
                    'w-full flex items-center gap-3 px-4 py-3 text-left transition-colors',
                    isSelected
                      ? 'bg-primary/10 border-l-2 border-l-primary'
                      : 'hover:bg-muted/50 border-l-2 border-l-transparent'
                  )}
                >
                  {/* Icon */}
                  <div className={cn(
                    'p-1.5 rounded flex-shrink-0',
                    video.hasFeatures ? 'bg-green-500/10' : 'bg-muted'
                  )}>
                    {video.hasFeatures ? (
                      <CheckCircle className="w-4 h-4 text-green-500" />
                    ) : (
                      <FileVideo className="w-4 h-4 text-muted-foreground" />
                    )}
                  </div>

                  {/* Video name */}
                  <div className="flex-1 min-w-0">
                    <p className="font-mono text-sm truncate">{video.name}</p>
                    <div className="flex items-center gap-1 mt-1">
                      <FeatureBadge type="angles" available={!!video.angles} />
                      <FeatureBadge type="hamer" available={!!video.hamer} />
                      <FeatureBadge type="segments" available={!!video.segments} />
                      <FeatureBadge type="elan" available={!!video.elan} />
                      {!video.hasFeatures && (
                        <span className="text-xs text-muted-foreground">No features</span>
                      )}
                    </div>
                  </div>

                  {/* Selection indicator */}
                  {isSelected && (
                    <div className="flex-shrink-0">
                      <CheckCircle className="w-4 h-4 text-primary" />
                    </div>
                  )}
                </button>
              )
            })}
          </div>
        )}
      </div>
    </div>
  )
}

export default WorkspaceVideoSelector
