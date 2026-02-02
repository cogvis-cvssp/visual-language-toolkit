/**
 * WorkspaceVideoSelector Component
 *
 * Allows users to select videos from their workspace and auto-populate
 * feature paths for the Segmenter tool.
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
  AlertCircle,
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

  // Get the effective scan path
  const scanPath = featureScanPath || outputPath || ''

  // Fetch detected features for workspace videos
  const { data: detectedFeatures, isLoading } = useQuery({
    queryKey: ['feature-detect-segmenter', dataSource.videos.map(v => v.path), scanPath],
    queryFn: () => api.detectFeatures(
      dataSource.videos.map(v => v.path),
      scanPath || undefined
    ),
    enabled: dataSource.type !== 'none' && dataSource.videos.length > 0,
    staleTime: 60000,
    retry: false,
  })

  // Build video list with detected features
  const videoList = useMemo(() => {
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
  }, [dataSource.videos, detectedFeatures])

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

  // No data source configured
  if (dataSource.type === 'none') {
    return (
      <div className={cn('p-6 text-center', className)}>
        <FolderOpen className="w-10 h-10 mx-auto mb-3 text-muted-foreground/30" />
        <p className="text-sm text-muted-foreground mb-2">No workspace configured</p>
        <p className="text-xs text-muted-foreground">
          Go to Local Files to set up a data source first
        </p>
      </div>
    )
  }

  // No videos in workspace
  if (dataSource.videos.length === 0) {
    return (
      <div className={cn('p-6 text-center', className)}>
        <AlertCircle className="w-10 h-10 mx-auto mb-3 text-muted-foreground/30" />
        <p className="text-sm text-muted-foreground mb-2">No videos in workspace</p>
        <p className="text-xs text-muted-foreground">
          Add videos to your workspace to select them here
        </p>
      </div>
    )
  }

  return (
    <div className={cn('flex flex-col', className)}>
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
          <span>{filteredVideos.filter(v => v.hasFeatures).length} with features</span>
        </div>
      </div>

      {/* Video list */}
      <div className="flex-1 overflow-auto max-h-64">
        {isLoading ? (
          <div className="p-6 text-center">
            <Loader2 className="w-6 h-6 mx-auto animate-spin text-muted-foreground" />
            <p className="text-sm text-muted-foreground mt-2">Scanning features...</p>
          </div>
        ) : filteredVideos.length === 0 ? (
          <div className="p-6 text-center text-muted-foreground">
            <p className="text-sm">No videos match your search</p>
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
