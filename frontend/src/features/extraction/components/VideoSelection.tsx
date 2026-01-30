import { useState, useCallback, useEffect, useMemo } from 'react'
import {
  FileVideo,
  RefreshCw,
  ChevronLeft,
  ChevronRight,
} from 'lucide-react'
import { Button } from '@/components/ui/Button'
import { Input } from '@/components/ui/Input'
import { Card } from '@/components/ui/Card'
import { formatFileSize, cn } from '@/lib/utils'
import type { Step2Props } from '../types'
import type { VideoInfo } from '@/types'
import type { DetectedFeatures } from '@/api'

// Pagination limit for large video lists
const DEFAULT_DISPLAY_LIMIT = 100
const LOAD_MORE_INCREMENT = 100

export function VideoSelection({
  videos,
  selectedVideos,
  featureMap,
  detectingFeatures,
  onToggleVideo,
  onSelectAll,
  onSelectNone,
  onRefreshFeatures,
  onNext,
  onBack,
  dataSourceName,
}: Step2Props) {
  const [filterText, setFilterText] = useState('')
  const [showOnlyWithoutFeatures, setShowOnlyWithoutFeatures] = useState(false)
  const [displayLimit, setDisplayLimit] = useState(DEFAULT_DISPLAY_LIMIT)

  // Reset display limit when filter changes
  useEffect(() => {
    setDisplayLimit(DEFAULT_DISPLAY_LIMIT)
  }, [filterText, showOnlyWithoutFeatures])

  const filteredVideos = useMemo(() => {
    let result = videos

    if (filterText) {
      const lower = filterText.toLowerCase()
      result = result.filter(v => v.name.toLowerCase().includes(lower))
    }

    if (showOnlyWithoutFeatures) {
      result = result.filter(v => {
        const features = featureMap.get(v.path)
        return !features || (!features.mediapipe && !features.wilor && !features.nlf)
      })
    }

    return result
  }, [videos, filterText, showOnlyWithoutFeatures, featureMap])

  // Apply pagination to filtered videos
  const displayedVideos = useMemo(() => {
    return filteredVideos.slice(0, displayLimit)
  }, [filteredVideos, displayLimit])

  const hasMoreVideos = filteredVideos.length > displayLimit

  const handleLoadMore = useCallback(() => {
    setDisplayLimit(prev => prev + LOAD_MORE_INCREMENT)
  }, [])

  const selectedCount = selectedVideos.length
  const totalCount = videos.length
  const withFeaturesCount = videos.filter(v => {
    const f = featureMap.get(v.path)
    return f && (f.mediapipe || f.wilor || f.nlf)
  }).length

  return (
    <div className="max-w-4xl mx-auto space-y-6">
      <div className="flex items-center justify-between">
        <div>
          <h2 className="text-lg font-semibold mb-1">Select Videos</h2>
          <p className="text-sm text-muted-foreground">
            Choose which videos to extract features from
            <span className="mx-2">-</span>
            <span className="font-medium text-foreground">{dataSourceName}</span>
          </p>
        </div>
        <div className="flex items-center gap-2">
          <Button variant="outline" size="sm" onClick={onRefreshFeatures} disabled={detectingFeatures}>
            <RefreshCw className={cn('w-4 h-4 mr-2', detectingFeatures && 'animate-spin')} />
            Detect Features
          </Button>
        </div>
      </div>

      {/* Summary Stats */}
      <div className="grid grid-cols-4 gap-3">
        <Card variant="stat" className="p-3">
          <p className="text-xs text-muted-foreground uppercase">Total Videos</p>
          <p className="text-xl font-bold font-mono">{totalCount}</p>
        </Card>
        <Card variant="stat" className="p-3">
          <p className="text-xs text-muted-foreground uppercase">Selected</p>
          <p className="text-xl font-bold font-mono">{selectedCount || 'All'}</p>
        </Card>
        <Card variant="stat" className="p-3">
          <p className="text-xs text-muted-foreground uppercase">With Features</p>
          <p className="text-xl font-bold font-mono text-green-600">{withFeaturesCount}</p>
        </Card>
        <Card variant="stat" className="p-3">
          <p className="text-xs text-muted-foreground uppercase">Without Features</p>
          <p className="text-xl font-bold font-mono text-orange-600">{totalCount - withFeaturesCount}</p>
        </Card>
      </div>

      {/* Filters & Actions */}
      <div className="flex items-center gap-3">
        <Input
          value={filterText}
          onChange={(e) => setFilterText(e.target.value)}
          placeholder="Filter by name..."
          className="max-w-xs"
        />
        <label className="flex items-center gap-2 text-sm cursor-pointer">
          <input
            type="checkbox"
            checked={showOnlyWithoutFeatures}
            onChange={(e) => setShowOnlyWithoutFeatures(e.target.checked)}
            className="w-4 h-4"
          />
          Show only without features
        </label>
        <div className="flex-1" />
        <Button variant="outline" size="sm" onClick={onSelectAll}>
          Select All
        </Button>
        <Button variant="outline" size="sm" onClick={onSelectNone}>
          Select None
        </Button>
      </div>

      {/* Video List */}
      <div className="border rounded max-h-[400px] overflow-auto">
        {filteredVideos.length === 0 ? (
          <div className="p-8 text-center text-muted-foreground">
            <FileVideo className="w-10 h-10 mx-auto mb-3 opacity-30" />
            <p>No videos match your filter</p>
          </div>
        ) : (
          <div className="divide-y">
            {displayedVideos.map((video) => (
              <VideoListItem
                key={video.path}
                video={video}
                isSelected={selectedVideos.some(v => v.path === video.path)}
                features={featureMap.get(video.path)}
                onToggle={() => onToggleVideo(video)}
              />
            ))}
            {/* Load More Button */}
            {hasMoreVideos && (
              <div className="px-4 py-3 bg-muted/30 text-center">
                <Button
                  variant="outline"
                  size="sm"
                  onClick={handleLoadMore}
                  className="w-full"
                >
                  Load more ({filteredVideos.length - displayLimit} remaining of {filteredVideos.length} total)
                </Button>
              </div>
            )}
          </div>
        )}
      </div>

      {/* Navigation */}
      <div className="flex items-center justify-between pt-4 border-t">
        <Button variant="outline" onClick={onBack}>
          <ChevronLeft className="w-4 h-4 mr-2" />
          Back
        </Button>
        <Button onClick={onNext}>
          Continue
          <ChevronRight className="w-4 h-4 ml-2" />
        </Button>
      </div>
    </div>
  )
}

function VideoListItem({
  video,
  isSelected,
  features,
  onToggle,
}: {
  video: VideoInfo
  isSelected: boolean
  features?: DetectedFeatures
  onToggle: () => void
}) {
  const hasFeatures = features && (features.mediapipe || features.wilor || features.nlf)

  return (
    <div
      className={cn(
        'flex items-center gap-3 px-4 py-3 cursor-pointer hover:bg-muted/50 transition-colors',
        isSelected && 'bg-primary/5'
      )}
      onClick={onToggle}
    >
      <input
        type="checkbox"
        checked={isSelected}
        onChange={onToggle}
        onClick={(e) => e.stopPropagation()}
        className="w-4 h-4"
      />
      <FileVideo className="w-5 h-5 text-muted-foreground shrink-0" />
      <div className="flex-1 min-w-0">
        <p className="font-mono text-sm truncate">{video.name}</p>
        <p className="text-xs text-muted-foreground truncate">{video.path}</p>
      </div>
      {video.size_mb > 0 && (
        <span className="text-xs text-muted-foreground shrink-0">
          {formatFileSize(video.size_mb * 1024 * 1024)}
        </span>
      )}
      {hasFeatures && (
        <div className="flex items-center gap-1 shrink-0">
          {features?.mediapipe && (
            <span className="px-1.5 py-0.5 bg-blue-500/10 text-blue-600 text-[10px] font-medium rounded">
              MP
            </span>
          )}
          {features?.wilor && (
            <span className="px-1.5 py-0.5 bg-purple-500/10 text-purple-600 text-[10px] font-medium rounded">
              WiLoR
            </span>
          )}
          {features?.nlf && (
            <span className="px-1.5 py-0.5 bg-green-500/10 text-green-600 text-[10px] font-medium rounded">
              NLF
            </span>
          )}
        </div>
      )}
    </div>
  )
}
