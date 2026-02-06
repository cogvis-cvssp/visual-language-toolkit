import { useCallback } from 'react'
import { useNavigate } from 'react-router-dom'
import {
  FolderOpen,
  RefreshCw,
  X,
  Video,
  FileText,
  Layers,
  Eye,
  Scissors,
  Zap,
  CheckCircle2,
  AlertTriangle,
} from 'lucide-react'
import { Button } from '@/components/ui/Button'
import { Card, CardContent } from '@/components/ui/Card'
import { cn } from '@/lib/utils'
import { WorkspaceSetup } from '@/components/WorkspaceSetup'
import { useWorkspaceStore } from '@/stores/workspaceStore'
import { useAppStore } from '@/stores/appStore'
import type { WorkspaceMatch, WorkspaceFileInfo } from '@/api'

// ============================================================================
// Main Datasets Page
// ============================================================================

export function Datasets() {
  const {
    sourcePath,
    sourceType,
    matches,
    unmatchedVideos,
    unmatchedElan,
    counts,
    isScanning,
    clearWorkspace,
    rescan,
  } = useWorkspaceStore()

  const hasWorkspace = sourceType !== 'none' && sourcePath

  if (!hasWorkspace) {
    return <NoWorkspaceView />
  }

  return (
    <div className="p-6 space-y-6 max-w-[1400px] mx-auto">
      {/* Header */}
      <WorkspaceHeader
        sourcePath={sourcePath}
        counts={counts}
        matchedCount={matches.length}
        isScanning={isScanning}
        onRescan={rescan}
        onClear={clearWorkspace}
      />

      {/* Item grid */}
      <WorkspaceGrid
        matches={matches}
        unmatchedVideos={unmatchedVideos}
        unmatchedElan={unmatchedElan}
      />
    </div>
  )
}

// ============================================================================
// No Workspace View -- shows WorkspaceSetup
// ============================================================================

function NoWorkspaceView() {
  const handleComplete = useCallback(() => {
    // Workspace is loaded, component will re-render to show the grid
    // No navigation needed since we stay on the same page
  }, [])

  return (
    <div className="p-6 max-w-[800px] mx-auto">
      <div className="mb-6">
        <h1 className="text-xl font-semibold mb-1">Workspace</h1>
        <p className="text-sm text-muted-foreground">
          Point to a directory containing your sign language data.
          Videos, ELAN annotations, and feature files will be automatically detected and paired.
        </p>
      </div>

      <Card>
        <CardContent className="p-4">
          <WorkspaceSetup onComplete={handleComplete} />
        </CardContent>
      </Card>
    </div>
  )
}

// ============================================================================
// Workspace Header
// ============================================================================

interface WorkspaceHeaderProps {
  sourcePath: string
  counts: Record<string, number>
  matchedCount: number
  isScanning: boolean
  onRescan: () => void
  onClear: () => void
}

function WorkspaceHeader({
  sourcePath,
  counts,
  matchedCount,
  isScanning,
  onRescan,
  onClear,
}: WorkspaceHeaderProps) {
  const totalVideos = counts.videos ?? 0
  const totalElan = counts.elan ?? 0
  const totalFeatures = counts.features ?? 0

  return (
    <div className="flex items-start justify-between gap-4">
      <div className="min-w-0">
        <div className="flex items-center gap-2 mb-1">
          <FolderOpen className="w-5 h-5 text-muted-foreground shrink-0" />
          <h1 className="text-xl font-semibold truncate">Workspace</h1>
        </div>
        <p className="font-mono text-xs text-muted-foreground truncate mb-2">
          {sourcePath}
        </p>
        <div className="flex items-center gap-4 text-xs font-mono text-muted-foreground">
          <span className="flex items-center gap-1">
            <Video className="w-3.5 h-3.5" />
            {totalVideos} videos
          </span>
          <span className="flex items-center gap-1">
            <FileText className="w-3.5 h-3.5" />
            {totalElan} annotations
          </span>
          <span className="flex items-center gap-1">
            <Layers className="w-3.5 h-3.5" />
            {totalFeatures} features
          </span>
          <span className="flex items-center gap-1 text-green-500">
            <CheckCircle2 className="w-3.5 h-3.5" />
            {matchedCount} matched
          </span>
        </div>
      </div>

      <div className="flex items-center gap-2 shrink-0">
        <Button
          variant="outline"
          size="sm"
          onClick={onRescan}
          disabled={isScanning}
        >
          <RefreshCw className={cn('w-3.5 h-3.5 mr-1.5', isScanning && 'animate-spin')} />
          Rescan
        </Button>
        <Button
          variant="ghost"
          size="sm"
          onClick={onClear}
          disabled={isScanning}
        >
          <X className="w-3.5 h-3.5 mr-1.5" />
          Clear
        </Button>
      </div>
    </div>
  )
}

// ============================================================================
// Workspace Grid
// ============================================================================

interface WorkspaceGridProps {
  matches: WorkspaceMatch[]
  unmatchedVideos: WorkspaceFileInfo[]
  unmatchedElan: WorkspaceFileInfo[]
}

function WorkspaceGrid({ matches, unmatchedVideos, unmatchedElan }: WorkspaceGridProps) {
  const navigate = useNavigate()
  const { loadInViewer, loadInSegmenter } = useAppStore()

  if (matches.length === 0 && unmatchedVideos.length === 0 && unmatchedElan.length === 0) {
    return (
      <div className="flex flex-col items-center justify-center p-12 text-center">
        <FolderOpen className="w-12 h-12 text-muted-foreground mb-4" />
        <h3 className="text-lg font-semibold mb-1">No files found</h3>
        <p className="text-sm text-muted-foreground">
          The workspace directory is empty or contains no recognized file types.
        </p>
      </div>
    )
  }

  return (
    <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 xl:grid-cols-4 gap-3">
      {/* Matched items */}
      {matches.map((match) => (
        <WorkspaceItemCard
          key={match.id}
          videoName={match.video.name}
          videoPath={match.video.path}
          sizeMb={match.video.size_mb}
          durationSec={match.video.duration_sec}
          elanName={match.elan?.name}
          elanPath={match.elan?.path}
          featureCount={match.features.length}
          isMatched={!!match.elan}
          onView={() => {
            loadInViewer(match.video.path)
            navigate('/viewer')
          }}
          onExtract={() => {
            navigate('/extract')
          }}
          onSegment={() => {
            loadInSegmenter(match.video.path, match.elan?.path)
            navigate('/segmenter')
          }}
        />
      ))}

      {/* Unmatched videos */}
      {unmatchedVideos.map((video) => (
        <WorkspaceItemCard
          key={video.path}
          videoName={video.name}
          videoPath={video.path}
          sizeMb={video.size_mb}
          durationSec={video.duration_sec}
          featureCount={0}
          isMatched={false}
          onView={() => {
            loadInViewer(video.path)
            navigate('/viewer')
          }}
          onExtract={() => {
            navigate('/extract')
          }}
          onSegment={() => {
            loadInSegmenter(video.path)
            navigate('/segmenter')
          }}
        />
      ))}

      {/* Unmatched ELAN (annotation-only cards) */}
      {unmatchedElan.map((elan) => (
        <Card key={elan.path} className="border-blue-500/30 bg-blue-500/5">
          <CardContent className="p-3">
            <div className="flex items-center gap-2 mb-2">
              <FileText className="w-4 h-4 text-blue-500 shrink-0" />
              <span className="font-mono text-xs truncate">{elan.name}</span>
            </div>
            <p className="text-xs text-muted-foreground">
              No matching video found. Add a video with stem "{elan.stem}" to pair.
            </p>
          </CardContent>
        </Card>
      ))}
    </div>
  )
}

// ============================================================================
// Workspace Item Card
// ============================================================================

interface WorkspaceItemCardProps {
  videoName: string
  videoPath: string
  sizeMb: number
  durationSec?: number
  elanName?: string
  elanPath?: string
  featureCount: number
  isMatched: boolean
  onView: () => void
  onExtract: () => void
  onSegment: () => void
}

function WorkspaceItemCard({
  videoName,
  sizeMb,
  durationSec,
  elanName,
  featureCount,
  isMatched,
  onView,
  onExtract,
  onSegment,
}: WorkspaceItemCardProps) {
  return (
    <Card
      className={cn(
        'group transition-colors hover:border-foreground/20',
        !isMatched && 'border-yellow-500/30'
      )}
    >
      <CardContent className="p-3 space-y-2.5">
        {/* Video thumbnail placeholder + name */}
        <div className="flex items-start gap-2.5">
          <div className="w-10 h-10 bg-muted flex items-center justify-center shrink-0">
            <Video className="w-5 h-5 text-muted-foreground" />
          </div>
          <div className="min-w-0 flex-1">
            <p className="font-mono text-xs truncate font-medium" title={videoName}>
              {videoName}
            </p>
            <div className="flex items-center gap-2 mt-0.5 text-xs text-muted-foreground">
              <span>{sizeMb.toFixed(1)} MB</span>
              {durationSec != null && (
                <span>{formatDurationShort(durationSec)}</span>
              )}
            </div>
          </div>
        </div>

        {/* Paired ELAN / warning */}
        {elanName ? (
          <div className="flex items-center gap-1.5 text-xs text-muted-foreground">
            <FileText className="w-3.5 h-3.5 shrink-0" />
            <span className="truncate font-mono">{elanName}</span>
          </div>
        ) : (
          <div className="flex items-center gap-1.5 text-xs text-yellow-500">
            <AlertTriangle className="w-3.5 h-3.5 shrink-0" />
            <span>No annotation paired</span>
          </div>
        )}

        {/* Feature badges */}
        {featureCount > 0 && (
          <div className="flex items-center gap-1.5">
            <span className="text-xs px-1.5 py-0.5 border border-border bg-muted text-muted-foreground font-mono">
              {featureCount} feature{featureCount !== 1 ? 's' : ''}
            </span>
          </div>
        )}

        {/* Actions */}
        <div className="flex items-center gap-1.5 pt-1 border-t border-border">
          <Button variant="ghost" size="xs" onClick={onView} className="flex-1">
            <Eye className="w-3.5 h-3.5 mr-1" />
            View
          </Button>
          <Button variant="ghost" size="xs" onClick={onExtract} className="flex-1">
            <Zap className="w-3.5 h-3.5 mr-1" />
            Extract
          </Button>
          <Button variant="ghost" size="xs" onClick={onSegment} className="flex-1">
            <Scissors className="w-3.5 h-3.5 mr-1" />
            Segment
          </Button>
        </div>
      </CardContent>
    </Card>
  )
}

// ============================================================================
// Helpers
// ============================================================================

function formatDurationShort(seconds: number): string {
  if (seconds < 60) return `${seconds.toFixed(0)}s`
  const mins = Math.floor(seconds / 60)
  const secs = Math.floor(seconds % 60)
  if (mins < 60) return `${mins}m${secs > 0 ? ` ${secs}s` : ''}`
  const hrs = Math.floor(mins / 60)
  const remainMins = mins % 60
  return `${hrs}h${remainMins > 0 ? ` ${remainMins}m` : ''}`
}
