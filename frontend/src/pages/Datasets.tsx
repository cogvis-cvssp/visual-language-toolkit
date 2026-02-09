import { useCallback, useState, useEffect } from 'react'
import { useNavigate } from 'react-router-dom'
import {
  FolderOpen,
  RefreshCw,
  X,
  Plus,
  Video,
  FileText,
  Layers,
  Eye,
  Scissors,
  Zap,
  CheckCircle2,
  AlertTriangle,
  Unlink,
  Loader2,
} from 'lucide-react'
import { Button } from '@/components/ui/Button'
import { Card, CardContent } from '@/components/ui/Card'
import { cn } from '@/lib/utils'
import { WorkspaceSetup } from '@/components/WorkspaceSetup'
import { WorkspaceSwitcher } from '@/components/WorkspaceSwitcher'
import { Tooltip } from '@/components/ui/Tooltip'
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
    listWorkspaces,
  } = useWorkspaceStore()

  const { activeExtractionJobs } = useAppStore()
  const [showAddPanel, setShowAddPanel] = useState(false)
  const navigate = useNavigate()

  // Load workspace list on mount
  useEffect(() => {
    listWorkspaces()
  }, [listWorkspaces])

  const hasWorkspace = sourceType !== 'none' && sourcePath
  const runningJobs = activeExtractionJobs.filter(j => j.status === 'running')

  if (!hasWorkspace) {
    return <NoWorkspaceView />
  }

  return (
    <div className="p-8 space-y-6 max-w-[1600px] mx-auto">
      {/* Active jobs banner */}
      {runningJobs.length > 0 && (
        <button
          onClick={() => navigate('/')}
          className="w-full flex items-center gap-3 px-4 py-2.5 bg-orange-500/10 border border-orange-500/30 hover:bg-orange-500/15 transition-colors text-left"
        >
          <Loader2 className="w-4 h-4 text-orange-500 animate-spin shrink-0" />
          <span className="text-sm text-orange-600 dark:text-orange-400 font-medium">
            {runningJobs.length} extraction job{runningJobs.length !== 1 ? 's' : ''} running
          </span>
          <span className="text-xs text-muted-foreground ml-auto">Click to view</span>
        </button>
      )}

      {/* Header */}
      <WorkspaceHeader
        sourcePath={sourcePath}
        counts={counts}
        matchedCount={matches.length}
        isScanning={isScanning}
        showAddPanel={showAddPanel}
        onToggleAdd={() => setShowAddPanel((prev) => !prev)}
        onRescan={rescan}
        onClear={clearWorkspace}
      />

      {/* Add files panel (collapsible) */}
      {showAddPanel && (
        <Card>
          <CardContent className="p-4">
            <WorkspaceSetup onComplete={() => setShowAddPanel(false)} />
          </CardContent>
        </Card>
      )}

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
        <h1 className="text-xl font-semibold mb-1">Project</h1>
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
  showAddPanel: boolean
  onToggleAdd: () => void
  onRescan: () => void
  onClear: () => void
}

function WorkspaceHeader({
  sourcePath,
  counts,
  matchedCount,
  isScanning,
  showAddPanel,
  onToggleAdd,
  onRescan,
  onClear,
}: WorkspaceHeaderProps) {
  const totalVideos = counts.videos ?? 0
  const totalElan = counts.elan ?? 0
  const totalFeatures = counts.features ?? 0
  const navigate = useNavigate()

  return (
    <div className="flex items-start justify-between gap-4 pb-6 border-b border-border/60">
      <div className="min-w-0">
        <div className="flex items-center gap-3 mb-1">
          {/* Workspace switcher replaces static heading when multiple workspaces exist */}
          <WorkspaceSwitcher
            onCreateNew={() => navigate('/')}
          />
        </div>
        <p className="font-mono text-sm text-muted-foreground truncate mb-2 ml-0.5">
          {sourcePath}
        </p>
        <div className="flex items-center gap-3 text-sm font-mono text-muted-foreground ml-0.5">
          <span className="flex items-center gap-1 px-3 py-1.5 bg-muted/30 border border-border rounded">
            <Video className="w-3.5 h-3.5" />
            {totalVideos} videos
          </span>
          <span className="flex items-center gap-1 px-3 py-1.5 bg-muted/30 border border-border rounded">
            <FileText className="w-3.5 h-3.5" />
            {totalElan} annotations
          </span>
          <span className="flex items-center gap-1 px-3 py-1.5 bg-muted/30 border border-border rounded">
            <Layers className="w-3.5 h-3.5" />
            {totalFeatures} features
          </span>
          <span className="flex items-center gap-1 px-3 py-1.5 bg-green-500/15 border border-green-500/30 text-green-500 rounded">
            <CheckCircle2 className="w-3.5 h-3.5" />
            {matchedCount} matched
          </span>
        </div>
      </div>

      <div className="flex items-center gap-2 shrink-0">
        <Button
          variant={showAddPanel ? 'default' : 'outline'}
          size="default"
          onClick={onToggleAdd}
          disabled={isScanning}
          className="shadow-sm"
        >
          <Plus className="w-3.5 h-3.5 mr-1.5" />
          Add Files
        </Button>
        <Button
          variant="outline"
          size="default"
          onClick={onRescan}
          disabled={isScanning}
          className="shadow-sm"
        >
          <RefreshCw className={cn('w-3.5 h-3.5 mr-1.5', isScanning && 'animate-spin')} />
          Rescan
        </Button>
        <Button
          variant="ghost"
          size="default"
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
  const { detachVideo } = useWorkspaceStore()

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
    <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 xl:grid-cols-4 gap-4">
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
            navigate('/annotate')
          }}
          onExtract={() => {
            navigate('/')
          }}
          onSegment={() => {
            loadInSegmenter(match.video.path, match.elan?.path)
            navigate('/annotate?mode=segment')
          }}
          onDetach={() => detachVideo(match.video.path)}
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
            navigate('/annotate')
          }}
          onExtract={() => {
            navigate('/')
          }}
          onSegment={() => {
            loadInSegmenter(video.path)
            navigate('/annotate?mode=segment')
          }}
          onDetach={() => detachVideo(video.path)}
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
  onDetach?: () => void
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
  onDetach,
}: WorkspaceItemCardProps) {
  const [showDetachConfirm, setShowDetachConfirm] = useState(false)

  return (
    <Card
      className={cn(
        'group transition-all hover:shadow-lg hover:border-primary/20',
        !isMatched && 'border-yellow-500/30'
      )}
    >
      <CardContent className="p-3 space-y-2.5">
        {/* Video thumbnail placeholder + name */}
        <div className="flex items-start gap-2.5">
          <div className="w-16 h-16 bg-gradient-to-br from-muted to-muted/50 flex items-center justify-center shrink-0">
            <Video className="w-6 h-6 text-muted-foreground" />
          </div>
          <div className="min-w-0 flex-1">
            <p className="font-mono text-sm truncate font-semibold" title={videoName}>
              {videoName}
            </p>
            <div className="flex items-center gap-2 mt-0.5 text-xs text-muted-foreground">
              <span>{sizeMb.toFixed(1)} MB</span>
              {durationSec != null && (
                <span>{formatDurationShort(durationSec)}</span>
              )}
            </div>
          </div>

          {/* Detach button -- visible on hover */}
          {onDetach && (
            <Tooltip content="Remove from workspace (file not deleted)" side="left">
              <button
                onClick={(e) => {
                  e.stopPropagation()
                  if (showDetachConfirm) {
                    onDetach()
                    setShowDetachConfirm(false)
                  } else {
                    setShowDetachConfirm(true)
                    // Auto-reset confirmation after 3 seconds
                    setTimeout(() => setShowDetachConfirm(false), 3000)
                  }
                }}
                className={cn(
                  'p-1 transition-all shrink-0',
                  showDetachConfirm
                    ? 'text-destructive bg-destructive/10'
                    : 'text-muted-foreground hover:text-destructive opacity-0 group-hover:opacity-100'
                )}
                aria-label={showDetachConfirm ? `Confirm detach ${videoName}` : `Detach ${videoName}`}
              >
                <Unlink className="w-3.5 h-3.5" />
              </button>
            </Tooltip>
          )}
        </div>

        {/* Detach confirmation */}
        {showDetachConfirm && (
          <p className="text-xs text-destructive px-2 py-1.5 bg-destructive/10 border border-destructive/20 rounded-sm">
            Click again to detach. The file will not be deleted.
          </p>
        )}

        {/* Paired ELAN / warning */}
        {elanName ? (
          <div className="flex items-center gap-1.5 text-xs px-2 py-1 bg-green-500/10 border border-green-500/20 rounded-sm">
            <FileText className="w-3.5 h-3.5 shrink-0 text-green-500" />
            <span className="truncate font-mono text-green-600 dark:text-green-400">{elanName}</span>
          </div>
        ) : (
          <div className="flex items-center gap-1.5 text-xs px-2 py-1 bg-yellow-500/10 border border-yellow-500/30 rounded-sm">
            <AlertTriangle className="w-3.5 h-3.5 shrink-0 text-yellow-500" />
            <span className="text-yellow-600 dark:text-yellow-400">No annotation paired</span>
          </div>
        )}

        {/* Feature badges */}
        {featureCount > 0 && (
          <div className="flex items-center gap-1.5">
            <span className="text-xs px-2 py-0.5 bg-primary/10 text-primary border border-primary/30 font-mono">
              {featureCount} feature{featureCount !== 1 ? 's' : ''}
            </span>
          </div>
        )}

        {/* Actions */}
        <div className="flex items-center gap-1.5 pt-1 border-t border-border">
          <Button variant="ghost" size="sm" onClick={onView} className="flex-1 h-9">
            <Eye className="w-3.5 h-3.5 mr-1" />
            View
          </Button>
          <Button variant="ghost" size="sm" onClick={onExtract} className="flex-1 h-9">
            <Zap className="w-3.5 h-3.5 mr-1" />
            Extract
          </Button>
          <Button variant="ghost" size="sm" onClick={onSegment} className="flex-1 h-9">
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
