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
  Cpu,
  Database,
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
import { useCorpusStatus, useRebuildCorpus, useSignersPerFile, useIngestionStatus } from '@/hooks/useCorpus'
import { useActiveWorkspaceName } from '@/components/WorkspaceDatasetSelector'
import { PathSegmentExtractor } from '@/components/PathSegmentExtractor'
import TierRoleManager from '@/components/TierRoleManager'
import { SearchPanel } from '@/components/SearchPanel'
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

  const workspace = useActiveWorkspaceName()
  const [showAddPanel, setShowAddPanel] = useState(false)
  const [showCreateNew, setShowCreateNew] = useState(false)

  // Load workspace list on mount
  useEffect(() => {
    listWorkspaces()
  }, [listWorkspaces])

  const hasWorkspace = sourceType !== 'none' && sourcePath

  if (!hasWorkspace || showCreateNew) {
    return (
      <NoWorkspaceView
        showBack={!!hasWorkspace}
        onBack={() => setShowCreateNew(false)}
        onComplete={() => setShowCreateNew(false)}
      />
    )
  }

  return (
    <div className="p-8 space-y-6 max-w-[1600px] mx-auto">
      {/* Header */}
      <WorkspaceHeader
        sourcePath={sourcePath}
        counts={counts}
        matchedCount={matches.length}
        isScanning={isScanning}
        showAddPanel={showAddPanel}
        onToggleAdd={() => setShowAddPanel((prev) => !prev)}
        onCreateNew={() => setShowCreateNew(true)}
        onRescan={rescan}
        onClear={clearWorkspace}
      />

      {/* Universal search */}
      <SearchPanel />

      {/* Corpus status card */}
      <CorpusStatusCard />

      {/* Path metadata extraction */}
      <PathSegmentExtractor />

      {/* Tier role classification */}
      <TierRoleManager />

      {/* Add files panel (collapsible) */}
      {showAddPanel && (
        <Card>
          <CardContent className="p-4">
            <WorkspaceSetup onComplete={() => setShowAddPanel(false)} mode="add" />
          </CardContent>
        </Card>
      )}

      {/* Item grid */}
      <WorkspaceGrid
        matches={matches}
        unmatchedVideos={unmatchedVideos}
        unmatchedElan={unmatchedElan}
        workspace={workspace}
      />
    </div>
  )
}

// ============================================================================
// No Workspace View -- shows WorkspaceSetup
// ============================================================================

function NoWorkspaceView({
  showBack,
  onBack,
  onComplete,
}: {
  showBack?: boolean
  onBack?: () => void
  onComplete?: () => void
}) {
  const handleComplete = useCallback(() => {
    onComplete?.()
  }, [onComplete])

  return (
    <div className="p-6 max-w-[800px] mx-auto">
      <div className="mb-6">
        <div className="flex items-center gap-3 mb-1">
          {showBack && (
            <Button variant="ghost" size="sm" onClick={onBack}>
              <X className="w-4 h-4 mr-1" />
              Cancel
            </Button>
          )}
          <h1 className="text-xl font-semibold">
            {showBack ? 'New Workspace' : 'Project'}
          </h1>
        </div>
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
  onCreateNew: () => void
  onRescan: () => void
  onClear: () => void | Promise<void>
}

function WorkspaceHeader({
  sourcePath,
  counts,
  matchedCount,
  isScanning,
  showAddPanel,
  onToggleAdd,
  onCreateNew,
  onRescan,
  onClear,
}: WorkspaceHeaderProps) {
  const totalVideos = counts.videos ?? 0
  const totalElan = counts.elan ?? 0
  const totalFeatures = counts.features ?? 0

  return (
    <div className="flex items-start justify-between gap-4 pb-6 border-b border-border/60">
      <div className="min-w-0">
        <div className="flex items-center gap-3 mb-1">
          {/* Workspace switcher replaces static heading when multiple workspaces exist */}
          <WorkspaceSwitcher
            onCreateNew={onCreateNew}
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
          variant="default"
          size="default"
          onClick={onCreateNew}
          disabled={isScanning}
          className="shadow-sm"
        >
          <Plus className="w-3.5 h-3.5 mr-1.5" />
          New Workspace
        </Button>
        <Button
          variant={showAddPanel ? 'default' : 'outline'}
          size="default"
          onClick={onToggleAdd}
          disabled={isScanning}
          className="shadow-sm"
        >
          <FolderOpen className="w-3.5 h-3.5 mr-1.5" />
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
  workspace?: string | null
}

function WorkspaceGrid({ matches, unmatchedVideos, unmatchedElan, workspace }: WorkspaceGridProps) {
  const navigate = useNavigate()
  const { loadInViewer } = useAppStore()
  const { detachVideo } = useWorkspaceStore()
  const { data: signersMap } = useSignersPerFile(workspace ?? undefined)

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

  // Build signer groups: map signer -> list of items (match or unmatched video)
  // A video may appear in multiple signer groups if it has multiple signers
  type GridItem = { type: 'match'; match: WorkspaceMatch } | { type: 'video'; video: WorkspaceFileInfo }

  const hasSignerData = signersMap && Object.keys(signersMap).length > 0
  const signerGroups: Record<string, GridItem[]> = {}
  const ungrouped: GridItem[] = []

  if (hasSignerData) {
    // Build lookup: eaf_path -> signers
    const eafToSigners = signersMap

    // Assign matched items to signer groups
    for (const match of matches) {
      const eafPath = match.elan?.path
      const signers = eafPath ? eafToSigners[eafPath] : undefined
      if (signers && signers.length > 0) {
        for (const signer of signers) {
          if (!signerGroups[signer]) signerGroups[signer] = []
          signerGroups[signer].push({ type: 'match', match })
        }
      } else {
        ungrouped.push({ type: 'match', match })
      }
    }

    // Unmatched videos go to ungrouped
    for (const video of unmatchedVideos) {
      ungrouped.push({ type: 'video', video })
    }
  }

  const sortedSigners = Object.keys(signerGroups).sort()

  const renderItem = (item: GridItem) => {
    if (item.type === 'match') {
      const match = item.match
      return (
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
            loadInViewer(match.video.path, match.elan?.path)
            navigate('/viewer')
          }}
          onProcess={() => navigate('/process')}
          onDetach={() => detachVideo(match.video.path)}
        />
      )
    }
    const video = item.video
    return (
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
        onProcess={() => navigate('/process')}
        onDetach={() => detachVideo(video.path)}
      />
    )
  }

  // If we have signer groups, render grouped layout
  if (hasSignerData && sortedSigners.length > 0) {
    return (
      <div className="space-y-6">
        {sortedSigners.map((signer) => (
          <div key={signer}>
            <div className="flex items-center gap-2 mb-3 pb-1.5 border-b border-border/40">
              <span className="text-sm font-semibold">{signer}</span>
              <span className="text-xs text-muted-foreground font-mono">
                {signerGroups[signer].length} video{signerGroups[signer].length !== 1 ? 's' : ''}
              </span>
            </div>
            <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 xl:grid-cols-4 gap-4">
              {signerGroups[signer].map(renderItem)}
            </div>
          </div>
        ))}

        {/* Ungrouped items (no signer metadata) */}
        {ungrouped.length > 0 && (
          <div>
            <div className="flex items-center gap-2 mb-3 pb-1.5 border-b border-border/40">
              <span className="text-sm font-semibold text-muted-foreground">No signer assigned</span>
              <span className="text-xs text-muted-foreground font-mono">
                {ungrouped.length} video{ungrouped.length !== 1 ? 's' : ''}
              </span>
            </div>
            <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 xl:grid-cols-4 gap-4">
              {ungrouped.map(renderItem)}
            </div>
          </div>
        )}

        {/* Unmatched ELAN */}
        {unmatchedElan.length > 0 && (
          <div>
            <div className="flex items-center gap-2 mb-3 pb-1.5 border-b border-border/40">
              <span className="text-sm font-semibold text-muted-foreground">Unmatched annotations</span>
              <span className="text-xs text-muted-foreground font-mono">
                {unmatchedElan.length} file{unmatchedElan.length !== 1 ? 's' : ''}
              </span>
            </div>
            <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 xl:grid-cols-4 gap-4">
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
          </div>
        )}
      </div>
    )
  }

  // Flat layout (no signer data available)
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
            loadInViewer(match.video.path, match.elan?.path)
            navigate('/viewer')
          }}
          onProcess={() => navigate('/process')}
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
            navigate('/viewer')
          }}
          onProcess={() => navigate('/process')}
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
  onProcess: () => void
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
  onProcess,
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
          <Button variant="ghost" size="sm" onClick={onProcess} className="flex-1 h-9">
            <Cpu className="w-3.5 h-3.5 mr-1" />
            Process
          </Button>
        </div>
      </CardContent>
    </Card>
  )
}

// ============================================================================
// Corpus Status Card
// ============================================================================

function CorpusStatusCard() {
  const { data: corpusStatus, isLoading } = useCorpusStatus()
  const rebuildMutation = useRebuildCorpus()
  const { data: ingestion } = useIngestionStatus()

  const isIngesting = ingestion?.running

  return (
    <Card>
      <CardContent className="p-3 space-y-2">
        <div className="flex items-center gap-4">
          <Database className="w-5 h-5 text-muted-foreground flex-shrink-0" />
          <div className="flex-1 min-w-0">
            <div className="flex items-center gap-3 text-sm">
              <span className="font-medium">Corpus</span>
              {isLoading ? (
                <Loader2 className="w-3 h-3 animate-spin text-muted-foreground" />
              ) : corpusStatus ? (
                <span className="text-muted-foreground font-mono text-xs">
                  {corpusStatus.file_count} files / {corpusStatus.segment_count} segments
                  {corpusStatus.last_updated && (
                    <> &middot; updated {new Date(corpusStatus.last_updated).toLocaleDateString()}</>
                  )}
                </span>
              ) : (
                <span className="text-muted-foreground text-xs">Not built yet</span>
              )}
            </div>
          </div>
          <Button
            variant="outline"
            size="sm"
            onClick={() => rebuildMutation.mutate()}
            disabled={rebuildMutation.isPending}
          >
            <RefreshCw className={cn('w-3.5 h-3.5 mr-1.5', rebuildMutation.isPending && 'animate-spin')} />
            Rebuild
          </Button>
          {rebuildMutation.isSuccess && (
            <span className="text-xs text-green-600 dark:text-green-400">
              {rebuildMutation.data.files_ingested} files ingested
            </span>
          )}
        </div>

        {/* Background ingestion progress */}
        {isIngesting && ingestion && (
          <div className="flex items-center gap-3 text-xs text-muted-foreground pl-9">
            <Loader2 className="w-3 h-3 animate-spin text-primary flex-shrink-0" />
            <span>
              Ingesting ELAN files: {ingestion.completed}/{ingestion.total}
              {ingestion.current_file && (
                <span className="font-mono ml-1.5">{ingestion.current_file}</span>
              )}
            </span>
            <div className="flex-1 h-1 bg-muted rounded-full overflow-hidden max-w-48">
              <div
                className="h-full bg-primary transition-all duration-500"
                style={{ width: `${ingestion.total > 0 ? (ingestion.completed / ingestion.total) * 100 : 0}%` }}
              />
            </div>
          </div>
        )}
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
