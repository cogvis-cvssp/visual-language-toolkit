import { useState, useRef, useCallback, useEffect } from 'react'
import {
  FolderOpen,
  Upload,
  Link,
  Search,
  Video,
  FileText,
  Layers,
  ChevronDown,
  Loader2,
  AlertCircle,
  CheckCircle2,
  Unlink,
  User,
} from 'lucide-react'
import { Button } from '@/components/ui/Button'
import { Input } from '@/components/ui/Input'
import { Card, CardContent } from '@/components/ui/Card'
import { cn } from '@/lib/utils'
import { useWorkspaceStore } from '@/stores/workspaceStore'
import type { WorkspaceMatch, WorkspaceFileInfo } from '@/api'

// ============================================================================
// Tab definitions
// ============================================================================

type TabId = 'directory' | 'upload' | 'url'

const TABS: { id: TabId; label: string; icon: typeof FolderOpen }[] = [
  { id: 'directory', label: 'Directory', icon: FolderOpen },
  { id: 'upload', label: 'Upload', icon: Upload },
  { id: 'url', label: 'From URL', icon: Link },
]

// Accepted file extensions for upload
const ACCEPTED_EXTENSIONS = '.mp4,.mov,.avi,.mkv,.webm,.eaf'

// ============================================================================
// WorkspaceSetup Component
// ============================================================================

export function WorkspaceSetup({ onComplete }: { onComplete?: () => void }) {
  const [activeTab, setActiveTab] = useState<TabId>('directory')

  const {
    matches,
    unmatchedVideos,
    unmatchedElan,
    features,
    scanError,
    counts,
  } = useWorkspaceStore()

  const hasResults =
    matches.length > 0 ||
    unmatchedVideos.length > 0 ||
    unmatchedElan.length > 0

  return (
    <div className="space-y-4">
      {/* Tab bar */}
      <div className="flex border-b border-border" role="tablist">
        {TABS.map((tab) => {
          const Icon = tab.icon
          const isActive = activeTab === tab.id
          return (
            <button
              key={tab.id}
              role="tab"
              aria-selected={isActive}
              onClick={() => setActiveTab(tab.id)}
              className={cn(
                'flex items-center gap-2 px-4 py-2.5 text-sm font-medium transition-colors border-b-2 -mb-px',
                isActive
                  ? 'border-primary text-foreground'
                  : 'border-transparent text-muted-foreground hover:text-foreground hover:border-border'
              )}
            >
              <Icon className="w-4 h-4" />
              {tab.label}
            </button>
          )
        })}
      </div>

      {/* Tab panels */}
      <div className="min-h-[160px]">
        {activeTab === 'directory' && <DirectoryTab />}
        {activeTab === 'upload' && <UploadTab />}
        {activeTab === 'url' && <UrlTab />}
      </div>

      {/* Error display */}
      {scanError && (
        <div className="flex items-start gap-3 p-3 border border-destructive/50 bg-destructive/10 text-sm">
          <AlertCircle className="w-4 h-4 text-destructive mt-0.5 shrink-0" />
          <div>
            <p className="font-medium text-destructive">Scan failed</p>
            <p className="text-muted-foreground mt-0.5">{scanError}</p>
          </div>
        </div>
      )}

      {/* Results panel */}
      {hasResults && (
        <ResultsPanel
          matches={matches}
          unmatchedVideos={unmatchedVideos}
          unmatchedElan={unmatchedElan}
          features={features}
          counts={counts}
          onComplete={onComplete}
        />
      )}
    </div>
  )
}

// ============================================================================
// Directory Tab
// ============================================================================

function DirectoryTab() {
  const [path, setPath] = useState('')
  const [workspaceName, setWorkspaceName] = useState('')
  const [nameWarning, setNameWarning] = useState('')
  const [recursive, setRecursive] = useState(true)
  const { createWorkspace, scanDirectory, isScanning, workspaces } = useWorkspaceStore()

  // Auto-derive workspace name from folder path
  const handlePathChange = useCallback(
    (newPath: string) => {
      setPath(newPath)
      // Only auto-fill if the user hasn't manually typed a name
      if (!workspaceName || workspaceName === deriveName(path)) {
        setWorkspaceName(deriveName(newPath))
      }
    },
    [workspaceName, path]
  )

  // Validate workspace name against existing workspaces
  useEffect(() => {
    const trimmed = workspaceName.trim()
    if (!trimmed) {
      setNameWarning('')
      return
    }
    const isDuplicate = workspaces.some(
      (w) => w.name.toLowerCase() === trimmed.toLowerCase()
    )
    setNameWarning(isDuplicate ? 'A workspace with this name already exists' : '')
  }, [workspaceName, workspaces])

  const handleScan = useCallback(() => {
    const trimmedPath = path.trim()
    const trimmedName = workspaceName.trim()
    if (!trimmedPath) return

    if (trimmedName) {
      // Use createWorkspace for named workspaces
      createWorkspace(trimmedName, trimmedPath, recursive)
    } else {
      // Fall back to scanDirectory for unnamed (creates "Default")
      scanDirectory(trimmedPath, recursive)
    }
  }, [path, workspaceName, recursive, createWorkspace, scanDirectory])

  const handleKeyDown = useCallback(
    (e: React.KeyboardEvent) => {
      if (e.key === 'Enter') handleScan()
    },
    [handleScan]
  )

  const canScan = path.trim() && !isScanning

  return (
    <div className="space-y-3">
      {/* Workspace name */}
      <div className="space-y-1">
        <label className="text-xs font-medium text-muted-foreground uppercase tracking-wider">
          Workspace Name
        </label>
        <Input
          placeholder="my-corpus (auto-derived from folder)"
          value={workspaceName}
          onChange={(e) => setWorkspaceName(e.target.value)}
          disabled={isScanning}
          aria-label="Workspace name"
          className={cn(nameWarning && 'border-yellow-500/50')}
        />
        {nameWarning && (
          <p className="text-xs text-yellow-500 flex items-center gap-1">
            <AlertCircle className="w-3 h-3" />
            {nameWarning}
          </p>
        )}
      </div>

      {/* Directory path */}
      <div className="flex gap-2">
        <Input
          variant="monospace"
          placeholder="/path/to/your/sign-language/data"
          value={path}
          onChange={(e) => handlePathChange(e.target.value)}
          onKeyDown={handleKeyDown}
          disabled={isScanning}
          className="flex-1"
          aria-label="Directory path"
        />
        <Button
          onClick={handleScan}
          disabled={!canScan}
        >
          {isScanning ? (
            <>
              <Loader2 className="w-4 h-4 mr-2 animate-spin" />
              Scanning...
            </>
          ) : (
            <>
              <Search className="w-4 h-4 mr-2" />
              Scan
            </>
          )}
        </Button>
      </div>

      <label className="flex items-center gap-2 text-sm text-muted-foreground cursor-pointer select-none">
        <input
          type="checkbox"
          checked={recursive}
          onChange={(e) => setRecursive(e.target.checked)}
          className="rounded-none border-border"
          disabled={isScanning}
        />
        Include subdirectories
      </label>

      <p className="text-xs text-muted-foreground">
        Point to a directory containing video files (.mp4, .mov, .avi, .mkv, .webm) and
        optionally ELAN annotations (.eaf) and extracted features (.h5).
        Files with matching stems will be automatically paired.
      </p>
    </div>
  )
}

/**
 * Derive a workspace name from a folder path.
 * "/home/user/data/sign-language/corpus" -> "corpus"
 */
function deriveName(path: string): string {
  const trimmed = path.trim().replace(/\/+$/, '')
  if (!trimmed) return ''
  const lastSegment = trimmed.split('/').pop() || ''
  return lastSegment
}

// ============================================================================
// Upload Tab
// ============================================================================

function UploadTab() {
  const [isDragOver, setIsDragOver] = useState(false)
  const [uploadingCount, setUploadingCount] = useState(0)
  const fileInputRef = useRef<HTMLInputElement>(null)
  const { uploadFiles, isScanning } = useWorkspaceStore()

  const handleFiles = useCallback(
    async (files: FileList | null) => {
      if (!files || files.length === 0) return
      setUploadingCount(files.length)
      await uploadFiles(Array.from(files))
      setUploadingCount(0)
    },
    [uploadFiles]
  )

  const handleDrop = useCallback(
    (e: React.DragEvent) => {
      e.preventDefault()
      setIsDragOver(false)
      handleFiles(e.dataTransfer.files)
    },
    [handleFiles]
  )

  const handleDragOver = useCallback((e: React.DragEvent) => {
    e.preventDefault()
    setIsDragOver(true)
  }, [])

  const handleDragLeave = useCallback((e: React.DragEvent) => {
    e.preventDefault()
    setIsDragOver(false)
  }, [])

  const isBusy = isScanning || uploadingCount > 0

  return (
    <div className="space-y-3">
      <div
        className={cn(
          'flex flex-col items-center justify-center p-8 border-2 border-dashed transition-colors cursor-pointer',
          isDragOver
            ? 'border-primary bg-primary/5'
            : 'border-border hover:border-muted-foreground',
          isBusy && 'pointer-events-none opacity-60'
        )}
        onDrop={handleDrop}
        onDragOver={handleDragOver}
        onDragLeave={handleDragLeave}
        onClick={() => fileInputRef.current?.click()}
        role="button"
        tabIndex={0}
        aria-label="Drop files here or click to browse"
        onKeyDown={(e) => {
          if (e.key === 'Enter' || e.key === ' ') fileInputRef.current?.click()
        }}
      >
        <input
          ref={fileInputRef}
          type="file"
          multiple
          accept={ACCEPTED_EXTENSIONS}
          onChange={(e) => handleFiles(e.target.files)}
          className="hidden"
          aria-hidden="true"
        />

        {isBusy ? (
          <>
            <Loader2 className="w-8 h-8 text-muted-foreground mb-3 animate-spin" />
            <p className="text-sm font-medium">
              Uploading {uploadingCount} file{uploadingCount !== 1 ? 's' : ''}...
            </p>
          </>
        ) : (
          <>
            <Upload className="w-8 h-8 text-muted-foreground mb-3" />
            <p className="text-sm font-medium">
              Drop videos or ELAN files here, or click to browse
            </p>
            <p className="text-xs text-muted-foreground mt-1">
              .mp4, .mov, .avi, .mkv, .webm, .eaf
            </p>
          </>
        )}
      </div>
    </div>
  )
}

// ============================================================================
// URL Tab
// ============================================================================

function UrlTab() {
  const [url, setUrl] = useState('')
  const [filename, setFilename] = useState('')
  const { fetchUrl, isScanning } = useWorkspaceStore()

  const handleDownload = useCallback(() => {
    const trimmed = url.trim()
    if (!trimmed) return
    fetchUrl(trimmed, filename.trim() || undefined)
  }, [url, filename, fetchUrl])

  return (
    <div className="space-y-3">
      <Input
        variant="monospace"
        placeholder="https://example.com/video.mp4"
        value={url}
        onChange={(e) => setUrl(e.target.value)}
        disabled={isScanning}
        aria-label="File URL"
      />
      <div className="flex gap-2">
        <Input
          placeholder="Optional filename (auto-detected if blank)"
          value={filename}
          onChange={(e) => setFilename(e.target.value)}
          disabled={isScanning}
          className="flex-1"
          aria-label="Optional filename"
        />
        <Button
          onClick={handleDownload}
          disabled={isScanning || !url.trim()}
        >
          {isScanning ? (
            <>
              <Loader2 className="w-4 h-4 mr-2 animate-spin" />
              Downloading...
            </>
          ) : (
            'Download'
          )}
        </Button>
      </div>
      <p className="text-xs text-muted-foreground">
        Download a video or ELAN file from a URL. The file will be saved to
        the workspace and included in the scan results.
      </p>
    </div>
  )
}

// ============================================================================
// Results Panel
// ============================================================================

interface ResultsPanelProps {
  matches: WorkspaceMatch[]
  unmatchedVideos: WorkspaceFileInfo[]
  unmatchedElan: WorkspaceFileInfo[]
  features: WorkspaceFileInfo[]
  counts: Record<string, number>
  onComplete?: () => void
}

function ResultsPanel({
  matches,
  unmatchedVideos,
  unmatchedElan,
  counts,
  onComplete,
}: ResultsPanelProps) {
  const totalVideos = (counts.videos ?? 0)
  const totalElan = (counts.elan ?? 0)
  const totalFeatures = (counts.features ?? 0)
  const matchedCount = matches.length

  return (
    <Card>
      <CardContent className="p-4 space-y-4">
        {/* Stats bar */}
        <div className="flex items-center gap-4 text-sm font-mono">
          <StatBadge icon={Video} label="videos" count={totalVideos} />
          <StatBadge icon={FileText} label="annotations" count={totalElan} />
          <StatBadge icon={Layers} label="features" count={totalFeatures} />
          <span className="text-muted-foreground">|</span>
          <span className="flex items-center gap-1.5">
            <CheckCircle2 className="w-3.5 h-3.5 text-green-500" />
            <span className="text-foreground">{matchedCount} matched</span>
          </span>
        </div>

        {/* Matched items */}
        {matches.length > 0 && (
          <div className="space-y-1">
            <h4 className="text-xs font-medium text-muted-foreground uppercase tracking-wider mb-2">
              Matched pairs
            </h4>
            {matches.map((match) => (
              <MatchRow key={match.id} match={match} />
            ))}
          </div>
        )}

        {/* Unmatched videos */}
        {unmatchedVideos.length > 0 && (
          <div className="space-y-1">
            <h4 className="text-xs font-medium text-muted-foreground uppercase tracking-wider mb-2">
              Unmatched videos
            </h4>
            {unmatchedVideos.map((video) => (
              <UnmatchedVideoRow key={video.path} video={video} />
            ))}
          </div>
        )}

        {/* Unmatched ELAN */}
        {unmatchedElan.length > 0 && (
          <div className="space-y-1">
            <h4 className="text-xs font-medium text-muted-foreground uppercase tracking-wider mb-2">
              Unmatched annotations
            </h4>
            {unmatchedElan.map((elan) => (
              <div
                key={elan.path}
                className="flex items-center gap-3 px-3 py-2 border border-blue-500/30 bg-blue-500/5 text-sm"
              >
                <FileText className="w-4 h-4 text-blue-500 shrink-0" />
                <span className="font-mono text-xs truncate flex-1">{elan.name}</span>
                <span className="text-xs text-muted-foreground">{elan.size_mb.toFixed(1)} MB</span>
              </div>
            ))}
            <p className="text-xs text-muted-foreground pl-3">
              These annotations have no matching video. Place videos with matching filenames
              in the same directory and rescan.
            </p>
          </div>
        )}

        {/* Annotator ID */}
        <AnnotatorIdInput />

        {/* Confirm button */}
        <div className="flex justify-end pt-2 border-t border-border">
          <Button onClick={onComplete}>
            Use this workspace
          </Button>
        </div>
      </CardContent>
    </Card>
  )
}

// ============================================================================
// Sub-components
// ============================================================================

function StatBadge({
  icon: Icon,
  label,
  count,
}: {
  icon: typeof Video
  label: string
  count: number
}) {
  return (
    <span className="flex items-center gap-1.5 text-muted-foreground">
      <Icon className="w-3.5 h-3.5" />
      <span className="text-foreground font-medium">{count}</span>
      {label}
    </span>
  )
}

/**
 * Input for setting the annotator ID used in ELAN exports.
 */
function AnnotatorIdInput() {
  const { annotatorId, setAnnotatorId } = useWorkspaceStore()
  const [value, setValue] = useState(annotatorId)
  const debounceRef = useRef<ReturnType<typeof setTimeout>>()

  // Sync from store if it changes externally
  useEffect(() => {
    setValue(annotatorId)
  }, [annotatorId])

  const handleChange = useCallback(
    (e: React.ChangeEvent<HTMLInputElement>) => {
      const newValue = e.target.value
      setValue(newValue)
      // Debounce the API call
      if (debounceRef.current) clearTimeout(debounceRef.current)
      debounceRef.current = setTimeout(() => {
        setAnnotatorId(newValue.trim())
      }, 500)
    },
    [setAnnotatorId]
  )

  return (
    <div className="space-y-1.5">
      <label className="flex items-center gap-1.5 text-xs font-medium text-muted-foreground uppercase tracking-wider">
        <User className="w-3.5 h-3.5" />
        Annotator ID
      </label>
      <Input
        placeholder="Your name or initials (used in ELAN exports)"
        value={value}
        onChange={handleChange}
        className="text-sm"
        aria-label="Annotator ID"
      />
      <p className="text-xs text-muted-foreground">
        This identifier will be included in ELAN annotation files you create or export.
      </p>
    </div>
  )
}

/**
 * A row for a matched video + ELAN pair.
 */
function MatchRow({ match }: { match: WorkspaceMatch }) {
  const { manualMatch } = useWorkspaceStore()

  return (
    <div className="flex items-center gap-3 px-3 py-2 border border-border bg-card text-sm group">
      {/* Video name */}
      <Video className="w-4 h-4 text-muted-foreground shrink-0" />
      <span className="font-mono text-xs truncate">{match.video.name}</span>

      {/* Paired ELAN */}
      {match.elan && (
        <>
          <span className="text-muted-foreground">+</span>
          <FileText className="w-4 h-4 text-muted-foreground shrink-0" />
          <span className="font-mono text-xs truncate text-muted-foreground">
            {match.elan.name}
          </span>
        </>
      )}

      {/* Feature badges */}
      {match.features.length > 0 && (
        <span className="ml-auto text-xs px-1.5 py-0.5 border border-border bg-muted text-muted-foreground font-mono">
          {match.features.length} feat
        </span>
      )}

      {/* Unpair button */}
      {match.elan && (
        <button
          onClick={() => manualMatch(match.video.path, null)}
          className="opacity-0 group-hover:opacity-100 transition-opacity p-1 hover:bg-muted text-muted-foreground hover:text-destructive"
          title="Unpair annotation"
          aria-label={`Unpair ${match.elan.name} from ${match.video.name}`}
        >
          <Unlink className="w-3.5 h-3.5" />
        </button>
      )}
    </div>
  )
}

/**
 * A row for an unmatched video with a dropdown to pair with available ELAN files.
 */
function UnmatchedVideoRow({ video }: { video: WorkspaceFileInfo }) {
  const [showDropdown, setShowDropdown] = useState(false)
  const { unmatchedElan, manualMatch } = useWorkspaceStore()

  const handlePair = useCallback(
    (elanPath: string) => {
      manualMatch(video.path, elanPath)
      setShowDropdown(false)
    },
    [video.path, manualMatch]
  )

  return (
    <div className="border border-yellow-500/30 bg-yellow-500/5">
      <div className="flex items-center gap-3 px-3 py-2 text-sm">
        <Video className="w-4 h-4 text-yellow-500 shrink-0" />
        <span className="font-mono text-xs truncate flex-1">{video.name}</span>
        <span className="text-xs text-muted-foreground">{video.size_mb.toFixed(1)} MB</span>

        {unmatchedElan.length > 0 && (
          <button
            onClick={() => setShowDropdown((prev) => !prev)}
            className="flex items-center gap-1 text-xs text-muted-foreground hover:text-foreground px-2 py-1 border border-border hover:bg-muted transition-colors"
            aria-label="Pair with annotation"
          >
            Pair
            <ChevronDown
              className={cn(
                'w-3 h-3 transition-transform',
                showDropdown && 'rotate-180'
              )}
            />
          </button>
        )}
      </div>

      {/* Dropdown to select ELAN file */}
      {showDropdown && unmatchedElan.length > 0 && (
        <div className="border-t border-yellow-500/20 bg-card">
          {unmatchedElan.map((elan) => (
            <button
              key={elan.path}
              onClick={() => handlePair(elan.path)}
              className="flex items-center gap-2 w-full px-3 py-1.5 text-xs text-left hover:bg-muted transition-colors"
            >
              <FileText className="w-3.5 h-3.5 text-muted-foreground" />
              <span className="font-mono truncate">{elan.name}</span>
            </button>
          ))}
        </div>
      )}
    </div>
  )
}

export default WorkspaceSetup
