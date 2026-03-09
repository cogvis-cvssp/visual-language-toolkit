import { useState, useRef, useCallback, useEffect, useMemo } from 'react'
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
  ArrowLeft,
  Tag,
  X,
} from 'lucide-react'
import { Button } from '@/components/ui/Button'
import { Input } from '@/components/ui/Input'
import { Card, CardContent } from '@/components/ui/Card'
import { cn } from '@/lib/utils'
import { useWorkspaceStore } from '@/stores/workspaceStore'
import * as api from '@/api'
import type { WorkspaceMatch, WorkspaceFileInfo, DiscoverDirectoryResponse } from '@/api'
import { FilenameHighlighter, type FilenameAnnotationConfig } from './FilenameHighlighter'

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

export function WorkspaceSetup({
  onComplete,
  mode = 'create',
}: {
  onComplete?: () => void
  mode?: 'create' | 'add'
}) {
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
        {activeTab === 'directory' && <DirectoryTab onComplete={onComplete} mode={mode} />}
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

      {/* Results panel (for upload/url tabs only) */}
      {activeTab !== 'directory' && hasResults && (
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
// Directory Tab — Two-step flow: discover → select → create
// ============================================================================

type DirectoryPhase = 'input' | 'selection'

function DirectoryTab({ onComplete, mode = 'create' }: { onComplete?: () => void; mode?: 'create' | 'add' }) {
  const [phase, setPhase] = useState<DirectoryPhase>('input')
  const [path, setPath] = useState('')
  const [workspaceName, setWorkspaceName] = useState('')
  const [nameWarning, setNameWarning] = useState('')
  const [recursive, setRecursive] = useState(true)
  const [isScanning, setIsScanning] = useState(false)
  const [scanError, setScanError] = useState<string | null>(null)
  const [discovery, setDiscovery] = useState<DiscoverDirectoryResponse | null>(null)
  const [browse, setBrowse] = useState<api.BrowseResult | null>(null)
  const [browseLoading, setBrowseLoading] = useState(false)
  const [showBrowse, setShowBrowse] = useState(false)
  const browseRef = useRef<HTMLDivElement>(null)

  const { workspaces } = useWorkspaceStore()

  // Auto-derive workspace name from folder path
  const handlePathChange = useCallback(
    (newPath: string) => {
      setPath(newPath)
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

  const handleDiscover = useCallback(async () => {
    const trimmedPath = path.trim()
    if (!trimmedPath) return
    setIsScanning(true)
    setScanError(null)
    try {
      const result = await api.discoverDirectory(trimmedPath, recursive)
      setDiscovery(result)
      setPhase('selection')
    } catch (error) {
      const msg = error instanceof Error ? error.message : 'Failed to scan directory'
      if (!msg.includes('cancelled')) setScanError(msg)
    } finally {
      setIsScanning(false)
    }
  }, [path, recursive])

  const handleCancelScan = useCallback(async () => {
    try { await api.cancelScan() } catch { /* ignore */ }
  }, [])

  const doBrowse = useCallback(async (browsePath: string) => {
    if (!browsePath.trim()) return
    setBrowseLoading(true)
    try {
      const result = await api.browseDirectory(browsePath)
      setBrowse(result)
      setShowBrowse(true)
    } catch {
      setBrowse(null)
      setShowBrowse(false)
    } finally {
      setBrowseLoading(false)
    }
  }, [])

  const handleBrowseClick = useCallback((dirPath: string) => {
    handlePathChange(dirPath)
    doBrowse(dirPath)
  }, [handlePathChange, doBrowse])

  // Close browse dropdown on outside click
  useEffect(() => {
    const handler = (e: MouseEvent) => {
      if (browseRef.current && !browseRef.current.contains(e.target as Node)) {
        setShowBrowse(false)
      }
    }
    document.addEventListener('mousedown', handler)
    return () => document.removeEventListener('mousedown', handler)
  }, [])

  const handleKeyDown = useCallback(
    (e: React.KeyboardEvent) => {
      if (e.key === 'Enter') handleDiscover()
    },
    [handleDiscover]
  )

  const canScan = path.trim() && !isScanning

  if (phase === 'selection' && discovery) {
    return (
      <DiscoverySelectionPanel
        discovery={discovery}
        workspaceName={workspaceName.trim() || deriveName(path)}
        folderPath={path.trim()}
        recursive={recursive}
        onBack={() => setPhase('input')}
        onComplete={onComplete}
        mode={mode}
      />
    )
  }

  return (
    <div className="space-y-3">
      {/* Workspace name (hidden in add mode) */}
      {mode === 'create' && (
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
      )}

      {/* Directory path */}
      <div className="relative" ref={browseRef}>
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
            variant="outline"
            onClick={() => doBrowse(path.trim() || '/')}
            disabled={isScanning || browseLoading}
            title="Browse directories"
          >
            {browseLoading ? <Loader2 className="w-4 h-4 animate-spin" /> : <FolderOpen className="w-4 h-4" />}
          </Button>
          {isScanning ? (
            <Button variant="outline" onClick={handleCancelScan}>
              <X className="w-4 h-4 mr-2" />
              Cancel
            </Button>
          ) : (
            <Button onClick={handleDiscover} disabled={!canScan}>
              <Search className="w-4 h-4 mr-2" />
              Scan
            </Button>
          )}
        </div>

        {/* Browse dropdown */}
        {showBrowse && browse && (
          <div className="absolute z-50 mt-1 w-full max-h-64 overflow-y-auto rounded-lg border border-border bg-popover shadow-lg">
            <div className="px-3 py-2 border-b border-border flex items-center justify-between">
              <span className="text-xs font-mono text-muted-foreground truncate flex-1">{browse.path}</span>
              <span className="text-[10px] text-muted-foreground ml-2 whitespace-nowrap">
                {browse.file_counts.video > 0 && <span className="text-blue-400">{browse.file_counts.video} vid</span>}
                {browse.file_counts.elan > 0 && <span className="text-green-400 ml-1.5">{browse.file_counts.elan} eaf</span>}
              </span>
            </div>
            {browse.path !== '/' && (
              <button
                onClick={() => handleBrowseClick(browse.path.replace(/\/[^/]+$/, '') || '/')}
                className="flex w-full items-center gap-2 px-3 py-1.5 text-sm hover:bg-accent transition-colors text-muted-foreground"
              >
                <ArrowLeft className="w-3.5 h-3.5" />
                ..
              </button>
            )}
            {browse.dirs.length === 0 && (
              <div className="px-3 py-3 text-xs text-muted-foreground text-center">No subdirectories</div>
            )}
            {browse.dirs.map((d) => (
              <button
                key={d.path}
                onClick={() => handleBrowseClick(d.path)}
                onDoubleClick={() => { handlePathChange(d.path); setShowBrowse(false) }}
                className="flex w-full items-center gap-2 px-3 py-1.5 text-sm hover:bg-accent transition-colors"
              >
                <FolderOpen className="w-3.5 h-3.5 text-muted-foreground shrink-0" />
                <span className="truncate text-foreground">{d.name}</span>
              </button>
            ))}
          </div>
        )}
      </div>

      <label className="flex items-center gap-2 text-sm text-muted-foreground cursor-pointer select-none">
        <input
          type="checkbox"
          checked={recursive}
          onChange={(e) => setRecursive(e.target.checked)}
          className="rounded border-border"
          disabled={isScanning}
        />
        Include subdirectories
      </label>

      {scanError && (
        <div className="flex items-start gap-3 p-3 border border-destructive/50 bg-destructive/10 text-sm">
          <AlertCircle className="w-4 h-4 text-destructive mt-0.5 shrink-0" />
          <p className="text-muted-foreground">{scanError}</p>
        </div>
      )}

      <p className="text-xs text-muted-foreground">
        Point to a directory containing video files (.mp4, .mov, .avi, .mkv, .webm) and
        optionally ELAN annotations (.eaf) and extracted features (.h5).
        Files with matching stems will be automatically paired.
      </p>
    </div>
  )
}

// ============================================================================
// Discovery Selection Panel
// ============================================================================

interface DiscoverySelectionPanelProps {
  discovery: DiscoverDirectoryResponse
  workspaceName: string
  folderPath: string
  recursive: boolean
  onBack: () => void
  onComplete?: () => void
  mode?: 'create' | 'add'
}

function DiscoverySelectionPanel({
  discovery,
  workspaceName,
  folderPath,
  recursive,
  onBack,
  onComplete,
  mode = 'create',
}: DiscoverySelectionPanelProps) {
  // All video paths from discovery (matches + unmatched)
  const allVideoPaths = useMemo(() => {
    const paths = new Set<string>()
    for (const m of discovery.matches) paths.add(m.video.path)
    for (const v of discovery.unmatched_videos) paths.add(v.path)
    return paths
  }, [discovery])

  // Standalone ELAN files (not paired with any video)
  const standaloneElan = useMemo(() => {
    const pairedElanPaths = new Set(
      discovery.matches.filter((m) => m.elan).map((m) => m.elan!.path)
    )
    return discovery.elan_files.filter((e) => !pairedElanPaths.has(e.path))
  }, [discovery])

  // Videos that have a paired ELAN file
  const pairedVideoSet = useMemo(() => {
    const s = new Set<string>()
    for (const m of discovery.matches) {
      if (m.elan) s.add(m.video.path)
    }
    return s
  }, [discovery])

  const [selectedPaths, setSelectedPaths] = useState<Set<string>>(() => new Set(allVideoPaths))
  const [selectedElanPaths, setSelectedElanPaths] = useState<Set<string>>(
    () => new Set(standaloneElan.map((e) => e.path))
  )
  const [isCreating, setIsCreating] = useState(false)
  const [showFilenameAnnotation, setShowFilenameAnnotation] = useState(false)
  const [filenameConfig, setFilenameConfig] = useState<FilenameAnnotationConfig | null>(null)

  const { createWorkspace, addFolder, listWorkspaces } = useWorkspaceStore()

  // Build a combined list of all videos with their match info
  const allVideos = useMemo(() => {
    const list: { video: WorkspaceFileInfo; elan: WorkspaceFileInfo | null }[] = []
    for (const m of discovery.matches) {
      list.push({ video: m.video, elan: m.elan ?? null })
    }
    for (const v of discovery.unmatched_videos) {
      list.push({ video: v, elan: null })
    }
    return list
  }, [discovery])

  // Videos without ELAN that are currently selected
  const selectedWithoutElan = useMemo(() => {
    return allVideos
      .filter((v) => selectedPaths.has(v.video.path) && !pairedVideoSet.has(v.video.path))
      .map((v) => v.video)
  }, [allVideos, selectedPaths, pairedVideoSet])

  // Videos for filename highlighter (only selected videos without ELAN)
  const videosForHighlighter = useMemo(
    () => selectedWithoutElan.map((v) => ({ path: v.path, stem: v.stem })),
    [selectedWithoutElan]
  )

  const handleToggle = useCallback((path: string) => {
    setSelectedPaths((prev) => {
      const next = new Set(prev)
      if (next.has(path)) next.delete(path)
      else next.add(path)
      return next
    })
  }, [])

  const handleToggleElan = useCallback((path: string) => {
    setSelectedElanPaths((prev) => {
      const next = new Set(prev)
      if (next.has(path)) next.delete(path)
      else next.add(path)
      return next
    })
  }, [])

  const handleSelectAll = useCallback(() => {
    setSelectedPaths(new Set(allVideoPaths))
    setSelectedElanPaths(new Set(standaloneElan.map((e) => e.path)))
  }, [allVideoPaths, standaloneElan])

  const handleDeselectAll = useCallback(() => {
    setSelectedPaths(new Set())
    setSelectedElanPaths(new Set())
  }, [])

  const handleCreate = useCallback(async () => {
    const hasAnything = selectedPaths.size > 0 || selectedElanPaths.size > 0
    if (!hasAnything) return
    setIsCreating(true)
    try {
      if (mode === 'add') {
        await addFolder(folderPath, recursive)
      } else {
        // Pass selected video paths (or undefined for all if all selected)
        const videoPaths = selectedPaths.size > 0 ? Array.from(selectedPaths) : undefined
        await createWorkspace(workspaceName, folderPath, recursive, videoPaths)
      }

      // If filename annotations were configured, ingest them (both create and add modes)
      if (showFilenameAnnotation && filenameConfig && filenameConfig.entries.length > 0) {
        await api.ingestFromFilenames(filenameConfig.entries, filenameConfig.tierName)
      }

      await listWorkspaces()
      onComplete?.()
    } catch (error) {
      // Error is handled by workspace store
    } finally {
      setIsCreating(false)
    }
  }, [
    selectedPaths,
    selectedElanPaths,
    workspaceName,
    folderPath,
    recursive,
    mode,
    addFolder,
    createWorkspace,
    showFilenameAnnotation,
    filenameConfig,
    listWorkspaces,
    onComplete,
  ])

  const selectedVideoCount = selectedPaths.size
  const selectedElanCount = selectedElanPaths.size
  const totalVideoCount = allVideoPaths.size
  const totalFileCount = totalVideoCount + standaloneElan.length
  const hasAnythingSelected = selectedVideoCount > 0 || selectedElanCount > 0

  // Build a concise label for the create button
  const createLabel = useMemo(() => {
    const parts: string[] = []
    if (selectedVideoCount > 0) {
      parts.push(`${selectedVideoCount} video${selectedVideoCount !== 1 ? 's' : ''}`)
    }
    if (selectedElanCount > 0) {
      parts.push(`${selectedElanCount} annotation${selectedElanCount !== 1 ? 's' : ''}`)
    }
    return parts.length > 0 ? parts.join(' + ') : 'no files'
  }, [selectedVideoCount, selectedElanCount])

  return (
    <Card>
      <CardContent className="p-4 space-y-4">
        {/* Stats bar */}
        <div className="flex items-center gap-4 text-sm font-mono">
          <StatBadge icon={Video} label="videos" count={discovery.videos.length} />
          <StatBadge icon={FileText} label="annotations" count={discovery.elan_files.length} />
          <StatBadge icon={Layers} label="features" count={discovery.feature_files.length} />
        </div>

        {/* Selection controls */}
        <div className="flex items-center justify-between">
          <span className="text-sm text-muted-foreground">
            <span className="text-foreground font-medium">{selectedVideoCount + selectedElanCount}</span> of{' '}
            <span className="text-foreground font-medium">{totalFileCount}</span> files selected
          </span>
          <div className="flex gap-2">
            <button
              onClick={handleSelectAll}
              className="text-xs text-primary hover:underline"
            >
              Select all
            </button>
            <span className="text-muted-foreground">|</span>
            <button
              onClick={handleDeselectAll}
              className="text-xs text-primary hover:underline"
            >
              Deselect all
            </button>
          </div>
        </div>

        {/* Video list with checkboxes */}
        {allVideos.length > 0 && (
          <div className="border border-border max-h-64 overflow-y-auto">
            {allVideos.map(({ video, elan }) => (
              <label
                key={video.path}
                className={cn(
                  'flex items-center gap-3 px-3 py-2 text-sm border-b border-border/50 last:border-b-0 cursor-pointer transition-colors',
                  selectedPaths.has(video.path)
                    ? 'bg-card hover:bg-muted/50'
                    : 'bg-muted/30 opacity-60 hover:opacity-80'
                )}
              >
                <input
                  type="checkbox"
                  checked={selectedPaths.has(video.path)}
                  onChange={() => handleToggle(video.path)}
                  className="shrink-0"
                />
                <Video className="w-4 h-4 text-muted-foreground shrink-0" />
                <span className="font-mono text-xs truncate flex-1">{video.name}</span>
                {elan && (
                  <span className="flex items-center gap-1 text-xs text-green-600">
                    <FileText className="w-3 h-3" />
                    {elan.name}
                  </span>
                )}
                <span className="text-xs text-muted-foreground shrink-0">
                  {video.size_mb.toFixed(1)} MB
                </span>
              </label>
            ))}
          </div>
        )}

        {/* Standalone ELAN files (not paired with a video) */}
        {standaloneElan.length > 0 && (
          <div className="space-y-2">
            <h4 className="text-xs font-medium text-muted-foreground uppercase tracking-wider">
              Standalone Annotations ({standaloneElan.length})
            </h4>
            <div className="border border-border max-h-48 overflow-y-auto">
              {standaloneElan.map((elan) => (
                <label
                  key={elan.path}
                  className={cn(
                    'flex items-center gap-3 px-3 py-2 text-sm border-b border-border/50 last:border-b-0 cursor-pointer transition-colors',
                    selectedElanPaths.has(elan.path)
                      ? 'bg-card hover:bg-muted/50'
                      : 'bg-muted/30 opacity-60 hover:opacity-80'
                  )}
                >
                  <input
                    type="checkbox"
                    checked={selectedElanPaths.has(elan.path)}
                    onChange={() => handleToggleElan(elan.path)}
                    className="shrink-0"
                  />
                  <FileText className="w-4 h-4 text-blue-500 shrink-0" />
                  <span className="font-mono text-xs truncate flex-1">{elan.name}</span>
                  <span className="text-xs text-muted-foreground shrink-0">
                    {elan.size_mb.toFixed(1)} MB
                  </span>
                </label>
              ))}
            </div>
            <p className="text-xs text-muted-foreground">
              These ELAN files will be ingested into the corpus database for analysis.
              {allVideos.length > 0 && ' Place videos with matching filenames to enable playback.'}
            </p>
          </div>
        )}

        {/* Paired ELAN info (when there are paired ones) */}
        {allVideos.length > 0 && discovery.matches.filter((m) => m.elan).length > 0 && (
          <div className="text-xs text-muted-foreground">
            {discovery.matches.filter((m) => m.elan).length} annotation(s) paired with videos (included automatically).
          </div>
        )}

        {/* Filename annotation toggle */}
        {selectedWithoutElan.length > 0 && (
          <div className="space-y-3 border-t border-border pt-3">
            <label className="flex items-center gap-2 text-sm cursor-pointer select-none">
              <input
                type="checkbox"
                checked={showFilenameAnnotation}
                onChange={(e) => setShowFilenameAnnotation(e.target.checked)}
              />
              <Tag className="w-4 h-4 text-muted-foreground" />
              <span>Create annotations from filenames</span>
              <span className="text-xs text-muted-foreground">
                ({selectedWithoutElan.length} video{selectedWithoutElan.length !== 1 ? 's' : ''} without ELAN)
              </span>
            </label>

            {showFilenameAnnotation && videosForHighlighter.length > 0 && (
              <FilenameHighlighter
                videos={videosForHighlighter}
                onChange={setFilenameConfig}
              />
            )}
          </div>
        )}

        {/* Empty state */}
        {allVideos.length === 0 && standaloneElan.length === 0 && (
          <div className="text-center py-6 text-muted-foreground">
            <AlertCircle className="w-8 h-8 mx-auto mb-2 opacity-50" />
            <p className="text-sm">No video or ELAN files found in this directory.</p>
          </div>
        )}

        {/* Footer */}
        <div className="flex items-center justify-between pt-2 border-t border-border">
          <Button variant="ghost" onClick={onBack} disabled={isCreating}>
            <ArrowLeft className="w-4 h-4 mr-2" />
            Back
          </Button>
          <Button
            onClick={handleCreate}
            disabled={!hasAnythingSelected || isCreating}
          >
            {isCreating ? (
              <>
                <Loader2 className="w-4 h-4 mr-2 animate-spin" />
                {mode === 'add' ? 'Adding...' : 'Creating...'}
              </>
            ) : mode === 'add' ? (
              <>Add {createLabel} to workspace</>
            ) : (
              <>
                Create &ldquo;{workspaceName}&rdquo; with {createLabel}
              </>
            )}
          </Button>
        </div>
      </CardContent>
    </Card>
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
  const fileInputRef = useRef<HTMLInputElement>(null)
  const { uploadFiles, isScanning, uploadProgress } = useWorkspaceStore()

  const handleFiles = useCallback(
    async (files: FileList | null) => {
      if (!files || files.length === 0) return
      await uploadFiles(Array.from(files))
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

  const isBusy = isScanning || uploadProgress !== null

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
          <div className="text-center">
            <Loader2 className="w-8 h-8 text-muted-foreground mb-3 animate-spin mx-auto" />
            {uploadProgress ? (
              <>
                <p className="text-sm font-medium">
                  Uploading {uploadProgress.completed + 1} of {uploadProgress.total}
                </p>
                <p className="text-xs text-muted-foreground mt-1 font-mono truncate max-w-xs mx-auto">
                  {uploadProgress.currentFile}
                </p>
                <div className="w-full max-w-xs mx-auto mt-3 h-1.5 bg-muted rounded-full overflow-hidden">
                  <div
                    className="h-full bg-primary transition-all duration-300"
                    style={{ width: `${((uploadProgress.completed + 1) / uploadProgress.total) * 100}%` }}
                  />
                </div>
              </>
            ) : (
              <p className="text-sm font-medium">Processing...</p>
            )}
          </div>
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
// Results Panel (for upload/url tabs)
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

function AnnotatorIdInput() {
  const { annotatorId, setAnnotatorId } = useWorkspaceStore()
  const [value, setValue] = useState(annotatorId)
  const debounceRef = useRef<ReturnType<typeof setTimeout>>()

  useEffect(() => {
    setValue(annotatorId)
  }, [annotatorId])

  const handleChange = useCallback(
    (e: React.ChangeEvent<HTMLInputElement>) => {
      const newValue = e.target.value
      setValue(newValue)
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

function MatchRow({ match }: { match: WorkspaceMatch }) {
  const { manualMatch } = useWorkspaceStore()

  return (
    <div className="flex items-center gap-3 px-3 py-2 border border-border bg-card text-sm group">
      <Video className="w-4 h-4 text-muted-foreground shrink-0" />
      <span className="font-mono text-xs truncate">{match.video.name}</span>

      {match.elan && (
        <>
          <span className="text-muted-foreground">+</span>
          <FileText className="w-4 h-4 text-muted-foreground shrink-0" />
          <span className="font-mono text-xs truncate text-muted-foreground">
            {match.elan.name}
          </span>
        </>
      )}

      {match.features.length > 0 && (
        <span className="ml-auto text-xs px-1.5 py-0.5 border border-border bg-muted text-muted-foreground font-mono">
          {match.features.length} feat
        </span>
      )}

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
