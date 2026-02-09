import { useState, useRef, useEffect, useCallback } from 'react'
import {
  ChevronDown,
  FolderOpen,
  Plus,
  Trash2,
  Check,
  Loader2,
  Clock,
  Video,
} from 'lucide-react'
import { cn } from '@/lib/utils'
import { useWorkspaceStore } from '@/stores/workspaceStore'
import { Tooltip } from './ui/Tooltip'

// ============================================================================
// WorkspaceSwitcher
// ============================================================================

/**
 * Dropdown component for switching between workspaces.
 *
 * Shows the active workspace name as a trigger button. Clicking it opens
 * a dropdown listing all workspaces with name, path, video count, and
 * last accessed time. Clicking a workspace calls switchWorkspace(name).
 *
 * Design: Uses click-outside + Escape key pattern (consistent with
 * VideoSelectorPopover and TierSelector elsewhere in the app).
 * Positioned absolutely below the trigger.
 */
export function WorkspaceSwitcher({
  onCreateNew,
  className,
}: {
  /** Called when user clicks "New Workspace". If not provided, navigates to /datasets with create intent. */
  onCreateNew?: () => void
  className?: string
}) {
  const [isOpen, setIsOpen] = useState(false)
  const [confirmDelete, setConfirmDelete] = useState<string | null>(null)
  const containerRef = useRef<HTMLDivElement>(null)

  const {
    workspaces,
    activeWorkspaceName,
    isScanning,
    switchWorkspace,
    deleteWorkspace,
    listWorkspaces,
  } = useWorkspaceStore()

  // Refresh workspace list when dropdown opens
  useEffect(() => {
    if (isOpen) {
      listWorkspaces()
    }
  }, [isOpen, listWorkspaces])

  // Click-outside to close
  useEffect(() => {
    if (!isOpen) return
    const handleClick = (e: MouseEvent) => {
      if (containerRef.current && !containerRef.current.contains(e.target as Node)) {
        setIsOpen(false)
        setConfirmDelete(null)
      }
    }
    document.addEventListener('mousedown', handleClick)
    return () => document.removeEventListener('mousedown', handleClick)
  }, [isOpen])

  // Escape to close
  useEffect(() => {
    if (!isOpen) return
    const handleKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        setIsOpen(false)
        setConfirmDelete(null)
      }
    }
    document.addEventListener('keydown', handleKey)
    return () => document.removeEventListener('keydown', handleKey)
  }, [isOpen])

  const handleSwitch = useCallback(
    async (name: string) => {
      if (name === activeWorkspaceName) {
        setIsOpen(false)
        return
      }
      await switchWorkspace(name)
      setIsOpen(false)
    },
    [activeWorkspaceName, switchWorkspace]
  )

  const handleDelete = useCallback(
    async (name: string) => {
      if (confirmDelete !== name) {
        setConfirmDelete(name)
        return
      }
      await deleteWorkspace(name)
      setConfirmDelete(null)
    },
    [confirmDelete, deleteWorkspace]
  )

  const handleCreateNew = useCallback(() => {
    setIsOpen(false)
    onCreateNew?.()
  }, [onCreateNew])

  return (
    <div ref={containerRef} className={cn('relative', className)}>
      {/* Trigger button */}
      <button
        onClick={() => setIsOpen((prev) => !prev)}
        className={cn(
          'flex items-center gap-2 px-3 py-1.5 text-sm',
          'border border-border bg-card hover:bg-muted transition-colors',
          'focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-ring',
          isOpen && 'bg-muted'
        )}
        aria-expanded={isOpen}
        aria-haspopup="listbox"
        aria-label="Switch workspace"
      >
        <FolderOpen className="w-4 h-4 text-primary shrink-0" />
        <span className="font-medium truncate max-w-[160px]">
          {activeWorkspaceName || 'No workspace'}
        </span>
        {workspaces.length > 1 && (
          <span className="text-xs text-muted-foreground font-mono">
            {workspaces.length}
          </span>
        )}
        <ChevronDown
          className={cn(
            'w-3.5 h-3.5 text-muted-foreground transition-transform',
            isOpen && 'rotate-180'
          )}
        />
      </button>

      {/* Dropdown panel */}
      {isOpen && (
        <div
          className={cn(
            'absolute top-full left-0 mt-1 z-50',
            'w-80 max-h-[360px] overflow-y-auto',
            'bg-card border border-border shadow-lg',
            'animate-in fade-in-0 slide-in-from-top-1 duration-150'
          )}
          role="listbox"
          aria-label="Workspaces"
        >
          {/* Header */}
          <div className="px-3 py-2 border-b border-border">
            <p className="text-xs font-medium text-muted-foreground uppercase tracking-wider">
              Workspaces
            </p>
          </div>

          {/* Workspace list */}
          {workspaces.length === 0 ? (
            <div className="px-3 py-4 text-center text-sm text-muted-foreground">
              No workspaces created yet
            </div>
          ) : (
            <div className="py-1">
              {workspaces.map((ws) => {
                const isActive = ws.name === activeWorkspaceName
                const isDeleting = confirmDelete === ws.name

                return (
                  <div
                    key={ws.name}
                    className={cn(
                      'group flex items-start gap-3 px-3 py-2.5 cursor-pointer transition-colors',
                      isActive
                        ? 'bg-primary/10'
                        : 'hover:bg-muted'
                    )}
                    role="option"
                    aria-selected={isActive}
                    onClick={() => handleSwitch(ws.name)}
                  >
                    {/* Active indicator */}
                    <div className="pt-0.5 shrink-0 w-4">
                      {isActive ? (
                        <Check className="w-4 h-4 text-primary" />
                      ) : (
                        <FolderOpen className="w-4 h-4 text-muted-foreground" />
                      )}
                    </div>

                    {/* Content */}
                    <div className="flex-1 min-w-0">
                      <p className={cn(
                        'text-sm font-medium truncate',
                        isActive ? 'text-primary' : 'text-foreground'
                      )}>
                        {ws.name}
                      </p>
                      <p className="text-xs text-muted-foreground font-mono truncate mt-0.5">
                        {truncatePath(ws.folder_path)}
                      </p>
                      <div className="flex items-center gap-3 mt-1 text-xs text-muted-foreground">
                        <span className="flex items-center gap-1">
                          <Video className="w-3 h-3" />
                          {ws.video_count}
                        </span>
                        <span className="flex items-center gap-1">
                          <Clock className="w-3 h-3" />
                          {formatLastAccessed(ws.last_accessed)}
                        </span>
                      </div>
                    </div>

                    {/* Delete button */}
                    <div className="shrink-0 pt-0.5" onClick={(e) => e.stopPropagation()}>
                      {isDeleting ? (
                        <button
                          onClick={() => handleDelete(ws.name)}
                          className="px-2 py-1 text-xs text-destructive bg-destructive/10 border border-destructive/30 hover:bg-destructive/20 transition-colors"
                          aria-label={`Confirm delete ${ws.name}`}
                        >
                          Confirm
                        </button>
                      ) : (
                        <Tooltip content="Delete workspace (files kept)" side="left">
                          <button
                            onClick={() => handleDelete(ws.name)}
                            className="p-1 text-muted-foreground hover:text-destructive opacity-0 group-hover:opacity-100 transition-all"
                            aria-label={`Delete workspace ${ws.name}`}
                          >
                            <Trash2 className="w-3.5 h-3.5" />
                          </button>
                        </Tooltip>
                      )}
                    </div>
                  </div>
                )
              })}
            </div>
          )}

          {/* Create new workspace */}
          <div className="border-t border-border">
            <button
              onClick={handleCreateNew}
              className="flex items-center gap-2 w-full px-3 py-2.5 text-sm text-muted-foreground hover:text-foreground hover:bg-muted transition-colors"
              disabled={isScanning}
            >
              {isScanning ? (
                <Loader2 className="w-4 h-4 animate-spin" />
              ) : (
                <Plus className="w-4 h-4" />
              )}
              <span>New Workspace</span>
            </button>
          </div>
        </div>
      )}
    </div>
  )
}

// ============================================================================
// Helpers
// ============================================================================

/**
 * Truncate a file path to show the last 2-3 segments.
 * "/home/user/data/sign-language/corpus" -> ".../sign-language/corpus"
 */
function truncatePath(path: string, maxLen = 40): string {
  if (path.length <= maxLen) return path
  const parts = path.split('/')
  if (parts.length <= 3) return path
  // Show last 2 segments with ellipsis
  return '.../' + parts.slice(-2).join('/')
}

/**
 * Format an ISO timestamp as a relative time string.
 * "2026-02-07T15:30:00Z" -> "2h ago" or "3d ago"
 */
function formatLastAccessed(isoString: string): string {
  try {
    const date = new Date(isoString)
    const now = new Date()
    const diffMs = now.getTime() - date.getTime()
    const diffSec = Math.floor(diffMs / 1000)

    if (diffSec < 60) return 'just now'
    if (diffSec < 3600) return `${Math.floor(diffSec / 60)}m ago`
    if (diffSec < 86400) return `${Math.floor(diffSec / 3600)}h ago`
    if (diffSec < 604800) return `${Math.floor(diffSec / 86400)}d ago`
    return date.toLocaleDateString()
  } catch {
    return isoString
  }
}

export default WorkspaceSwitcher
