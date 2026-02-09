/**
 * FileList - Panel showing all ELAN files in the current workspace.
 *
 * Reads workspace matches from useWorkspaceStore, filters to entries with ELAN files,
 * and allows switching between files. Shows dirty indicator for unsaved changes.
 * Supports Ctrl+P quick file picker with filter-as-you-type.
 */

import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { File, FileWarning, Search, X } from 'lucide-react'
import { cn } from '@/lib/utils'
import { useWorkspaceStore } from '@/stores/workspaceStore'
import { useAnnotationStore } from '@/stores/useAnnotationStore'
import { useAnnotationSessionManager } from '@/hooks/useAnnotationSession'

// ============================================================================
// Types
// ============================================================================

export interface FileListProps {
  /** Called when a file is selected; parent should update videoPath/elanPath */
  onFileSelect?: (elanPath: string, videoPath: string) => void
  className?: string
}

interface ElanFileEntry {
  elanPath: string
  elanName: string
  videoPath: string
  videoName: string
  segmentCount: number | null
}

// ============================================================================
// Component
// ============================================================================

export function FileList({ onFileSelect, className }: FileListProps) {
  const matches = useWorkspaceStore(s => s.matches)
  const sourcePath = useAnnotationStore(s => s.sourcePath)
  const isDirty = useAnnotationStore(s => s.isDirty)
  const session = useAnnotationSessionManager()

  const [searchOpen, setSearchOpen] = useState(false)
  const [searchQuery, setSearchQuery] = useState('')
  const searchInputRef = useRef<HTMLInputElement>(null)

  // Build file entries from workspace matches with ELAN files
  const entries: ElanFileEntry[] = useMemo(
    () =>
      matches
        .filter(m => m.elan?.path)
        .map(m => ({
          elanPath: m.elan!.path,
          elanName: m.elan!.name,
          videoPath: m.video.path,
          videoName: m.video.name,
          segmentCount: null, // Would require loading each file; skip for perf
        })),
    [matches],
  )

  // Filter entries by search query
  const filteredEntries = useMemo(() => {
    if (!searchQuery) return entries
    const q = searchQuery.toLowerCase()
    return entries.filter(
      e => e.elanName.toLowerCase().includes(q) || e.videoName.toLowerCase().includes(q),
    )
  }, [entries, searchQuery])

  // Ctrl+P to open quick file picker
  useEffect(() => {
    const handler = (e: KeyboardEvent) => {
      if ((e.ctrlKey || e.metaKey) && e.key === 'p') {
        e.preventDefault()
        setSearchOpen(prev => !prev)
        setSearchQuery('')
      }
      if (e.key === 'Escape' && searchOpen) {
        setSearchOpen(false)
        setSearchQuery('')
      }
    }
    window.addEventListener('keydown', handler)
    return () => window.removeEventListener('keydown', handler)
  }, [searchOpen])

  // Auto-focus search input when opened
  useEffect(() => {
    if (searchOpen && searchInputRef.current) {
      searchInputRef.current.focus()
    }
  }, [searchOpen])

  const handleFileSwitch = useCallback(
    async (entry: ElanFileEntry) => {
      // Skip if already viewing this file
      if (entry.elanPath === sourcePath) return

      // Prompt to save if dirty
      if (isDirty) {
        const shouldSave = window.confirm(
          'You have unsaved changes. Save before switching files?',
        )
        if (shouldSave) {
          await session.saveToFile()
        }
      }

      // Close current session and switch
      session.closeSession()
      session.createSession(entry.elanPath, entry.videoPath)

      if (onFileSelect) {
        onFileSelect(entry.elanPath, entry.videoPath)
      }

      // Close search if open
      setSearchOpen(false)
      setSearchQuery('')
    },
    [sourcePath, isDirty, session, onFileSelect],
  )

  if (entries.length === 0) {
    return (
      <div className={cn('text-xs text-muted-foreground p-2', className)}>
        No ELAN files in workspace
      </div>
    )
  }

  return (
    <div className={cn('flex flex-col', className)}>
      {/* Search bar */}
      {searchOpen && (
        <div className="flex items-center gap-1 px-2 py-1 border-b border-zinc-800">
          <Search className="w-3 h-3 text-zinc-500 flex-shrink-0" />
          <input
            ref={searchInputRef}
            type="text"
            value={searchQuery}
            onChange={e => setSearchQuery(e.target.value)}
            placeholder="Filter files..."
            className="flex-1 bg-transparent text-xs text-zinc-200 placeholder:text-zinc-500 outline-none"
          />
          <button
            type="button"
            onClick={() => {
              setSearchOpen(false)
              setSearchQuery('')
            }}
            className="text-zinc-500 hover:text-zinc-300"
          >
            <X className="w-3 h-3" />
          </button>
        </div>
      )}

      {/* File list */}
      <div className="flex flex-col max-h-[200px] overflow-y-auto">
        {filteredEntries.map(entry => {
          const isCurrent = entry.elanPath === sourcePath
          const showDirty = isCurrent && isDirty

          return (
            <button
              key={entry.elanPath}
              type="button"
              onClick={() => handleFileSwitch(entry)}
              className={cn(
                'flex items-center gap-2 px-2 py-1.5 text-left text-xs transition-colors',
                isCurrent
                  ? 'bg-blue-500/10 text-blue-400'
                  : 'text-zinc-400 hover:text-zinc-200 hover:bg-zinc-800/50',
              )}
            >
              {showDirty ? (
                <FileWarning className="w-3.5 h-3.5 text-yellow-400 flex-shrink-0" />
              ) : (
                <File className="w-3.5 h-3.5 flex-shrink-0" />
              )}
              <span className="truncate flex-1">{entry.elanName}</span>
              {showDirty && (
                <span className="w-1.5 h-1.5 rounded-full bg-yellow-400 flex-shrink-0" />
              )}
            </button>
          )
        })}

        {filteredEntries.length === 0 && searchQuery && (
          <div className="text-[10px] text-muted-foreground px-2 py-1.5">
            No matches for "{searchQuery}"
          </div>
        )}
      </div>

      {/* Footer: file count + search hint */}
      <div className="flex items-center justify-between px-2 py-1 border-t border-zinc-800 text-[10px] text-muted-foreground">
        <span>{entries.length} file{entries.length !== 1 ? 's' : ''}</span>
        {!searchOpen && (
          <button
            type="button"
            onClick={() => setSearchOpen(true)}
            className="hover:text-zinc-300 transition-colors"
          >
            <kbd className="px-1 py-0.5 rounded bg-zinc-800 font-mono">Ctrl+P</kbd>
          </button>
        )}
      </div>
    </div>
  )
}
