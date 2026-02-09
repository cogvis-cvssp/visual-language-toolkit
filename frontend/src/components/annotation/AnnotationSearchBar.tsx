/**
 * AnnotationSearchBar - Inline search within annotation workspace
 *
 * Searches local segments (current file) and workspace-wide via the
 * cross-dataset search API. Results grouped as "In this file" / "In workspace".
 * Ctrl+F focuses the search input.
 */

import { forwardRef, useCallback, useEffect, useImperativeHandle, useMemo, useRef, useState } from 'react'
import { Search, X, MapPin, Clock, ChevronDown, ChevronRight } from 'lucide-react'
import { cn, formatTime } from '@/lib/utils'
import { useAnnotationStore, type AnnotationSegment } from '@/stores/useAnnotationStore'
import { searchGlosses, type GlossSearchResult } from '@/api'

// ============================================================================
// Types
// ============================================================================

export interface AnnotationSearchBarProps {
  /** Called when user clicks a local result to seek video */
  onSeek?: (time: number) => void
  className?: string
}

export interface AnnotationSearchBarHandle {
  setQuery: (q: string) => void
}

interface LocalResult {
  segment: AnnotationSegment
  tierColor: string
}

// ============================================================================
// Component
// ============================================================================

export const AnnotationSearchBar = forwardRef<AnnotationSearchBarHandle, AnnotationSearchBarProps>(
  function AnnotationSearchBar({ onSeek, className }, ref) {
    const [query, setQuery] = useState('')
    const [isExpanded, setIsExpanded] = useState(false)
    const [workspaceResults, setWorkspaceResults] = useState<GlossSearchResult[]>([])
    const [isSearching, setIsSearching] = useState(false)
    const [showLocal, setShowLocal] = useState(true)
    const [showWorkspace, setShowWorkspace] = useState(true)
    const inputRef = useRef<HTMLInputElement>(null)
    const debounceRef = useRef<ReturnType<typeof setTimeout> | null>(null)

    const segments = useAnnotationStore(s => s.segments)
    const tiers = useAnnotationStore(s => s.tiers)

    // Expose setQuery to parent via ref
    useImperativeHandle(ref, () => ({
      setQuery: (q: string) => {
        setQuery(q)
        setIsExpanded(true)
        inputRef.current?.focus()
      },
    }))

    // Ctrl+F to focus
    useEffect(() => {
      const handler = (e: KeyboardEvent) => {
        if ((e.ctrlKey || e.metaKey) && e.key === 'f') {
          const tag = (e.target as HTMLElement).tagName
          if (tag === 'INPUT' || tag === 'TEXTAREA') return
          e.preventDefault()
          inputRef.current?.focus()
          setIsExpanded(true)
        }
      }
      window.addEventListener('keydown', handler)
      return () => window.removeEventListener('keydown', handler)
    }, [])

    // Build tier color map
    const tierColorMap = useMemo(() => {
      const map = new Map<string, string>()
      for (const t of tiers) {
        map.set(t.name, t.color)
      }
      return map
    }, [tiers])

    // Local search: filter current file segments by label
    const localResults: LocalResult[] = useMemo(() => {
      if (!query.trim()) return []
      const q = query.trim().toLowerCase()
      return segments
        .filter(s => s.label.toLowerCase().includes(q))
        .map(s => ({
          segment: s,
          tierColor: tierColorMap.get(s.tier) || '#6b7280',
        }))
    }, [query, segments, tierColorMap])

    // Workspace search: debounced API call
    useEffect(() => {
      if (debounceRef.current) clearTimeout(debounceRef.current)

      if (query.trim().length < 2) {
        setWorkspaceResults([])
        setIsSearching(false)
        return
      }

      setIsSearching(true)
      debounceRef.current = setTimeout(async () => {
        try {
          const resp = await searchGlosses(query.trim(), { limit: 20 })
          setWorkspaceResults(resp.results)
        } catch {
          setWorkspaceResults([])
        } finally {
          setIsSearching(false)
        }
      }, 300)

      return () => {
        if (debounceRef.current) clearTimeout(debounceRef.current)
      }
    }, [query])

    const handleSeekLocal = useCallback(
      (seg: AnnotationSegment) => {
        onSeek?.(seg.start)
        useAnnotationStore.getState().selectSegment(seg.id)
      },
      [onSeek],
    )

    const handleClear = useCallback(() => {
      setQuery('')
      setWorkspaceResults([])
      inputRef.current?.focus()
    }, [])

    const hasResults = localResults.length > 0 || workspaceResults.length > 0

    return (
      <div className={cn('flex flex-col', className)}>
        {/* Search input */}
        <div className="relative">
          <Search className="absolute left-2.5 top-1/2 -translate-y-1/2 w-3.5 h-3.5 text-zinc-500" />
          <input
            ref={inputRef}
            type="text"
            value={query}
            onChange={e => {
              setQuery(e.target.value)
              setIsExpanded(true)
            }}
            onFocus={() => setIsExpanded(true)}
            placeholder="Search annotations (Ctrl+F)"
            className="w-full h-8 pl-8 pr-8 text-xs bg-zinc-800 border border-zinc-700 rounded text-zinc-200 placeholder:text-zinc-500 focus:outline-none focus:border-zinc-500 focus:ring-1 focus:ring-zinc-500"
          />
          {query && (
            <button
              type="button"
              onClick={handleClear}
              className="absolute right-2 top-1/2 -translate-y-1/2 p-0.5 rounded hover:bg-zinc-700"
            >
              <X className="w-3 h-3 text-zinc-400" />
            </button>
          )}
        </div>

        {/* Results */}
        {isExpanded && query.trim() && (
          <div className="mt-1 max-h-[400px] overflow-y-auto border border-zinc-800 rounded bg-zinc-900/90">
            {/* Searching indicator */}
            {isSearching && (
              <div className="px-3 py-2 text-[10px] text-zinc-500">Searching workspace...</div>
            )}

            {/* In this file */}
            {localResults.length > 0 && (
              <div>
                <button
                  type="button"
                  onClick={() => setShowLocal(p => !p)}
                  className="flex items-center gap-1.5 w-full px-3 py-1.5 text-[10px] font-medium text-zinc-400 hover:text-zinc-200 bg-zinc-800/50"
                >
                  {showLocal ? <ChevronDown className="w-3 h-3" /> : <ChevronRight className="w-3 h-3" />}
                  In this file ({localResults.length})
                </button>
                {showLocal &&
                  localResults.map(({ segment, tierColor }) => (
                    <button
                      key={segment.id}
                      type="button"
                      onClick={() => handleSeekLocal(segment)}
                      className="flex items-center gap-2 w-full px-3 py-1.5 text-left hover:bg-zinc-800 transition-colors"
                    >
                      <div
                        className="w-2 h-2 rounded-full flex-shrink-0"
                        style={{ backgroundColor: tierColor }}
                      />
                      <span className="text-xs text-zinc-200 truncate flex-1">
                        <HighlightMatch text={segment.label} query={query} />
                      </span>
                      <span className="text-[10px] text-zinc-500 flex-shrink-0">{segment.tier}</span>
                      <span className="text-[10px] text-zinc-500 tabular-nums flex-shrink-0 flex items-center gap-0.5">
                        <Clock className="w-2.5 h-2.5" />
                        {formatTime(segment.start)}
                      </span>
                    </button>
                  ))}
              </div>
            )}

            {/* In workspace */}
            {workspaceResults.length > 0 && (
              <div>
                <button
                  type="button"
                  onClick={() => setShowWorkspace(p => !p)}
                  className="flex items-center gap-1.5 w-full px-3 py-1.5 text-[10px] font-medium text-zinc-400 hover:text-zinc-200 bg-zinc-800/50"
                >
                  {showWorkspace ? <ChevronDown className="w-3 h-3" /> : <ChevronRight className="w-3 h-3" />}
                  In workspace ({workspaceResults.length})
                </button>
                {showWorkspace &&
                  workspaceResults.map((r, i) => (
                    <div
                      key={`${r.dataset}-${r.sample_id}-${i}`}
                      className="flex items-center gap-2 px-3 py-1.5 hover:bg-zinc-800 transition-colors"
                    >
                      <MapPin className="w-3 h-3 text-zinc-500 flex-shrink-0" />
                      <span className="text-xs text-zinc-200 truncate flex-1">
                        <HighlightMatch text={r.matched_text} query={query} />
                      </span>
                      {r.tier && (
                        <span className="text-[10px] text-zinc-500 flex-shrink-0">{r.tier}</span>
                      )}
                      <span className="text-[10px] text-zinc-500 tabular-nums flex-shrink-0">
                        {formatTime(r.start)}
                      </span>
                      <span className="text-[10px] text-zinc-600 truncate max-w-[80px]" title={r.dataset}>
                        {r.dataset}
                      </span>
                    </div>
                  ))}
              </div>
            )}

            {/* No results */}
            {!isSearching && !hasResults && query.trim().length >= 1 && (
              <div className="px-3 py-4 text-center text-[11px] text-zinc-500">
                No matches found
              </div>
            )}
          </div>
        )}
      </div>
    )
  },
)

// ============================================================================
// Highlight helper
// ============================================================================

function HighlightMatch({ text, query }: { text: string; query: string }) {
  if (!query.trim()) return <>{text}</>

  const q = query.trim().toLowerCase()
  const idx = text.toLowerCase().indexOf(q)
  if (idx === -1) return <>{text}</>

  return (
    <>
      {text.slice(0, idx)}
      <span className="bg-yellow-500/30 text-yellow-200 rounded-sm px-0.5">
        {text.slice(idx, idx + q.length)}
      </span>
      {text.slice(idx + q.length)}
    </>
  )
}

export default AnnotationSearchBar
