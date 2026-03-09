import { useState, useMemo, useCallback, useEffect, useRef } from 'react'
import { useSearchParams } from 'react-router-dom'
import {
  Search,
  Database,
  Loader2,
  RefreshCw,
  Clock,
  User,
  FileText,
  Hash,
  Filter,
} from 'lucide-react'
import { Button } from '@/components/ui/Button'
import { Input } from '@/components/ui/Input'
import { Card, CardContent, CardHeader, CardTitle } from '@/components/ui/Card'
import {
  useCorpusStatus,
  useGlossOccurrences,
  useGlossStats,
  useGlossSignerComparison,
  useRebuildCorpus,
  useUniversalSearch,
} from '@/hooks/useCorpus'
import { useAvailableTiers } from '@/hooks/useLinguistic'
import { useActiveWorkspaceName } from '@/components/WorkspaceDatasetSelector'
import { GlossVideoPopup } from '@/components/explore/GlossVideoPopup'
import { TierBadge } from '@/components/TierBadge'
import { useTierCategoryMap, formatLabel, getTierColors } from '@/lib/tierColors'
import { cn, formatTime } from '@/lib/utils'
import type { GlossOccurrence } from '@/types'

function useDebounce<T>(value: T, delay: number): T {
  const [debounced, setDebounced] = useState(value)
  useEffect(() => {
    const id = setTimeout(() => setDebounced(value), delay)
    return () => clearTimeout(id)
  }, [value, delay])
  return debounced
}

export function ExplorePage() {
  const [searchParams] = useSearchParams()
  const [searchQuery, setSearchQuery] = useState('')
  const [activeGloss, setActiveGloss] = useState('')
  const [selectedTier, setSelectedTier] = useState('')
  const [showDropdown, setShowDropdown] = useState(false)
  const [highlightIdx, setHighlightIdx] = useState(-1)
  const dropdownRef = useRef<HTMLDivElement>(null)
  const inputRef = useRef<HTMLInputElement>(null)

  // Pre-fill from URL params
  useEffect(() => {
    const q = searchParams.get('q')
    if (q && q !== activeGloss) {
      setSearchQuery(q)
      setActiveGloss(q)
    }
  }, [searchParams]) // eslint-disable-line react-hooks/exhaustive-deps

  const [popupOpen, setPopupOpen] = useState(false)
  const [popupGloss, setPopupGloss] = useState('')
  const [popupOccurrence, setPopupOccurrence] = useState<GlossOccurrence | undefined>()

  const workspaceName = useActiveWorkspaceName()
  const tierCategoryMap = useTierCategoryMap()
  const { data: corpusStatus, isLoading: isLoadingStatus } = useCorpusStatus()
  const { data: availableTiers } = useAvailableTiers(workspaceName ?? undefined)

  const tierFilter = selectedTier || undefined

  // Debounced search query for live suggestions
  const debouncedQuery = useDebounce(searchQuery, 200)
  const { data: searchResults, isFetching: isSearching } = useUniversalSearch(
    debouncedQuery, undefined, 50, tierFilter
  )

  // Gloss suggestions from universal search
  const suggestions = useMemo(() => {
    if (!searchResults?.glosses) return []
    return searchResults.glosses.slice(0, 50)
  }, [searchResults])

  // Show dropdown when there's input and results
  useEffect(() => {
    if (debouncedQuery.trim().length >= 2 && suggestions.length > 0) {
      setShowDropdown(true)
      setHighlightIdx(-1)
    } else if (debouncedQuery.trim().length < 2) {
      setShowDropdown(false)
    }
  }, [debouncedQuery, suggestions])

  // Close dropdown on outside click
  useEffect(() => {
    function handleClick(e: MouseEvent) {
      if (dropdownRef.current && !dropdownRef.current.contains(e.target as Node)) {
        setShowDropdown(false)
      }
    }
    document.addEventListener('mousedown', handleClick)
    return () => document.removeEventListener('mousedown', handleClick)
  }, [])

  const { data: occurrences, isLoading: isLoadingOccurrences } =
    useGlossOccurrences(activeGloss, undefined, undefined, tierFilter)
  const { data: stats } = useGlossStats(activeGloss, undefined, undefined, tierFilter)
  const { data: signerComparison } = useGlossSignerComparison(activeGloss, undefined, tierFilter)
  const rebuildMutation = useRebuildCorpus()

  const selectGloss = useCallback((gloss: string) => {
    setSearchQuery(gloss)
    setActiveGloss(gloss)
    setShowDropdown(false)
    setHighlightIdx(-1)
  }, [])

  const handleSearch = useCallback(() => {
    const q = searchQuery.trim()
    if (q) {
      setActiveGloss(q)
      setShowDropdown(false)
    }
  }, [searchQuery])

  const handleKeyDown = useCallback(
    (e: React.KeyboardEvent) => {
      if (!showDropdown || suggestions.length === 0) {
        if (e.key === 'Enter') handleSearch()
        return
      }

      switch (e.key) {
        case 'ArrowDown':
          e.preventDefault()
          setHighlightIdx((prev) => Math.min(prev + 1, suggestions.length - 1))
          break
        case 'ArrowUp':
          e.preventDefault()
          setHighlightIdx((prev) => Math.max(prev - 1, -1))
          break
        case 'Enter':
          e.preventDefault()
          if (highlightIdx >= 0 && highlightIdx < suggestions.length) {
            selectGloss(suggestions[highlightIdx].gloss)
          } else {
            handleSearch()
          }
          break
        case 'Escape':
          setShowDropdown(false)
          setHighlightIdx(-1)
          break
      }
    },
    [showDropdown, suggestions, highlightIdx, selectGloss, handleSearch]
  )

  // Scroll highlighted item into view
  useEffect(() => {
    if (highlightIdx >= 0 && dropdownRef.current) {
      const el = dropdownRef.current.children[highlightIdx] as HTMLElement
      el?.scrollIntoView({ block: 'nearest' })
    }
  }, [highlightIdx])

  const handleRowClick = useCallback(
    (occ: GlossOccurrence) => {
      setPopupGloss(activeGloss)
      setPopupOccurrence(occ)
      setPopupOpen(true)
    },
    [activeGloss]
  )

  const handleInputChange = useCallback((e: React.ChangeEvent<HTMLInputElement>) => {
    setSearchQuery(e.target.value)
    // If the user is editing the query, clear active gloss so they can re-search
    if (e.target.value.trim() !== activeGloss) {
      setShowDropdown(true)
    }
  }, [activeGloss])

  return (
    <div className="p-8 max-w-[1400px] mx-auto space-y-6">
      {/* Header */}
      <div className="flex items-center justify-between">
        <div>
          <h1 className="text-xl font-semibold flex items-center gap-2">
            <Search className="w-5 h-5" />
            Explore Corpus
          </h1>
          <p className="text-sm text-muted-foreground mt-1">
            Search and browse gloss occurrences across your workspace.
          </p>
        </div>

        <div className="flex items-center gap-3">
          {isLoadingStatus ? (
            <Loader2 className="w-4 h-4 animate-spin text-muted-foreground" />
          ) : corpusStatus ? (
            <div className="flex items-center gap-2 text-sm text-muted-foreground font-mono">
              <Database className="w-3.5 h-3.5" />
              {corpusStatus.file_count} files / {corpusStatus.segment_count} segments
            </div>
          ) : null}
          <Button
            variant="outline"
            size="sm"
            onClick={() => rebuildMutation.mutate()}
            disabled={rebuildMutation.isPending}
          >
            <RefreshCw
              className={cn(
                'w-3.5 h-3.5 mr-1.5',
                rebuildMutation.isPending && 'animate-spin'
              )}
            />
            Rebuild
          </Button>
        </div>
      </div>

      {/* Search bar */}
      <div className="relative">
        <div className="flex gap-2">
          <div className="relative flex-1">
            <Search className="absolute left-3 top-1/2 -translate-y-1/2 w-4 h-4 text-muted-foreground" />
            <Input
              ref={inputRef}
              value={searchQuery}
              onChange={handleInputChange}
              onKeyDown={handleKeyDown}
              onFocus={() => {
                if (debouncedQuery.trim().length >= 2 && suggestions.length > 0) {
                  setShowDropdown(true)
                }
              }}
              placeholder="Search for a gloss (e.g., HELLO, THANK-YOU)"
              className="pl-10 font-mono"
            />
            {isSearching && (
              <Loader2 className="absolute right-3 top-1/2 -translate-y-1/2 w-4 h-4 animate-spin text-muted-foreground" />
            )}
          </div>

          {/* Tier filter */}
          <div className="relative">
            <Filter className="absolute left-2.5 top-1/2 -translate-y-1/2 w-3.5 h-3.5 text-muted-foreground pointer-events-none" />
            <select
              value={selectedTier}
              onChange={e => setSelectedTier(e.target.value)}
              className={cn(
                'h-9 pl-8 pr-3 rounded-md border text-sm bg-background appearance-none cursor-pointer min-w-[140px]',
                selectedTier
                  ? `${getTierColors(tierCategoryMap.get(selectedTier)).text} font-medium`
                  : 'text-muted-foreground',
              )}
            >
              <option value="">All tiers</option>
              {availableTiers?.map(t => (
                <option key={t.tier_id} value={t.tier_id}>
                  {t.tier_id} ({t.segment_count})
                </option>
              ))}
            </select>
          </div>

          <Button onClick={handleSearch} disabled={!searchQuery.trim()}>
            <Search className="w-4 h-4 mr-2" />
            Search
          </Button>
        </div>

        {/* Live suggestions dropdown */}
        {showDropdown && suggestions.length > 0 && (
          <div
            ref={dropdownRef}
            className="absolute top-full left-0 right-16 mt-1 bg-background border shadow-lg z-20 max-h-80 overflow-auto rounded-md"
          >
            {suggestions.map((s, i) => (
              <button
                key={s.gloss}
                onClick={() => selectGloss(s.gloss)}
                className={cn(
                  'w-full text-left px-3 py-2.5 text-sm hover:bg-muted flex items-center gap-3 transition-colors',
                  i === highlightIdx && 'bg-muted',
                  activeGloss.toLowerCase() === s.gloss.toLowerCase() && 'bg-primary/10'
                )}
              >
                <span className="font-mono font-medium flex-1 truncate">
                  {s.gloss.toUpperCase()}
                </span>
                <span className="flex items-center gap-1 text-xs text-muted-foreground flex-shrink-0">
                  <Hash className="w-3 h-3" />
                  {s.count}
                </span>
                <span className="flex items-center gap-1 text-xs text-muted-foreground flex-shrink-0">
                  <FileText className="w-3 h-3" />
                  {s.file_count} {s.file_count === 1 ? 'file' : 'files'}
                </span>
              </button>
            ))}
            {searchResults && searchResults.glosses.length > 50 && (
              <div className="px-3 py-2 text-xs text-muted-foreground border-t bg-muted/30">
                Showing 50 of {searchResults.glosses.length} matches — type more to narrow
              </div>
            )}
          </div>
        )}

        {/* No results message */}
        {showDropdown && debouncedQuery.trim().length >= 2 && !isSearching && suggestions.length === 0 && (
          <div className="absolute top-full left-0 right-16 mt-1 bg-background border shadow-lg z-20 rounded-md px-3 py-3 text-sm text-muted-foreground">
            No glosses matching "{debouncedQuery}"
          </div>
        )}
      </div>

      {/* Results area */}
      {activeGloss ? (
        <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
          {/* Occurrences table - 2 cols */}
          <div className="lg:col-span-2">
            <Card>
              <CardHeader className="pb-3">
                <CardTitle className="text-sm flex items-center justify-between">
                  <span className="flex items-center gap-2">
                    Occurrences of "{activeGloss}"
                    {occurrences && (
                      <span className="text-muted-foreground font-normal">
                        ({occurrences.length} results)
                      </span>
                    )}
                    {selectedTier && (
                      <TierBadge category={tierCategoryMap.get(selectedTier)} className="text-[10px]">
                        {selectedTier}
                      </TierBadge>
                    )}
                  </span>
                </CardTitle>
              </CardHeader>
              <CardContent className="p-0">
                {isLoadingOccurrences ? (
                  <div className="p-8 flex items-center justify-center">
                    <Loader2 className="w-6 h-6 animate-spin text-muted-foreground" />
                  </div>
                ) : occurrences && occurrences.length > 0 ? (
                  <div className="max-h-[500px] overflow-auto">
                    <table className="w-full text-sm">
                      <thead className="bg-muted sticky top-0 z-10">
                        <tr>
                          <th className="text-left px-3 py-2 font-medium">Gloss</th>
                          <th className="text-left px-3 py-2 font-medium">Tier</th>
                          <th className="text-left px-3 py-2 font-medium">Time</th>
                          <th className="text-right px-3 py-2 font-medium">Duration</th>
                          <th className="text-left px-3 py-2 font-medium">Signer</th>
                          <th className="text-left px-3 py-2 font-medium">File</th>
                        </tr>
                      </thead>
                      <tbody>
                        {occurrences.map((occ, i) => (
                          <tr
                            key={`${occ.file_path}-${occ.start_ms}-${i}`}
                            onClick={() => handleRowClick(occ)}
                            className="border-t hover:bg-muted/30 cursor-pointer transition-colors"
                          >
                            <td className="px-3 py-2 font-mono font-medium">
                              {formatLabel(occ.label, tierCategoryMap.get(occ.tier))}
                            </td>
                            <td className="px-3 py-2">
                              <TierBadge category={tierCategoryMap.get(occ.tier)}>
                                {occ.tier}
                              </TierBadge>
                            </td>
                            <td className="px-3 py-2 font-mono text-xs text-muted-foreground">
                              {formatTime(occ.start_ms / 1000)} -{' '}
                              {formatTime(occ.end_ms / 1000)}
                            </td>
                            <td className="px-3 py-2 text-right font-mono text-xs">
                              {occ.duration_ms}ms
                            </td>
                            <td className="px-3 py-2 text-muted-foreground text-xs">
                              {occ.participant || '-'}
                            </td>
                            <td className="px-3 py-2 text-muted-foreground text-xs font-mono truncate max-w-[150px]">
                              {occ.file_name}
                            </td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                ) : (
                  <div className="p-8 text-center text-muted-foreground">
                    <Search className="w-8 h-8 mx-auto mb-2 opacity-50" />
                    <p>No occurrences found for "{activeGloss}"</p>
                  </div>
                )}
              </CardContent>
            </Card>
          </div>

          {/* Stats sidebar - 1 col */}
          <div className="space-y-4">
            {stats && (
              <Card>
                <CardHeader className="pb-3">
                  <CardTitle className="text-sm flex items-center gap-2">
                    <Clock className="w-4 h-4" />
                    Duration Stats
                  </CardTitle>
                </CardHeader>
                <CardContent className="space-y-2">
                  <StatRow label="Count" value={stats.count.toString()} />
                  <StatRow
                    label="Mean"
                    value={`${stats.mean_ms.toFixed(0)}ms`}
                  />
                  <StatRow
                    label="Median"
                    value={`${stats.median_ms.toFixed(0)}ms`}
                  />
                  <StatRow
                    label="Std Dev"
                    value={`${stats.std_ms.toFixed(0)}ms`}
                  />
                  <StatRow
                    label="Range"
                    value={`${stats.min_ms.toFixed(0)} - ${stats.max_ms.toFixed(0)}ms`}
                  />
                </CardContent>
              </Card>
            )}

            {signerComparison && signerComparison.length > 0 && (
              <Card>
                <CardHeader className="pb-3">
                  <CardTitle className="text-sm flex items-center gap-2">
                    <User className="w-4 h-4" />
                    By Signer
                  </CardTitle>
                </CardHeader>
                <CardContent>
                  <div className="space-y-2">
                    {signerComparison.map((s) => (
                      <div
                        key={s.participant}
                        className="flex items-center justify-between text-sm"
                      >
                        <span className="font-mono text-xs">
                          {s.participant}
                        </span>
                        <div className="text-right text-xs text-muted-foreground">
                          <span className="font-mono">{s.count}x</span>
                          {' / '}
                          <span className="font-mono">
                            {s.mean_ms.toFixed(0)}ms avg
                          </span>
                        </div>
                      </div>
                    ))}
                  </div>
                </CardContent>
              </Card>
            )}
          </div>
        </div>
      ) : (
        <div className="flex flex-col items-center justify-center py-16 text-muted-foreground">
          <Search className="w-12 h-12 mb-4 opacity-50" />
          <p className="font-medium">Search for a gloss to explore</p>
          <p className="text-sm mt-1">
            Enter a gloss label above to view all its occurrences in the corpus.
          </p>
        </div>
      )}

      {/* Video popup */}
      <GlossVideoPopup
        open={popupOpen}
        onOpenChange={setPopupOpen}
        gloss={popupGloss}
        initialOccurrence={popupOccurrence}
      />
    </div>
  )
}

function StatRow({ label, value }: { label: string; value: string }) {
  return (
    <div className="flex items-center justify-between text-sm">
      <span className="text-muted-foreground">{label}</span>
      <span className="font-mono">{value}</span>
    </div>
  )
}

export default ExplorePage
