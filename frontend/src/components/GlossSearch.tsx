import { useState, useCallback, useRef, useEffect, memo } from 'react'
import { useQuery } from '@tanstack/react-query'
import { useNavigate } from 'react-router-dom'
import {
  Search,
  Loader2,
  X,
  Play,
  Database,
  FileText,
  Type,
  Clock,
  ChevronDown,
  ChevronUp,
} from 'lucide-react'
import { Button } from '@/components/ui/Button'
import { Card, CardContent, CardHeader, CardTitle } from '@/components/ui/Card'
import * as api from '@/api'
import type { GlossSearchResult } from '@/api'
import { cn } from '@/lib/utils'

interface GlossSearchProps {
  className?: string
  compact?: boolean
}

const matchTypeConfig = {
  exact_gloss: {
    label: 'Exact',
    color: 'text-green-500',
    bgColor: 'bg-green-500/10',
    icon: Type,
  },
  fuzzy_gloss: {
    label: 'Similar',
    color: 'text-amber-500',
    bgColor: 'bg-amber-500/10',
    icon: Type,
  },
  transcription: {
    label: 'Text',
    color: 'text-blue-500',
    bgColor: 'bg-blue-500/10',
    icon: FileText,
  },
}

const SearchResultItem = memo(function SearchResultItem({
  result,
  onView,
}: {
  result: GlossSearchResult
  onView: () => void
}) {
  const config = matchTypeConfig[result.match_type]
  const Icon = config.icon

  return (
    <div className="flex items-center gap-3 p-3 hover:bg-muted/50 transition-colors border-b last:border-b-0">
      {/* Match type indicator */}
      <div className={cn('flex items-center gap-1 px-2 py-0.5 text-xs font-medium', config.bgColor, config.color)}>
        <Icon className="w-3 h-3" />
        <span>{config.label}</span>
      </div>

      {/* Result info */}
      <div className="flex-1 min-w-0">
        <div className="flex items-center gap-2">
          <span className="font-mono font-semibold">{result.matched_text}</span>
          {result.similarity < 1 && (
            <span className="text-xs text-muted-foreground">
              {Math.round(result.similarity * 100)}%
            </span>
          )}
        </div>
        <div className="flex items-center gap-2 text-xs text-muted-foreground">
          <Database className="w-3 h-3" />
          <span className="font-mono">{result.dataset.toUpperCase()}</span>
          {result.tier && (
            <>
              <span>•</span>
              <span>{result.tier}</span>
            </>
          )}
          {result.start > 0 && (
            <>
              <span>•</span>
              <Clock className="w-3 h-3" />
              <span>{result.start.toFixed(2)}s</span>
            </>
          )}
        </div>
        {result.context.length > 0 && (
          <p className="text-xs text-muted-foreground truncate mt-1">
            {result.context.join(' ')}
          </p>
        )}
      </div>

      {/* View button */}
      {result.video_path && (
        <Button
          variant="ghost"
          size="sm"
          onClick={onView}
          className="flex-shrink-0"
          title="View in player"
        >
          <Play className="w-4 h-4" />
        </Button>
      )}
    </div>
  )
})

export function GlossSearch({ className, compact = false }: GlossSearchProps) {
  const navigate = useNavigate()
  const [query, setQuery] = useState('')
  const [debouncedQuery, setDebouncedQuery] = useState('')
  const [isExpanded, setIsExpanded] = useState(false)
  const [includeTranscriptions, setIncludeTranscriptions] = useState(true)
  const inputRef = useRef<HTMLInputElement>(null)
  const debounceRef = useRef<ReturnType<typeof setTimeout>>()

  // Debounce query input
  useEffect(() => {
    if (debounceRef.current) {
      clearTimeout(debounceRef.current)
    }

    if (query.length >= 2) {
      debounceRef.current = setTimeout(() => {
        setDebouncedQuery(query)
      }, 300)
    } else {
      setDebouncedQuery('')
    }

    return () => {
      if (debounceRef.current) {
        clearTimeout(debounceRef.current)
      }
    }
  }, [query])

  // Search query
  const {
    data: searchResults,
    isLoading,
    isFetching,
  } = useQuery({
    queryKey: ['gloss-search', debouncedQuery, includeTranscriptions],
    queryFn: () =>
      api.searchGlosses(debouncedQuery, {
        includeTranscriptions,
        limit: 20,
        maxSamplesPerDataset: 100,
      }),
    enabled: debouncedQuery.length >= 2,
    staleTime: 30 * 1000, // Cache for 30 seconds
    gcTime: 5 * 60 * 1000, // Keep in cache for 5 minutes
  })

  // Handle viewing a result
  const handleView = useCallback(
    (result: GlossSearchResult) => {
      if (result.video_path) {
        const params = new URLSearchParams({
          video: result.video_path,
        })
        if (result.start > 0) {
          params.set('t', result.start.toString())
        }
        navigate(`/viewer?${params}`)
      }
    },
    [navigate]
  )

  // Clear search
  const handleClear = useCallback(() => {
    setQuery('')
    setDebouncedQuery('')
    inputRef.current?.focus()
  }, [])

  // Keyboard shortcut to focus search
  useEffect(() => {
    const handleKeyDown = (e: KeyboardEvent) => {
      if ((e.metaKey || e.ctrlKey) && e.key === 'k') {
        e.preventDefault()
        inputRef.current?.focus()
        setIsExpanded(true)
      }
      if (e.key === 'Escape' && document.activeElement === inputRef.current) {
        inputRef.current?.blur()
        setIsExpanded(false)
      }
    }

    document.addEventListener('keydown', handleKeyDown)
    return () => document.removeEventListener('keydown', handleKeyDown)
  }, [])

  const hasResults = searchResults && searchResults.results.length > 0
  const showResults = isExpanded && debouncedQuery.length >= 2

  if (compact) {
    return (
      <div className={cn('relative', className)}>
        <div className="relative">
          <Search className="absolute left-3 top-1/2 -translate-y-1/2 w-4 h-4 text-muted-foreground" />
          <input
            ref={inputRef}
            type="text"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            onFocus={() => setIsExpanded(true)}
            placeholder="Search glosses... (⌘K)"
            className="w-full pl-9 pr-8 py-2 text-sm border bg-background focus:outline-none focus:ring-1 focus:ring-primary"
          />
          {(isLoading || isFetching) && (
            <Loader2 className="absolute right-3 top-1/2 -translate-y-1/2 w-4 h-4 animate-spin text-muted-foreground" />
          )}
          {query && !isLoading && !isFetching && (
            <button
              onClick={handleClear}
              className="absolute right-3 top-1/2 -translate-y-1/2 text-muted-foreground hover:text-foreground"
            >
              <X className="w-4 h-4" />
            </button>
          )}
        </div>

        {/* Results dropdown */}
        {showResults && (
          <div className="absolute z-50 top-full left-0 right-0 mt-1 bg-background border shadow-lg max-h-[400px] overflow-auto">
            {isLoading ? (
              <div className="p-4 text-center text-muted-foreground">
                <Loader2 className="w-5 h-5 mx-auto mb-2 animate-spin" />
                <p className="text-sm">Searching...</p>
              </div>
            ) : hasResults ? (
              <>
                <div className="px-3 py-2 border-b bg-muted/30 text-xs text-muted-foreground flex items-center justify-between">
                  <span>
                    {searchResults.total_results} results in {searchResults.datasets_searched} datasets
                  </span>
                  <span>{searchResults.search_time_ms}ms</span>
                </div>
                {searchResults.results.map((result, idx) => (
                  <SearchResultItem
                    key={`${result.dataset}-${result.sample_id}-${idx}`}
                    result={result}
                    onView={() => handleView(result)}
                  />
                ))}
              </>
            ) : debouncedQuery.length >= 2 ? (
              <div className="p-4 text-center text-muted-foreground">
                <p className="text-sm">No results found for "{debouncedQuery}"</p>
              </div>
            ) : null}
          </div>
        )}
      </div>
    )
  }

  return (
    <Card className={cn('rounded-none', className)}>
      <CardHeader className="py-3 px-4 border-b flex flex-row items-center justify-between">
        <CardTitle className="text-sm font-semibold flex items-center gap-2">
          <Search className="w-4 h-4" />
          Gloss Search
        </CardTitle>
        <Button
          variant="ghost"
          size="sm"
          onClick={() => setIsExpanded(!isExpanded)}
          className="h-6 px-2"
        >
          {isExpanded ? (
            <ChevronUp className="w-4 h-4" />
          ) : (
            <ChevronDown className="w-4 h-4" />
          )}
        </Button>
      </CardHeader>
      <CardContent className="p-0">
        {/* Search input */}
        <div className="p-3 border-b">
          <div className="relative">
            <Search className="absolute left-3 top-1/2 -translate-y-1/2 w-4 h-4 text-muted-foreground" />
            <input
              ref={inputRef}
              type="text"
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              onFocus={() => setIsExpanded(true)}
              placeholder="Search across all datasets..."
              className="w-full pl-9 pr-8 py-2 text-sm border bg-background focus:outline-none focus:ring-1 focus:ring-primary"
            />
            {(isLoading || isFetching) && (
              <Loader2 className="absolute right-3 top-1/2 -translate-y-1/2 w-4 h-4 animate-spin text-muted-foreground" />
            )}
            {query && !isLoading && !isFetching && (
              <button
                onClick={handleClear}
                className="absolute right-3 top-1/2 -translate-y-1/2 text-muted-foreground hover:text-foreground"
              >
                <X className="w-4 h-4" />
              </button>
            )}
          </div>

          {/* Options */}
          <div className="flex items-center gap-4 mt-2">
            <label className="flex items-center gap-2 text-xs text-muted-foreground cursor-pointer">
              <input
                type="checkbox"
                checked={includeTranscriptions}
                onChange={(e) => setIncludeTranscriptions(e.target.checked)}
                className="w-3.5 h-3.5"
              />
              Include transcriptions
            </label>
          </div>
        </div>

        {/* Results */}
        {isExpanded && (
          <div className="max-h-[350px] overflow-auto">
            {isLoading ? (
              <div className="p-6 text-center text-muted-foreground">
                <Loader2 className="w-5 h-5 mx-auto mb-2 animate-spin" />
                <p className="text-sm">Searching across datasets...</p>
              </div>
            ) : hasResults ? (
              <>
                <div className="px-3 py-2 bg-muted/30 text-xs text-muted-foreground flex items-center justify-between border-b">
                  <span>
                    Found {searchResults.total_results} results in {searchResults.datasets_searched} datasets
                  </span>
                  <span className="font-mono">{searchResults.search_time_ms}ms</span>
                </div>
                {searchResults.results.map((result, idx) => (
                  <SearchResultItem
                    key={`${result.dataset}-${result.sample_id}-${idx}`}
                    result={result}
                    onView={() => handleView(result)}
                  />
                ))}
              </>
            ) : debouncedQuery.length >= 2 ? (
              <div className="p-6 text-center text-muted-foreground">
                <Search className="w-8 h-8 mx-auto mb-2 opacity-50" />
                <p className="text-sm">No results found for "{debouncedQuery}"</p>
                <p className="text-xs mt-1">Try a different search term or check dataset connections</p>
              </div>
            ) : (
              <div className="p-6 text-center text-muted-foreground">
                <Search className="w-8 h-8 mx-auto mb-2 opacity-50" />
                <p className="text-sm">Search for glosses across all connected datasets</p>
                <p className="text-xs mt-1">Enter at least 2 characters to search</p>
              </div>
            )}
          </div>
        )}
      </CardContent>
    </Card>
  )
}

export default GlossSearch
