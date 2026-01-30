import { useState } from 'react'
import { useSearchParams, Link } from 'react-router-dom'
import { useQuery } from '@tanstack/react-query'
import {
  Search,
  Database,
  Loader2,
  ArrowLeft,
  Play,
  ExternalLink,
  SlidersHorizontal,
} from 'lucide-react'
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/Card'
import { Button } from '@/components/ui/Button'
import { Input } from '@/components/ui/Input'
import * as api from '@/api'
import type { ConcordanceEntry } from '@/api'
import { useConcordanceMutation } from '@/hooks/useLinguistic'
import { formatTime } from '@/lib/utils'

export function ConcordanceAnalysis() {
  const [searchParams] = useSearchParams()
  const [selectedDataset, setSelectedDataset] = useState<string | null>(
    searchParams.get('dataset')
  )
  const [searchGloss, setSearchGloss] = useState('')
  const [contextSize, setContextSize] = useState(5)
  const [submittedSearch, setSubmittedSearch] = useState<{
    gloss: string
    contextSize: number
  } | null>(null)

  // Fetch available datasets from API
  const { data: datasets, isLoading: isLoadingDatasets } = useQuery({
    queryKey: ['datasets-list'],
    queryFn: api.listDatasets,
  })

  // Use mutation for on-demand concordance search
  const concordanceMutation = useConcordanceMutation()

  const handleSearch = () => {
    if (!selectedDataset || !searchGloss.trim()) return
    setSubmittedSearch({ gloss: searchGloss.trim(), contextSize })
    concordanceMutation.mutate({
      dataset: selectedDataset,
      gloss: searchGloss.trim(),
      contextWindow: contextSize,
    })
  }

  const handleKeyDown = (e: React.KeyboardEvent) => {
    if (e.key === 'Enter') {
      handleSearch()
    }
  }

  return (
    <div className="p-6 max-w-7xl mx-auto">
      {/* Header */}
      <div className="mb-8">
        <Link
          to="/analysis"
          className="inline-flex items-center gap-2 text-muted-foreground hover:text-foreground mb-4"
        >
          <ArrowLeft className="w-4 h-4" />
          Back to Analysis Hub
        </Link>
        <h1 className="text-3xl font-bold flex items-center gap-3">
          <Search className="w-8 h-8 text-green-500" />
          KWIC Concordance
        </h1>
        <p className="text-muted-foreground mt-2">
          Search for glosses and view them in their surrounding context
        </p>
      </div>

      {/* Dataset Selector */}
      <Card className="mb-6">
        <CardHeader className="pb-3">
          <CardTitle className="text-sm flex items-center gap-2">
            <Database className="w-4 h-4" />
            Dataset
          </CardTitle>
        </CardHeader>
        <CardContent>
          {isLoadingDatasets ? (
            <div className="flex items-center gap-2 text-muted-foreground">
              <Loader2 className="w-4 h-4 animate-spin" />
              Loading datasets...
            </div>
          ) : datasets && datasets.length > 0 ? (
            <div className="flex flex-wrap gap-2">
              {datasets.map((dataset) => (
                <Button
                  key={dataset.name}
                  variant={selectedDataset === dataset.name ? 'default' : 'outline'}
                  size="sm"
                  onClick={() => setSelectedDataset(dataset.name)}
                >
                  {dataset.name.toUpperCase()}
                </Button>
              ))}
            </div>
          ) : (
            <div className="text-muted-foreground">No datasets available</div>
          )}
        </CardContent>
      </Card>

      {/* Search Controls */}
      <Card className="mb-6">
        <CardHeader className="pb-3">
          <CardTitle className="text-sm flex items-center gap-2">
            <Search className="w-4 h-4" />
            Search Settings
          </CardTitle>
        </CardHeader>
        <CardContent>
          <div className="flex flex-col md:flex-row gap-4">
            <div className="flex-1">
              <label className="text-sm font-medium mb-2 block">Gloss to Search</label>
              <div className="relative">
                <Search className="absolute left-3 top-1/2 -translate-y-1/2 w-4 h-4 text-muted-foreground" />
                <Input
                  placeholder="Enter a gloss (e.g., HELLO, THANK-YOU)"
                  value={searchGloss}
                  onChange={(e) => setSearchGloss(e.target.value)}
                  onKeyDown={handleKeyDown}
                  className="pl-10"
                  disabled={!selectedDataset}
                />
              </div>
            </div>

            <div className="w-full md:w-48">
              <label className="text-sm font-medium mb-2 block flex items-center gap-2">
                <SlidersHorizontal className="w-4 h-4" />
                Context Size: {contextSize}
              </label>
              <input
                type="range"
                min="1"
                max="10"
                value={contextSize}
                onChange={(e) => setContextSize(parseInt(e.target.value))}
                className="w-full h-2 bg-muted rounded-lg appearance-none cursor-pointer"
              />
              <div className="flex justify-between text-xs text-muted-foreground mt-1">
                <span>1</span>
                <span>5</span>
                <span>10</span>
              </div>
            </div>

            <div className="flex items-end">
              <Button
                onClick={handleSearch}
                disabled={!selectedDataset || !searchGloss.trim() || concordanceMutation.isPending}
                className="w-full md:w-auto"
              >
                {concordanceMutation.isPending ? (
                  <>
                    <Loader2 className="w-4 h-4 mr-2 animate-spin" />
                    Searching...
                  </>
                ) : (
                  <>
                    <Search className="w-4 h-4 mr-2" />
                    Search
                  </>
                )}
              </Button>
            </div>
          </div>
        </CardContent>
      </Card>

      {/* Results */}
      {concordanceMutation.data ? (
        <Card>
          <CardHeader>
            <CardTitle className="flex items-center gap-2">
              Results for "{submittedSearch?.gloss}"
              <span className="text-sm font-normal text-muted-foreground">
                ({concordanceMutation.data.total_occurrences} occurrences)
              </span>
            </CardTitle>
            <CardDescription>
              Showing keyword in context (KWIC) with {submittedSearch?.contextSize} words on each side
            </CardDescription>
          </CardHeader>
          <CardContent>
            {concordanceMutation.data.entries.length > 0 ? (
              <div className="space-y-2 max-h-[600px] overflow-auto">
                {concordanceMutation.data.entries.map((entry: ConcordanceEntry, i: number) => (
                  <ConcordanceLine key={i} entry={entry} />
                ))}
              </div>
            ) : (
              <div className="text-center py-8 text-muted-foreground">
                No occurrences found for "{submittedSearch?.gloss}"
              </div>
            )}
          </CardContent>
        </Card>
      ) : concordanceMutation.isError ? (
        <Card>
          <CardContent className="py-8 text-center text-red-500">
            Error: {(concordanceMutation.error as Error).message}
          </CardContent>
        </Card>
      ) : selectedDataset ? (
        <Card className="h-64 flex items-center justify-center">
          <div className="text-center text-muted-foreground">
            <Search className="w-12 h-12 mx-auto mb-4 opacity-50" />
            <p>Enter a gloss and click Search to view concordance lines</p>
          </div>
        </Card>
      ) : (
        <Card className="h-64 flex items-center justify-center">
          <div className="text-center text-muted-foreground">
            <Database className="w-12 h-12 mx-auto mb-4 opacity-50" />
            <p>Select a dataset above to begin searching</p>
          </div>
        </Card>
      )}
    </div>
  )
}

function ConcordanceLine({ entry }: { entry: ConcordanceEntry }) {
  // Note: ConcordanceEntry uses 'target' instead of 'keyword', and may not have video_path
  const hasStartTime = entry.start_time !== undefined

  return (
    <div className="flex items-center gap-2 p-3 bg-muted/50 hover:bg-muted rounded-lg transition-colors group">
      {/* Left context - right aligned */}
      <div className="flex-1 text-right text-sm text-muted-foreground font-mono truncate">
        {entry.left_context.join(' ')}
      </div>

      {/* Target/Keyword - centered and highlighted */}
      <div className="px-3 py-1 bg-primary text-primary-foreground rounded font-bold text-sm whitespace-nowrap">
        {entry.target}
      </div>

      {/* Right context - left aligned */}
      <div className="flex-1 text-left text-sm text-muted-foreground font-mono truncate">
        {entry.right_context.join(' ')}
      </div>

      {/* Sample ID and time info */}
      <div className="flex items-center gap-2 opacity-0 group-hover:opacity-100 transition-opacity">
        <span className="text-xs text-muted-foreground whitespace-nowrap">
          {entry.sample_id}
          {hasStartTime && ` @ ${formatTime(entry.start_time!)}`}
        </span>
        {hasStartTime ? (
          <Link
            to={`/viewer?sample=${encodeURIComponent(entry.sample_id)}&start=${entry.start_time}`}
            className="p-1.5 bg-primary/10 hover:bg-primary/20 rounded transition-colors"
            title="View in video player"
          >
            <Play className="w-3 h-3 text-primary" />
          </Link>
        ) : (
          <span className="p-1.5 text-muted-foreground" title="No timing available">
            <ExternalLink className="w-3 h-3" />
          </span>
        )}
      </div>
    </div>
  )
}

export default ConcordanceAnalysis
