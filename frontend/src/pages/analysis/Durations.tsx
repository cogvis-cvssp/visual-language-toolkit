import { useState, useMemo } from 'react'
import { AnalysisHelp } from '@/components/AnalysisHelp'
import {
  Clock,
  Loader2,
  Database,
} from 'lucide-react'
import { Card, CardContent, CardHeader, CardTitle } from '@/components/ui/Card'
import { useCorpusDurationAnalysis } from '@/hooks/useLinguistic'
import { useActiveWorkspaceName } from '@/components/WorkspaceDatasetSelector'
import { ClickableGloss } from '@/components/explore/ClickableGloss'
import MetadataFilter from '@/components/MetadataFilter'
import SourceFilter from '@/components/SourceFilter'
import { useSortable } from '@/hooks/useSortable'
import type { FilterParams } from '@/api'

export function DurationsAnalysis() {
  const workspace = useActiveWorkspaceName()
  const [limit, setLimit] = useState(50)
  const [filters, setFilters] = useState<FilterParams>({})
  const [source, setSource] = useState<'all' | 'human' | 'model'>('all')

  const effectiveFilters = useMemo(() => ({
    ...filters,
    source: source === 'all' ? undefined : source,
  }), [filters, source])

  const { data, isLoading, isError, error } = useCorpusDurationAnalysis(
    limit, 5, workspace ?? undefined, effectiveFilters
  )
  const { sorted, sortKey, sortDir, toggleSort } = useSortable(data?.items)

  if (!workspace) {
    return (
      <div className="h-full flex items-center justify-center">
        <div className="text-center text-muted-foreground">
          <Database className="w-12 h-12 mx-auto mb-4 opacity-50" />
          <p className="font-medium">No Active Workspace</p>
          <p className="text-sm mt-1">Create or switch to a workspace to begin analysis.</p>
        </div>
      </div>
    )
  }

  return (
    <div className="p-6 max-w-6xl mx-auto space-y-6">
      <div className="flex items-center justify-between">
        <div>
          <h1 className="text-xl font-semibold flex items-center gap-2">
            <Clock className="w-5 h-5" />
            Duration Analysis
            <AnalysisHelp tool="durations" />
          </h1>
          <p className="text-sm text-muted-foreground mt-1">
            Sign duration statistics across your corpus.
          </p>
        </div>
      </div>

      <div className="flex items-center gap-3">
        <MetadataFilter filters={filters} onChange={setFilters} />
        <SourceFilter value={source} onChange={setSource} />
      </div>

      {isLoading ? (
        <div className="border p-8 text-center">
          <Loader2 className="w-6 h-6 animate-spin mx-auto" />
        </div>
      ) : isError ? (
        <div className="border border-destructive/50 bg-destructive/10 p-4 text-destructive">
          Error: {(error as Error).message}
        </div>
      ) : data ? (
        <div className="space-y-4">
          <div className="flex items-center gap-3">
            <Card className="flex-1">
              <CardContent className="pt-4">
                <div className="text-xl font-bold font-mono">{data.total_glosses.toLocaleString()}</div>
                <div className="text-xs text-muted-foreground">Glosses with Timing</div>
              </CardContent>
            </Card>
            <div className="flex gap-1 ml-auto">
              {[50, 200, 500].map((n) => (
                <button
                  key={n}
                  onClick={() => setLimit(n)}
                  className={`px-2 py-1 text-xs border transition-colors ${
                    limit === n ? 'bg-primary text-primary-foreground border-primary' : 'bg-muted/50 border-border hover:bg-muted'
                  }`}
                >
                  {n}
                </button>
              ))}
            </div>
          </div>

          <Card>
            <CardHeader className="pb-3">
              <CardTitle className="text-sm">
                Duration Statistics by Gloss
                <span className="text-xs text-muted-foreground font-normal ml-2">
                  (showing {data.items.length} of {data.total_glosses})
                </span>
              </CardTitle>
            </CardHeader>
            <CardContent className="p-0">
              <div className="max-h-[500px] overflow-auto">
                <table className="w-full text-sm">
                  <thead className="bg-muted sticky top-0 z-10">
                    <tr>
                      <th className="text-left px-3 py-2 font-medium cursor-pointer select-none hover:text-foreground" onClick={() => toggleSort('gloss')}>Gloss{sortKey === 'gloss' ? (sortDir === 'asc' ? ' ↑' : ' ↓') : ''}</th>
                      <th className="text-right px-3 py-2 font-medium cursor-pointer select-none hover:text-foreground" onClick={() => toggleSort('count')}>Count{sortKey === 'count' ? (sortDir === 'asc' ? ' ↑' : ' ↓') : ''}</th>
                      <th className="text-right px-3 py-2 font-medium cursor-pointer select-none hover:text-foreground" onClick={() => toggleSort('mean_ms')}>Mean (ms){sortKey === 'mean_ms' ? (sortDir === 'asc' ? ' ↑' : ' ↓') : ''}</th>
                      <th className="text-right px-3 py-2 font-medium cursor-pointer select-none hover:text-foreground" onClick={() => toggleSort('std_ms')}>Std{sortKey === 'std_ms' ? (sortDir === 'asc' ? ' ↑' : ' ↓') : ''}</th>
                      <th className="text-right px-3 py-2 font-medium cursor-pointer select-none hover:text-foreground" onClick={() => toggleSort('min_ms')}>Min{sortKey === 'min_ms' ? (sortDir === 'asc' ? ' ↑' : ' ↓') : ''}</th>
                      <th className="text-right px-3 py-2 font-medium cursor-pointer select-none hover:text-foreground" onClick={() => toggleSort('max_ms')}>Max{sortKey === 'max_ms' ? (sortDir === 'asc' ? ' ↑' : ' ↓') : ''}</th>
                      <th className="text-right px-3 py-2 font-medium cursor-pointer select-none hover:text-foreground" onClick={() => toggleSort('median_ms')}>Median{sortKey === 'median_ms' ? (sortDir === 'asc' ? ' ↑' : ' ↓') : ''}</th>
                    </tr>
                  </thead>
                  <tbody>
                    {sorted.map((stat) => (
                      <tr key={stat.gloss} className="border-t hover:bg-muted/20">
                        <td className="px-3 py-1.5 font-mono">
                          <ClickableGloss gloss={stat.gloss} category="gloss" className="hover:underline cursor-pointer font-mono text-left" />
                        </td>
                        <td className="px-3 py-1.5 text-right font-mono">{stat.count}</td>
                        <td className="px-3 py-1.5 text-right font-mono">{stat.mean_ms.toFixed(0)}</td>
                        <td className="px-3 py-1.5 text-right font-mono text-muted-foreground">{stat.std_ms.toFixed(0)}</td>
                        <td className="px-3 py-1.5 text-right font-mono text-muted-foreground">{stat.min_ms.toFixed(0)}</td>
                        <td className="px-3 py-1.5 text-right font-mono text-muted-foreground">{stat.max_ms.toFixed(0)}</td>
                        <td className="px-3 py-1.5 text-right font-mono text-muted-foreground">{stat.median_ms.toFixed(0)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </CardContent>
          </Card>
        </div>
      ) : null}
    </div>
  )
}

export default DurationsAnalysis
