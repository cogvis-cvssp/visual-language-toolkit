import { useState } from 'react'
import { AnalysisHelp } from '@/components/AnalysisHelp'
import {
  GitCompare,
  Loader2,
  Database,
} from 'lucide-react'
import { Card, CardContent, CardHeader, CardTitle } from '@/components/ui/Card'
import { useCorpusMinimalPairs } from '@/hooks/useLinguistic'
import { useActiveWorkspaceName } from '@/components/WorkspaceDatasetSelector'
import { ClickableGloss } from '@/components/explore/ClickableGloss'
import SourceFilter from '@/components/SourceFilter'
import { useSortable } from '@/hooks/useSortable'

export function MinimalPairsAnalysis() {
  const workspace = useActiveWorkspaceName()
  const [threshold, setThreshold] = useState(0.7)
  const [source, setSource] = useState<'all' | 'human' | 'model'>('all')

  const { data, isLoading, isError, error } = useCorpusMinimalPairs(
    threshold, 100, workspace ?? undefined, source === 'all' ? undefined : source
  )
  const { sorted, sortKey, sortDir, toggleSort } = useSortable(data?.pairs)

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
            <GitCompare className="w-5 h-5" />
            Minimal Pairs
            <AnalysisHelp tool="minimal-pairs" />
          </h1>
          <p className="text-sm text-muted-foreground mt-1">
            Find phonologically similar glosses in your corpus.
          </p>
        </div>
      </div>

      <div className="flex items-center gap-4">
        <div className="w-48">
          <label className="text-xs font-medium text-muted-foreground mb-1 block">
            Similarity Threshold: {threshold.toFixed(2)}
          </label>
          <input
            type="range"
            min="0.5"
            max="0.95"
            step="0.05"
            value={threshold}
            onChange={(e) => setThreshold(parseFloat(e.target.value))}
            className="w-full h-2 bg-muted cursor-pointer"
          />
        </div>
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
          <div className="grid grid-cols-3 gap-3">
            <Card>
              <CardContent className="pt-4">
                <div className="text-xl font-bold font-mono">{data.vocabulary_size.toLocaleString()}</div>
                <div className="text-xs text-muted-foreground">Vocabulary Size</div>
              </CardContent>
            </Card>
            <Card>
              <CardContent className="pt-4">
                <div className="text-xl font-bold font-mono">{data.total_pairs.toLocaleString()}</div>
                <div className="text-xs text-muted-foreground">Pairs Found</div>
              </CardContent>
            </Card>
            <Card>
              <CardContent className="pt-4">
                <div className="text-xl font-bold font-mono">{data.similarity_threshold.toFixed(2)}</div>
                <div className="text-xs text-muted-foreground">Threshold</div>
              </CardContent>
            </Card>
          </div>

          <Card>
            <CardHeader className="pb-3">
              <CardTitle className="text-sm">Minimal Pairs</CardTitle>
            </CardHeader>
            <CardContent className="p-0">
              <div className="max-h-[500px] overflow-auto">
                <table className="w-full text-sm">
                  <thead className="bg-muted sticky top-0 z-10">
                    <tr>
                      <th className="text-left px-3 py-2 font-medium cursor-pointer select-none hover:text-foreground" onClick={() => toggleSort('gloss1')}>Gloss 1{sortKey === 'gloss1' ? (sortDir === 'asc' ? ' ↑' : ' ↓') : ''}</th>
                      <th className="text-left px-3 py-2 font-medium cursor-pointer select-none hover:text-foreground" onClick={() => toggleSort('gloss2')}>Gloss 2{sortKey === 'gloss2' ? (sortDir === 'asc' ? ' ↑' : ' ↓') : ''}</th>
                      <th className="text-right px-3 py-2 font-medium cursor-pointer select-none hover:text-foreground" onClick={() => toggleSort('similarity')}>Similarity{sortKey === 'similarity' ? (sortDir === 'asc' ? ' ↑' : ' ↓') : ''}</th>
                    </tr>
                  </thead>
                  <tbody>
                    {sorted.map((pair, i) => (
                      <tr key={i} className="border-t hover:bg-muted/20">
                        <td className="px-3 py-1.5 font-mono">
                          <ClickableGloss gloss={pair.gloss1} category="gloss" className="hover:underline cursor-pointer font-mono text-left" />
                        </td>
                        <td className="px-3 py-1.5 font-mono">
                          <ClickableGloss gloss={pair.gloss2} category="gloss" className="hover:underline cursor-pointer font-mono text-left" />
                        </td>
                        <td className="px-3 py-1.5 text-right font-mono">{pair.similarity.toFixed(2)}</td>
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

export default MinimalPairsAnalysis
