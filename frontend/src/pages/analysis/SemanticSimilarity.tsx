import { useState, useMemo } from 'react'
import { Network, Loader2, Search, X } from 'lucide-react'
import { AnalysisHelp } from '@/components/AnalysisHelp'
import { Card, CardContent, CardHeader, CardTitle, CardDescription } from '@/components/ui/Card'
import { useSemanticSimilarity } from '@/hooks/useLinguistic'
import { useActiveWorkspaceName } from '@/components/WorkspaceDatasetSelector'
import MetadataFilter from '@/components/MetadataFilter'
import type { FilterParams } from '@/api'

const RELATION_COLORS: Record<string, string> = {
  synonym: 'bg-success/15 text-success',
  hypernym: 'bg-primary/15 text-primary',
  'co-hyponym': 'bg-chart-4/15 text-chart-4',
  distributional: 'bg-chart-2/15 text-chart-2',
}

export function SemanticSimilarityAnalysis() {
  const workspaceName = useActiveWorkspaceName()
  const [topN, setTopN] = useState(200)
  const [minCount, setMinCount] = useState(5)
  const [filters, setFilters] = useState<FilterParams>({})
  const [search, setSearch] = useState('')

  const { data, isLoading } = useSemanticSimilarity(
    topN,
    minCount,
    workspaceName ?? undefined,
    filters
  )

  const searchLower = search.toLowerCase().trim()

  const filteredPairs = useMemo(() => {
    if (!data?.pairs || !searchLower) return data?.pairs ?? []
    return data.pairs.filter(
      p => p.gloss1.toLowerCase().includes(searchLower) ||
           p.gloss2.toLowerCase().includes(searchLower)
    )
  }, [data?.pairs, searchLower])

  const filteredClusters = useMemo(() => {
    if (!data?.clusters || !searchLower) return data?.clusters ?? []
    return data.clusters
      .map(c => ({
        ...c,
        glosses: c.glosses.filter(g => g.toLowerCase().includes(searchLower)),
      }))
      .filter(c => c.glosses.length > 0 || c.category.toLowerCase().includes(searchLower))
      .map(c => c.glosses.length > 0 ? c : { ...c, glosses: data.clusters.find(o => o.category === c.category)?.glosses ?? [] })
  }, [data?.clusters, searchLower])

  return (
    <div className="p-6 max-w-7xl mx-auto space-y-6">
      <div>
        <h1 className="text-3xl font-bold flex items-center gap-3">
          <Network className="w-7 h-7 text-chart-3" />
          Semantic Similarity
          <AnalysisHelp tool="semantics" />
        </h1>
        <p className="text-muted-foreground mt-1">
          Find semantically related glosses using WordNet and distributional patterns
        </p>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-4 gap-4">
        <Card className="lg:col-span-1">
          <CardHeader className="pb-3">
            <CardTitle className="text-sm">Settings</CardTitle>
          </CardHeader>
          <CardContent className="space-y-4">
            <div>
              <label className="text-xs text-muted-foreground">
                Max glosses: {topN}
              </label>
              <input
                type="range"
                min={50}
                max={500}
                step={50}
                value={topN}
                onChange={e => setTopN(Number(e.target.value))}
                className="w-full"
              />
            </div>
            <div>
              <label className="text-xs text-muted-foreground">
                Min frequency: {minCount}
              </label>
              <input
                type="range"
                min={1}
                max={20}
                step={1}
                value={minCount}
                onChange={e => setMinCount(Number(e.target.value))}
                className="w-full"
              />
            </div>
            <MetadataFilter filters={filters} onChange={setFilters} />
            <div>
              <label className="text-xs text-muted-foreground mb-1 block">Search glosses</label>
              <div className="relative">
                <Search className="absolute left-2 top-1/2 -translate-y-1/2 w-3.5 h-3.5 text-muted-foreground" />
                <input
                  type="text"
                  placeholder="Filter by gloss..."
                  value={search}
                  onChange={e => setSearch(e.target.value)}
                  className="w-full pl-7 pr-7 py-1.5 text-sm border rounded-md bg-background focus:outline-none focus:ring-1 focus:ring-ring"
                />
                {search && (
                  <button
                    onClick={() => setSearch('')}
                    className="absolute right-2 top-1/2 -translate-y-1/2 text-muted-foreground hover:text-foreground"
                  >
                    <X className="w-3.5 h-3.5" />
                  </button>
                )}
              </div>
            </div>
          </CardContent>
        </Card>

        <div className="lg:col-span-3 space-y-4">
          {isLoading ? (
            <Card>
              <CardContent className="py-12 flex items-center justify-center">
                <Loader2 className="w-6 h-6 animate-spin text-muted-foreground" />
              </CardContent>
            </Card>
          ) : data ? (
            <div className="space-y-4 animate-slide-up">
              {/* Summary */}
              <div className="grid grid-cols-3 gap-4">
                <Card>
                  <CardHeader className="pb-2">
                    <CardDescription>WordNet Matched</CardDescription>
                    <CardTitle className="text-2xl">{data.wordnet_matched}</CardTitle>
                  </CardHeader>
                </Card>
                <Card>
                  <CardHeader className="pb-2">
                    <CardDescription>Unmatched (Distributional)</CardDescription>
                    <CardTitle className="text-2xl">{data.unmatched}</CardTitle>
                  </CardHeader>
                </Card>
                <Card>
                  <CardHeader className="pb-2">
                    <CardDescription>Similar Pairs Found</CardDescription>
                    <CardTitle className="text-2xl">{data.pairs.length}</CardTitle>
                  </CardHeader>
                </Card>
              </div>

              {/* Semantic clusters */}
              {filteredClusters.length > 0 && (
                <Card>
                  <CardHeader className="pb-3">
                    <CardTitle className="text-sm">
                      Semantic Clusters
                      {searchLower && (
                        <span className="text-xs text-muted-foreground font-normal ml-2">
                          ({filteredClusters.length} of {data.clusters.length})
                        </span>
                      )}
                    </CardTitle>
                    <CardDescription>
                      Groups of glosses sharing WordNet hypernyms
                    </CardDescription>
                  </CardHeader>
                  <CardContent>
                    <div className="grid grid-cols-2 md:grid-cols-3 gap-3">
                      {filteredClusters.map((c, i) => (
                        <div key={i} className="border rounded-sm p-3">
                          <div className="font-medium text-sm mb-1.5">{c.category}</div>
                          <div className="flex flex-wrap gap-1">
                            {c.glosses.map(g => (
                              <span key={g} className={`inline-block px-1.5 py-0.5 text-xs rounded-sm ${
                                searchLower && g.toLowerCase().includes(searchLower)
                                  ? 'bg-primary/20 text-primary font-medium'
                                  : 'bg-muted'
                              }`}>
                                {g}
                              </span>
                            ))}
                          </div>
                        </div>
                      ))}
                    </div>
                  </CardContent>
                </Card>
              )}

              {/* Similar pairs */}
              {filteredPairs.length > 0 && (
                <Card>
                  <CardHeader className="pb-3">
                    <CardTitle className="text-sm">
                      Similar Pairs
                      {searchLower && (
                        <span className="text-xs text-muted-foreground font-normal ml-2">
                          ({filteredPairs.length} of {data.pairs.length})
                        </span>
                      )}
                    </CardTitle>
                    <CardDescription>
                      Pairs ranked by similarity score
                    </CardDescription>
                  </CardHeader>
                  <CardContent>
                    <div className="overflow-x-auto">
                      <table className="w-full text-sm">
                        <thead>
                          <tr className="border-b text-left bg-muted/50">
                            <th className="py-2 px-3 font-medium text-xs uppercase tracking-wider text-muted-foreground">Gloss 1</th>
                            <th className="py-2 px-3 font-medium text-xs uppercase tracking-wider text-muted-foreground">Gloss 2</th>
                            <th className="py-2 px-3 font-medium text-xs uppercase tracking-wider text-muted-foreground text-right">Similarity</th>
                            <th className="py-2 px-3 font-medium text-xs uppercase tracking-wider text-muted-foreground">Relation</th>
                          </tr>
                        </thead>
                        <tbody>
                          {filteredPairs.map((p, i) => (
                            <tr key={i} className="border-b hover:bg-muted/50">
                              <td className="py-1.5 px-2 font-medium">{p.gloss1}</td>
                              <td className="py-1.5 px-2 font-medium">{p.gloss2}</td>
                              <td className="py-1.5 px-2 text-right tabular-nums">
                                {p.similarity.toFixed(3)}
                              </td>
                              <td className="py-1.5 px-2">
                                <span className={`inline-block px-1.5 py-0.5 text-xs rounded-sm ${
                                  RELATION_COLORS[p.relation_type] || 'bg-muted'
                                }`}>
                                  {p.relation_type}
                                </span>
                              </td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>
                  </CardContent>
                </Card>
              )}

              {searchLower && filteredPairs.length === 0 && filteredClusters.length === 0 && (
                <Card>
                  <CardContent className="py-8 text-center text-muted-foreground">
                    <Search className="w-8 h-8 mx-auto mb-3 opacity-50" />
                    <p className="font-medium">No results for "{search}"</p>
                    <p className="text-sm mt-1">Try a different gloss name.</p>
                  </CardContent>
                </Card>
              )}
            </div>
          ) : null}
        </div>
      </div>
    </div>
  )
}

export default SemanticSimilarityAnalysis
