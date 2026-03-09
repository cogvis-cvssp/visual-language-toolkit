import { useState, useEffect } from 'react'
import { Braces, Loader2 } from 'lucide-react'
import { AnalysisHelp } from '@/components/AnalysisHelp'
import { Card, CardContent, CardHeader, CardTitle, CardDescription } from '@/components/ui/Card'
import { TierPicker } from '@/components/TierPicker'
import { useClauseStructure, useAvailableTiers } from '@/hooks/useLinguistic'
import { useActiveWorkspaceName } from '@/components/WorkspaceDatasetSelector'
import MetadataFilter from '@/components/MetadataFilter'
import type { FilterParams } from '@/api'

export function ClauseAnalysis() {
  const workspaceName = useActiveWorkspaceName()
  const [clauseTiers, setClauseTiers] = useState<string[]>([])
  const [glossTiers, setGlossTiers] = useState<string[]>([])
  const [filters, setFilters] = useState<FilterParams>({})

  const { data: allTiers } = useAvailableTiers(workspaceName ?? undefined)

  useEffect(() => {
    if (allTiers && clauseTiers.length === 0) {
      setClauseTiers(allTiers.filter(t => t.suggested_category === 'clause').map(t => t.tier_id))
      setGlossTiers(allTiers.filter(t => t.suggested_category === 'gloss').map(t => t.tier_id))
    }
  }, [allTiers]) // eslint-disable-line react-hooks/exhaustive-deps

  const { data, isLoading } = useClauseStructure(
    clauseTiers.length > 0 ? clauseTiers : undefined,
    glossTiers.length > 0 ? glossTiers : undefined,
    50,
    workspaceName ?? undefined,
    filters
  )

  const hasClauseTiers = clauseTiers.length > 0

  return (
    <div className="p-6 max-w-7xl mx-auto space-y-6">
      <div>
        <h1 className="text-3xl font-bold flex items-center gap-3">
          <Braces className="w-7 h-7 text-chart-4" />
          Clause Structure
          <AnalysisHelp tool="clauses" />
        </h1>
        <p className="text-muted-foreground mt-1">
          What is the internal structure of different clause types?
        </p>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-4 gap-4">
        <Card className="lg:col-span-1">
          <CardHeader className="pb-3">
            <CardTitle className="text-sm">Tier Selection</CardTitle>
          </CardHeader>
          <CardContent className="space-y-4">
            <TierPicker
              label="Clause tiers"
              selected={clauseTiers}
              onChange={setClauseTiers}
              suggestedCategories={['clause']}
            />
            <TierPicker
              label="Gloss tiers"
              selected={glossTiers}
              onChange={setGlossTiers}
              suggestedCategories={['gloss']}
            />
            <MetadataFilter filters={filters} onChange={setFilters} />
          </CardContent>
        </Card>

        <div className="lg:col-span-3 space-y-4">
          {!hasClauseTiers ? (
            <Card>
              <CardContent className="py-12 text-center text-muted-foreground">
                <Braces className="w-12 h-12 mx-auto mb-3 text-chart-4/30" />
                <p className="font-medium">No clause tiers detected</p>
                <p className="text-sm mt-1">
                  Select clause tiers manually, or this corpus may not include clause-level annotations.
                </p>
              </CardContent>
            </Card>
          ) : isLoading ? (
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
                    <CardDescription>Total Clauses</CardDescription>
                    <CardTitle className="text-2xl">{data.total_clauses}</CardTitle>
                  </CardHeader>
                </Card>
                <Card>
                  <CardHeader className="pb-2">
                    <CardDescription>Clause Types</CardDescription>
                    <CardTitle className="text-2xl">{data.clause_types.length}</CardTitle>
                  </CardHeader>
                </Card>
                <Card>
                  <CardHeader className="pb-2">
                    <CardDescription>Avg Signs/Clause</CardDescription>
                    <CardTitle className="text-2xl">{data.avg_signs_per_clause}</CardTitle>
                  </CardHeader>
                </Card>
              </div>

              {/* Clause type cards */}
              {data.clause_types.map(ct => (
                <Card key={ct.type}>
                  <CardHeader className="pb-3">
                    <div className="flex items-center justify-between">
                      <CardTitle className="text-base">{ct.type}</CardTitle>
                      <span className="text-xs text-muted-foreground">{ct.tier}</span>
                    </div>
                    <CardDescription>
                      {ct.count} clauses · {ct.avg_duration_ms.toFixed(0)}ms avg ·{' '}
                      {ct.avg_signs_per_clause.toFixed(1)} signs/clause ·{' '}
                      {ct.vocabulary_size} unique signs
                    </CardDescription>
                  </CardHeader>
                  {ct.top_signs.length > 0 && (
                    <CardContent>
                      <div className="flex flex-wrap gap-1.5">
                        {ct.top_signs.slice(0, 20).map(s => (
                          <span
                            key={s.sign}
                            className="inline-block px-2 py-0.5 text-xs bg-muted rounded-sm"
                          >
                            {s.sign} <span className="text-muted-foreground">({s.freq})</span>
                          </span>
                        ))}
                      </div>
                    </CardContent>
                  )}
                </Card>
              ))}
            </div>
          ) : null}
        </div>
      </div>
    </div>
  )
}

export default ClauseAnalysis
