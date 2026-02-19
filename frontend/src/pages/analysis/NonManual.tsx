import { useState, useEffect } from 'react'
import { Eye, Loader2 } from 'lucide-react'
import { AnalysisHelp } from '@/components/AnalysisHelp'
import { Card, CardContent, CardHeader, CardTitle, CardDescription } from '@/components/ui/Card'
import { TierPicker } from '@/components/TierPicker'
import { TierBadge } from '@/components/TierBadge'
import { useNonManualCooccurrence, useAvailableTiers } from '@/hooks/useLinguistic'
import { useActiveWorkspaceName } from '@/components/WorkspaceDatasetSelector'
import MetadataFilter from '@/components/MetadataFilter'
import type { FilterParams } from '@/api'

export function NonManualAnalysis() {
  const workspaceName = useActiveWorkspaceName()
  const [manualTiers, setManualTiers] = useState<string[]>([])
  const [nmTiers, setNmTiers] = useState<string[]>([])
  const [filters, setFilters] = useState<FilterParams>({})

  const { data: allTiers } = useAvailableTiers(workspaceName ?? undefined)

  useEffect(() => {
    if (allTiers && manualTiers.length === 0) {
      setManualTiers(allTiers.filter(t => t.suggested_category === 'gloss').map(t => t.tier_id))
      setNmTiers(allTiers.filter(t => t.suggested_category === 'nonmanual').map(t => t.tier_id))
    }
  }, [allTiers]) // eslint-disable-line react-hooks/exhaustive-deps

  const { data, isLoading } = useNonManualCooccurrence(
    manualTiers.length > 0 ? manualTiers : undefined,
    nmTiers.length > 0 ? nmTiers : undefined,
    undefined,
    5,
    100,
    workspaceName ?? undefined,
    filters
  )

  const hasNmTiers = nmTiers.length > 0

  return (
    <div className="p-6 max-w-7xl mx-auto space-y-6">
      <div>
        <h1 className="text-3xl font-bold flex items-center gap-3">
          <Eye className="w-7 h-7 text-chart-3" />
          Non-Manual Feature Co-occurrence
          <AnalysisHelp tool="nonmanual" />
        </h1>
        <p className="text-muted-foreground mt-1">
          Which non-manual features co-occur with which signs, and how consistently?
        </p>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-4 gap-4">
        <Card className="lg:col-span-1">
          <CardHeader className="pb-3">
            <CardTitle className="text-sm">Tier Selection</CardTitle>
          </CardHeader>
          <CardContent className="space-y-4">
            <TierPicker
              label="Manual / Gloss tiers"
              selected={manualTiers}
              onChange={setManualTiers}
              suggestedCategories={['gloss']}
            />
            <TierPicker
              label="Non-manual tiers"
              selected={nmTiers}
              onChange={setNmTiers}
              suggestedCategories={['nonmanual']}
            />
            <MetadataFilter filters={filters} onChange={setFilters} />
          </CardContent>
        </Card>

        <div className="lg:col-span-3 space-y-4">
          {!hasNmTiers ? (
            <Card>
              <CardContent className="py-12 text-center text-muted-foreground">
                <Eye className="w-12 h-12 mx-auto mb-3 text-chart-3/30" />
                <p className="font-medium">No non-manual tiers detected</p>
                <p className="text-sm mt-1">
                  This corpus may not have non-manual annotation tiers, or they may need to be
                  selected manually using the tier picker.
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
              {/* Summary cards */}
              <div className="grid grid-cols-3 gap-4">
                <Card>
                  <CardHeader className="pb-2">
                    <CardDescription>Signs Analyzed</CardDescription>
                    <CardTitle className="text-2xl">{data.total_signs_analyzed.toLocaleString()}</CardTitle>
                  </CardHeader>
                </Card>
                <Card>
                  <CardHeader className="pb-2">
                    <CardDescription>Overall NM Rate</CardDescription>
                    <CardTitle className="text-2xl">{(data.overall_nm_rate * 100).toFixed(1)}%</CardTitle>
                  </CardHeader>
                </Card>
                <Card>
                  <CardHeader className="pb-2">
                    <CardDescription>Signs with Data</CardDescription>
                    <CardTitle className="text-2xl">{data.signs.length}</CardTitle>
                  </CardHeader>
                </Card>
              </div>

              {/* Table */}
              <Card>
                <CardHeader className="pb-3">
                  <CardTitle className="text-sm">Per-Sign Non-Manual Rates</CardTitle>
                </CardHeader>
                <CardContent>
                  <div className="overflow-x-auto">
                    <table className="w-full text-sm">
                      <thead>
                        <tr className="border-b text-left bg-muted/50">
                          <th className="py-2 px-3 font-medium text-xs uppercase tracking-wider text-muted-foreground">Sign</th>
                          <th className="py-2 px-3 font-medium text-xs uppercase tracking-wider text-muted-foreground text-right">Count</th>
                          <th className="py-2 px-3 font-medium text-xs uppercase tracking-wider text-muted-foreground text-right">With NM</th>
                          <th className="py-2 px-3 font-medium text-xs uppercase tracking-wider text-muted-foreground text-right">NM Rate</th>
                          <th className="py-2 px-3 font-medium text-xs uppercase tracking-wider text-muted-foreground">Top Forms</th>
                        </tr>
                      </thead>
                      <tbody>
                        {data.signs.map(s => (
                          <tr key={s.sign} className="border-b hover:bg-muted/50">
                            <td className="py-1.5 px-2 font-medium">{s.sign.toUpperCase()}</td>
                            <td className="py-1.5 px-2 text-right tabular-nums">{s.total_count}</td>
                            <td className="py-1.5 px-2 text-right tabular-nums">{s.with_nonmanual}</td>
                            <td className="py-1.5 px-2 text-right">
                              <span className={`tabular-nums ${
                                s.nonmanual_rate > 0.5 ? 'text-primary font-medium' : ''
                              }`}>
                                {(s.nonmanual_rate * 100).toFixed(1)}%
                              </span>
                            </td>
                            <td className="py-1.5 px-2">
                              <div className="flex flex-wrap gap-1">
                                {s.forms.slice(0, 3).map((f, i) => (
                                  <TierBadge key={i} category="nonmanual" className="text-[10px]">
                                    {f.tier_label.toLowerCase()} ({f.count})
                                  </TierBadge>
                                ))}
                              </div>
                            </td>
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
      </div>
    </div>
  )
}

export default NonManualAnalysis
