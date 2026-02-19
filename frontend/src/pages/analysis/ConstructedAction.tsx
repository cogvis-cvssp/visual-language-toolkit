import { useState, useEffect } from 'react'
import { Theater, Loader2, ArrowUpRight, ArrowDownRight } from 'lucide-react'
import { AnalysisHelp } from '@/components/AnalysisHelp'
import { Card, CardContent, CardHeader, CardTitle, CardDescription } from '@/components/ui/Card'
import { TierPicker } from '@/components/TierPicker'
import { useConstructedAction, useAvailableTiers } from '@/hooks/useLinguistic'
import { useActiveWorkspaceName } from '@/components/WorkspaceDatasetSelector'
import MetadataFilter from '@/components/MetadataFilter'
import type { FilterParams } from '@/api'

export function ConstructedActionAnalysis() {
  const workspaceName = useActiveWorkspaceName()
  const [caTiers, setCaTiers] = useState<string[]>([])
  const [glossTiers, setGlossTiers] = useState<string[]>([])
  const [filters, setFilters] = useState<FilterParams>({})

  const { data: allTiers } = useAvailableTiers(workspaceName ?? undefined)

  useEffect(() => {
    if (allTiers && caTiers.length === 0) {
      setCaTiers(allTiers.filter(t => t.suggested_category === 'constructed_action').map(t => t.tier_id))
      setGlossTiers(allTiers.filter(t => t.suggested_category === 'gloss').map(t => t.tier_id))
    }
  }, [allTiers]) // eslint-disable-line react-hooks/exhaustive-deps

  const { data, isLoading } = useConstructedAction(
    caTiers.length > 0 ? caTiers : undefined,
    glossTiers.length > 0 ? glossTiers : undefined,
    50,
    workspaceName ?? undefined,
    filters
  )

  const hasCaTiers = caTiers.length > 0

  return (
    <div className="p-6 max-w-7xl mx-auto space-y-6">
      <div>
        <h1 className="text-3xl font-bold flex items-center gap-3">
          <Theater className="w-7 h-7 text-chart-2" />
          Constructed Action Analysis
          <AnalysisHelp tool="constructed-action" />
        </h1>
        <p className="text-muted-foreground mt-1">
          Compare vocabulary inside vs outside Constructed Action spans
        </p>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-4 gap-4">
        <Card className="lg:col-span-1">
          <CardHeader className="pb-3">
            <CardTitle className="text-sm">Tier Selection</CardTitle>
          </CardHeader>
          <CardContent className="space-y-4">
            <TierPicker
              label="CA tiers"
              selected={caTiers}
              onChange={setCaTiers}
              suggestedCategories={['constructed_action']}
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
          {!hasCaTiers ? (
            <Card>
              <CardContent className="py-12 text-center text-muted-foreground">
                <Theater className="w-12 h-12 mx-auto mb-3 text-chart-2/30" />
                <p className="font-medium">No Constructed Action tiers detected</p>
                <p className="text-sm mt-1">
                  Select CA tiers manually, or this corpus may not include CA annotations.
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
                    <CardDescription>CA Spans</CardDescription>
                    <CardTitle className="text-2xl">{data.ca_spans}</CardTitle>
                  </CardHeader>
                </Card>
                <Card>
                  <CardHeader className="pb-2">
                    <CardDescription>Files with CA</CardDescription>
                    <CardTitle className="text-2xl">{data.files_with_ca}</CardTitle>
                  </CardHeader>
                </Card>
                <Card>
                  <CardHeader className="pb-2">
                    <CardDescription>Total CA Duration</CardDescription>
                    <CardTitle className="text-2xl">{(data.total_ca_duration_ms / 1000).toFixed(1)}s</CardTitle>
                  </CardHeader>
                </Card>
              </div>

              {/* Side-by-side vocabulary */}
              <div className="grid grid-cols-2 gap-4">
                <Card>
                  <CardHeader className="pb-3">
                    <CardTitle className="text-sm">Inside CA</CardTitle>
                    <CardDescription>
                      {data.inside.total_tokens} tokens, {data.inside.vocabulary_size} types
                    </CardDescription>
                  </CardHeader>
                  <CardContent>
                    <div className="space-y-1">
                      {data.inside.top_signs.slice(0, 15).map(s => (
                        <div key={s.sign} className="flex justify-between text-sm">
                          <span>{s.sign}</span>
                          <span className="text-muted-foreground tabular-nums">{s.freq}</span>
                        </div>
                      ))}
                    </div>
                  </CardContent>
                </Card>
                <Card>
                  <CardHeader className="pb-3">
                    <CardTitle className="text-sm">Outside CA</CardTitle>
                    <CardDescription>
                      {data.outside.total_tokens} tokens, {data.outside.vocabulary_size} types
                    </CardDescription>
                  </CardHeader>
                  <CardContent>
                    <div className="space-y-1">
                      {data.outside.top_signs.slice(0, 15).map(s => (
                        <div key={s.sign} className="flex justify-between text-sm">
                          <span>{s.sign}</span>
                          <span className="text-muted-foreground tabular-nums">{s.freq}</span>
                        </div>
                      ))}
                    </div>
                  </CardContent>
                </Card>
              </div>

              {/* Distinctive signs */}
              {data.distinctive_signs.length > 0 && (
                <Card>
                  <CardHeader className="pb-3">
                    <CardTitle className="text-sm">Distinctive Signs</CardTitle>
                    <CardDescription>
                      Signs significantly more frequent inside or outside CA
                    </CardDescription>
                  </CardHeader>
                  <CardContent>
                    <div className="overflow-x-auto">
                      <table className="w-full text-sm">
                        <thead>
                          <tr className="border-b text-left bg-muted/50">
                            <th className="py-2 px-3 font-medium text-xs uppercase tracking-wider text-muted-foreground">Sign</th>
                            <th className="py-2 px-3 font-medium text-xs uppercase tracking-wider text-muted-foreground text-right">Inside CA</th>
                            <th className="py-2 px-3 font-medium text-xs uppercase tracking-wider text-muted-foreground text-right">Outside CA</th>
                            <th className="py-2 px-3 font-medium text-xs uppercase tracking-wider text-muted-foreground text-right">Ratio</th>
                            <th className="py-2 px-3 font-medium text-xs uppercase tracking-wider text-muted-foreground">Direction</th>
                          </tr>
                        </thead>
                        <tbody>
                          {data.distinctive_signs.slice(0, 30).map(s => (
                            <tr key={s.sign} className="border-b hover:bg-muted/50">
                              <td className="py-1.5 px-2 font-medium">{s.sign}</td>
                              <td className="py-1.5 px-2 text-right tabular-nums">{s.inside_freq}</td>
                              <td className="py-1.5 px-2 text-right tabular-nums">{s.outside_freq}</td>
                              <td className="py-1.5 px-2 text-right tabular-nums">{s.ratio.toFixed(2)}x</td>
                              <td className="py-1.5 px-2">
                                {s.direction === 'ca_preferred' ? (
                                  <span className="inline-flex items-center gap-1 text-xs text-success">
                                    <ArrowUpRight className="w-3 h-3" /> CA-preferred
                                  </span>
                                ) : (
                                  <span className="inline-flex items-center gap-1 text-xs text-warning">
                                    <ArrowDownRight className="w-3 h-3" /> Non-CA-preferred
                                  </span>
                                )}
                              </td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>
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

export default ConstructedActionAnalysis
