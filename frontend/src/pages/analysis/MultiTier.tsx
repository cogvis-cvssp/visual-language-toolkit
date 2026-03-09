import { useState, useMemo, useEffect } from 'react'
import { Layers, Loader2, Search } from 'lucide-react'
import { AnalysisHelp } from '@/components/AnalysisHelp'
import { Card, CardContent, CardHeader, CardTitle } from '@/components/ui/Card'
import { Button } from '@/components/ui/Button'
import { Input } from '@/components/ui/Input'
import { TierPicker } from '@/components/TierPicker'
import { TierBadge } from '@/components/TierBadge'
import { useTierCategoryMap, getTierColors, formatLabel } from '@/lib/tierColors'
import { useMultiTierConcordance, useAvailableTiers } from '@/hooks/useLinguistic'
import { useActiveWorkspaceName } from '@/components/WorkspaceDatasetSelector'
import MetadataFilter from '@/components/MetadataFilter'
import type { FilterParams } from '@/api'

export function MultiTierAnalysis() {
  const workspaceName = useActiveWorkspaceName()
  const [target, setTarget] = useState('')
  const [searchTarget, setSearchTarget] = useState('')
  const [anchorTiers, setAnchorTiers] = useState<string[]>([])
  const [displayTiers, setDisplayTiers] = useState<string[]>([])
  const [contextMs, setContextMs] = useState(2000)
  const [filters, setFilters] = useState<FilterParams>({})

  const tierCategoryMap = useTierCategoryMap()
  const { data: allTiers } = useAvailableTiers(workspaceName ?? undefined)

  // Auto-select tiers on load
  useEffect(() => {
    if (allTiers && anchorTiers.length === 0) {
      const glossTiers = allTiers.filter(t => t.suggested_category === 'gloss').map(t => t.tier_id)
      if (glossTiers.length > 0) setAnchorTiers(glossTiers)
      setDisplayTiers(allTiers.map(t => t.tier_id))
    }
  }, [allTiers]) // eslint-disable-line react-hooks/exhaustive-deps

  const { data, isLoading } = useMultiTierConcordance(
    searchTarget,
    anchorTiers.length > 0 ? anchorTiers : undefined,
    displayTiers.length > 0 ? displayTiers : undefined,
    contextMs,
    200,
    workspaceName ?? undefined,
    filters
  )

  const handleSearch = () => {
    if (target.trim()) setSearchTarget(target.trim())
  }

  // Collect unique display tiers from results for table columns
  const displayTierColumns = useMemo(() => {
    if (!data?.hits) return []
    const tierSet = new Set<string>()
    for (const hit of data.hits) {
      for (const ov of hit.overlapping) {
        tierSet.add(ov.tier)
      }
    }
    return [...tierSet].sort()
  }, [data?.hits])

  return (
    <div className="p-6 max-w-7xl mx-auto space-y-6">
      <div>
        <h1 className="text-3xl font-bold flex items-center gap-3">
          <Layers className="w-7 h-7 text-primary" />
          Multi-Tier Concordance
          <AnalysisHelp tool="multi-tier" />
        </h1>
        <p className="text-muted-foreground mt-1">
          See what happens on ALL tiers when a specific sign is produced
        </p>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-4 gap-4">
        {/* Controls */}
        <Card className="lg:col-span-1">
          <CardHeader className="pb-3">
            <CardTitle className="text-sm">Search</CardTitle>
          </CardHeader>
          <CardContent className="space-y-4">
            <div className="flex gap-2">
              <Input
                value={target}
                onChange={e => setTarget(e.target.value)}
                placeholder="Enter gloss..."
                onKeyDown={e => e.key === 'Enter' && handleSearch()}
              />
              <Button onClick={handleSearch} disabled={!target.trim()}>
                <Search className="w-4 h-4" />
              </Button>
            </div>

            <div>
              <label className="text-xs text-muted-foreground">
                Context window: {contextMs}ms
              </label>
              <input
                type="range"
                min={0}
                max={5000}
                step={250}
                value={contextMs}
                onChange={e => setContextMs(Number(e.target.value))}
                className="w-full"
              />
            </div>

            <TierPicker
              label="Anchor tiers"
              selected={anchorTiers}
              onChange={setAnchorTiers}
              suggestedCategories={['gloss']}
            />

            <TierPicker
              label="Display tiers"
              selected={displayTiers}
              onChange={setDisplayTiers}
              suggestedCategories={['gloss', 'nonmanual', 'constructed_action', 'clause', 'translation']}
            />

            <MetadataFilter filters={filters} onChange={setFilters} />
          </CardContent>
        </Card>

        {/* Results */}
        <Card className="lg:col-span-3">
          <CardHeader className="pb-3">
            <CardTitle className="text-sm">
              {data ? `${data.total_hits} hits` : 'Results'}
              {searchTarget && ` for "${searchTarget}"`}
            </CardTitle>
          </CardHeader>
          <CardContent>
            {isLoading ? (
              <div className="flex items-center justify-center py-12">
                <Loader2 className="w-6 h-6 animate-spin text-muted-foreground" />
              </div>
            ) : !data?.hits?.length ? (
              <div className="text-center py-12 text-muted-foreground">
                {searchTarget ? 'No hits found' : 'Enter a gloss to search'}
              </div>
            ) : (
              <div className="overflow-x-auto animate-slide-up">
                <table className="w-full text-sm">
                  <thead>
                    <tr className="border-b text-left bg-muted/50">
                      <th className="py-2 px-3 font-medium text-xs uppercase tracking-wider text-muted-foreground">File</th>
                      <th className="py-2 px-3 font-medium text-xs uppercase tracking-wider text-muted-foreground">Time</th>
                      <th className="py-2 px-3 font-medium text-xs uppercase tracking-wider text-muted-foreground">Anchor</th>
                      {displayTierColumns.map(tier => {
                        const cat = tierCategoryMap.get(tier)
                        const colors = getTierColors(cat)
                        return (
                          <th key={tier} className={`py-2 px-3 font-medium text-xs uppercase tracking-wider ${colors.text}`}>
                            {tier}
                          </th>
                        )
                      })}
                    </tr>
                  </thead>
                  <tbody>
                    {data.hits.map((hit, i) => (
                      <tr key={i} className="border-b hover:bg-muted/50">
                        <td className="py-1.5 px-2 text-xs text-muted-foreground max-w-32 truncate">
                          {hit.file_name}
                        </td>
                        <td className="py-1.5 px-2 text-xs tabular-nums">
                          {(hit.start_ms / 1000).toFixed(1)}s
                        </td>
                        <td className="py-1.5 px-2 font-semibold text-primary">
                          {hit.anchor_label.toUpperCase()}
                        </td>
                        {displayTierColumns.map(tier => {
                          const overlaps = hit.overlapping.filter(o => o.tier === tier)
                          const cat = tierCategoryMap.get(tier)
                          return (
                            <td key={tier} className="py-1.5 px-2 text-xs">
                              {overlaps.length > 0 ? (
                                <div className="space-y-0.5">
                                  {overlaps.map((o, j) => (
                                    <TierBadge
                                      key={j}
                                      category={o.overlap_pct > 50 ? cat : undefined}
                                      className={`text-[10px] ${o.overlap_pct <= 50 ? 'opacity-60' : ''}`}
                                    >
                                      {formatLabel(o.label, cat)}
                                      <span className="ml-0.5 opacity-60">{o.overlap_pct}%</span>
                                    </TierBadge>
                                  ))}
                                </div>
                              ) : (
                                <span className="text-muted-foreground/30">—</span>
                              )}
                            </td>
                          )
                        })}
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </CardContent>
        </Card>
      </div>
    </div>
  )
}

export default MultiTierAnalysis
