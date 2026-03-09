import { useState, useEffect } from 'react'
import { AnalysisHelp } from '@/components/AnalysisHelp'
import {
  Hand,
  Loader2,
  Database,
  AlertCircle,
} from 'lucide-react'
import { Card, CardContent, CardHeader, CardTitle } from '@/components/ui/Card'
import { useHandComparison } from '@/hooks/useCorpus'
import { useAvailableTiers } from '@/hooks/useLinguistic'
import { useActiveWorkspaceName } from '@/components/WorkspaceDatasetSelector'
import { TierPicker } from '@/components/TierPicker'
import { ClickableGloss } from '@/components/explore/ClickableGloss'
import { useSortable } from '@/hooks/useSortable'

export function HandednessAnalysis() {
  const workspace = useActiveWorkspaceName()
  const { data: allTiers } = useAvailableTiers(workspace ?? undefined)

  const [leftTiers, setLeftTiers] = useState<string[]>([])
  const [rightTiers, setRightTiers] = useState<string[]>([])

  // Auto-select tiers on first load: prefer left_hand/right_hand categories,
  // then fall back to tiers containing "lh"/"rh" in their name
  useEffect(() => {
    if (allTiers && leftTiers.length === 0 && rightTiers.length === 0) {
      const leftByCategory = allTiers
        .filter(t => t.suggested_category === 'left_hand')
        .map(t => t.tier_id)
      const rightByCategory = allTiers
        .filter(t => t.suggested_category === 'right_hand')
        .map(t => t.tier_id)

      if (leftByCategory.length > 0 || rightByCategory.length > 0) {
        setLeftTiers(leftByCategory)
        setRightTiers(rightByCategory)
      } else {
        // Heuristic: tier names containing "lh" or "left" for left, "rh" or "right" for right
        const leftGuess = allTiers
          .filter(t => {
            const lower = t.tier_id.toLowerCase()
            return (lower.includes('lh') || lower.includes('left')) && lower.includes('gloss')
          })
          .map(t => t.tier_id)
        const rightGuess = allTiers
          .filter(t => {
            const lower = t.tier_id.toLowerCase()
            return (lower.includes('rh') || lower.includes('right')) && lower.includes('gloss')
          })
          .map(t => t.tier_id)
        setLeftTiers(leftGuess)
        setRightTiers(rightGuess)
      }
    }
  }, [allTiers]) // eslint-disable-line react-hooks/exhaustive-deps

  const hasTiers = leftTiers.length > 0 || rightTiers.length > 0

  const { data, isLoading, isError, error } = useHandComparison(
    50,
    workspace ?? undefined,
    hasTiers ? leftTiers : undefined,
    hasTiers ? rightTiers : undefined,
  )

  const { sorted: sortedLeft, sortKey: leftSortKey, sortDir: leftSortDir, toggleSort: toggleLeftSort } = useSortable(data?.left_vocab)
  const { sorted: sortedRight, sortKey: rightSortKey, sortDir: rightSortDir, toggleSort: toggleRightSort } = useSortable(data?.right_vocab)
  const { sorted: sortedSimul, sortKey: simulSortKey, sortDir: simulSortDir, toggleSort: toggleSimulSort } = useSortable(data?.simultaneous)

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

  const noData = data && data.left_hand.total_tokens === 0 && data.right_hand.total_tokens === 0

  return (
    <div className="p-6 max-w-7xl mx-auto space-y-6">
      <div>
        <h1 className="text-xl font-semibold flex items-center gap-2">
          <Hand className="w-5 h-5" />
          Handedness Analysis
          <AnalysisHelp tool="handedness" />
        </h1>
        <p className="text-sm text-muted-foreground mt-1">
          Compare left vs right hand glosses. Select which tiers represent each hand.
        </p>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-4 gap-4">
        {/* Settings sidebar */}
        <Card className="lg:col-span-1">
          <CardHeader className="pb-3">
            <CardTitle className="text-sm">Tier Selection</CardTitle>
          </CardHeader>
          <CardContent className="space-y-4">
            <TierPicker
              label="Left hand tiers"
              selected={leftTiers}
              onChange={setLeftTiers}
              suggestedCategories={['left_hand', 'gloss']}
            />
            <TierPicker
              label="Right hand tiers"
              selected={rightTiers}
              onChange={setRightTiers}
              suggestedCategories={['right_hand', 'gloss']}
            />
          </CardContent>
        </Card>

        {/* Results */}
        <div className="lg:col-span-3 space-y-6">
          {!hasTiers ? (
            <Card>
              <CardContent className="py-12 text-center text-muted-foreground">
                <Hand className="w-12 h-12 mx-auto mb-3 opacity-30" />
                <p className="font-medium">Select tiers for left and right hand</p>
                <p className="text-sm mt-1">
                  Use the tier picker to choose which tiers contain left-hand and right-hand glosses.
                </p>
              </CardContent>
            </Card>
          ) : isLoading ? (
            <div className="border p-8 text-center">
              <Loader2 className="w-6 h-6 animate-spin mx-auto" />
            </div>
          ) : isError ? (
            <div className="border border-destructive/50 bg-destructive/10 p-4 text-destructive">
              Error: {(error as Error).message}
            </div>
          ) : noData ? (
            <div className="border p-8 text-center text-muted-foreground">
              <AlertCircle className="w-8 h-8 mx-auto mb-3 opacity-50" />
              <p className="font-medium">No data found for selected tiers</p>
              <p className="text-sm mt-1">
                The selected tiers have no annotated segments. Try selecting different tiers.
              </p>
            </div>
          ) : data ? (
            <div className="space-y-6">
              {/* Side-by-side stat cards */}
              <div className="grid grid-cols-2 gap-4">
                <Card>
                  <CardHeader className="pb-2">
                    <CardTitle className="text-sm">Left Hand</CardTitle>
                  </CardHeader>
                  <CardContent className="space-y-1 text-sm">
                    <div className="flex justify-between">
                      <span className="text-muted-foreground">Tokens</span>
                      <span className="font-mono">{data.left_hand.total_tokens.toLocaleString()}</span>
                    </div>
                    <div className="flex justify-between">
                      <span className="text-muted-foreground">Vocabulary</span>
                      <span className="font-mono">{data.left_hand.vocabulary_size.toLocaleString()}</span>
                    </div>
                    <div className="flex justify-between">
                      <span className="text-muted-foreground">Avg Duration</span>
                      <span className="font-mono">{data.left_hand.avg_duration_ms.toFixed(0)} ms</span>
                    </div>
                    <div className="flex justify-between">
                      <span className="text-muted-foreground">Files</span>
                      <span className="font-mono">{data.left_hand.file_count}</span>
                    </div>
                  </CardContent>
                </Card>

                <Card>
                  <CardHeader className="pb-2">
                    <CardTitle className="text-sm">Right Hand</CardTitle>
                  </CardHeader>
                  <CardContent className="space-y-1 text-sm">
                    <div className="flex justify-between">
                      <span className="text-muted-foreground">Tokens</span>
                      <span className="font-mono">{data.right_hand.total_tokens.toLocaleString()}</span>
                    </div>
                    <div className="flex justify-between">
                      <span className="text-muted-foreground">Vocabulary</span>
                      <span className="font-mono">{data.right_hand.vocabulary_size.toLocaleString()}</span>
                    </div>
                    <div className="flex justify-between">
                      <span className="text-muted-foreground">Avg Duration</span>
                      <span className="font-mono">{data.right_hand.avg_duration_ms.toFixed(0)} ms</span>
                    </div>
                    <div className="flex justify-between">
                      <span className="text-muted-foreground">Files</span>
                      <span className="font-mono">{data.right_hand.file_count}</span>
                    </div>
                  </CardContent>
                </Card>
              </div>

              {/* Overlap stats */}
              <div className="flex items-center gap-3">
                <Card className="flex-1">
                  <CardContent className="pt-4">
                    <div className="text-xl font-bold font-mono">{data.shared_count}</div>
                    <div className="text-xs text-muted-foreground">Shared Signs</div>
                  </CardContent>
                </Card>
                <Card className="flex-1">
                  <CardContent className="pt-4">
                    <div className="text-xl font-bold font-mono">{data.left_only_count}</div>
                    <div className="text-xs text-muted-foreground">Left Only</div>
                  </CardContent>
                </Card>
                <Card className="flex-1">
                  <CardContent className="pt-4">
                    <div className="text-xl font-bold font-mono">{data.right_only_count}</div>
                    <div className="text-xs text-muted-foreground">Right Only</div>
                  </CardContent>
                </Card>
              </div>

              {/* Vocabulary comparison */}
              <div className="grid grid-cols-2 gap-4">
                <Card>
                  <CardHeader className="pb-3">
                    <CardTitle className="text-sm">
                      Left Hand Vocabulary
                      <span className="text-xs text-muted-foreground font-normal ml-2">
                        (top {data.left_vocab.length})
                      </span>
                    </CardTitle>
                  </CardHeader>
                  <CardContent className="p-0">
                    <div className="max-h-[300px] overflow-auto">
                      <table className="w-full text-sm">
                        <thead className="bg-muted sticky top-0 z-10">
                          <tr>
                            <th className="text-left px-3 py-1.5 font-medium cursor-pointer select-none hover:text-foreground" onClick={() => toggleLeftSort('gloss')}>Gloss{leftSortKey === 'gloss' ? (leftSortDir === 'asc' ? ' ↑' : ' ↓') : ''}</th>
                            <th className="text-right px-3 py-1.5 font-medium cursor-pointer select-none hover:text-foreground" onClick={() => toggleLeftSort('freq')}>Freq{leftSortKey === 'freq' ? (leftSortDir === 'asc' ? ' ↑' : ' ↓') : ''}</th>
                          </tr>
                        </thead>
                        <tbody>
                          {sortedLeft.map((v) => (
                            <tr key={v.gloss} className="border-t hover:bg-muted/20">
                              <td className="px-3 py-1 font-mono">
                                <ClickableGloss gloss={v.gloss} category="left_hand" className="hover:underline cursor-pointer font-mono text-left" />
                              </td>
                              <td className="px-3 py-1 text-right font-mono text-muted-foreground">{v.freq}</td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>
                  </CardContent>
                </Card>

                <Card>
                  <CardHeader className="pb-3">
                    <CardTitle className="text-sm">
                      Right Hand Vocabulary
                      <span className="text-xs text-muted-foreground font-normal ml-2">
                        (top {data.right_vocab.length})
                      </span>
                    </CardTitle>
                  </CardHeader>
                  <CardContent className="p-0">
                    <div className="max-h-[300px] overflow-auto">
                      <table className="w-full text-sm">
                        <thead className="bg-muted sticky top-0 z-10">
                          <tr>
                            <th className="text-left px-3 py-1.5 font-medium cursor-pointer select-none hover:text-foreground" onClick={() => toggleRightSort('gloss')}>Gloss{rightSortKey === 'gloss' ? (rightSortDir === 'asc' ? ' ↑' : ' ↓') : ''}</th>
                            <th className="text-right px-3 py-1.5 font-medium cursor-pointer select-none hover:text-foreground" onClick={() => toggleRightSort('freq')}>Freq{rightSortKey === 'freq' ? (rightSortDir === 'asc' ? ' ↑' : ' ↓') : ''}</th>
                          </tr>
                        </thead>
                        <tbody>
                          {sortedRight.map((v) => (
                            <tr key={v.gloss} className="border-t hover:bg-muted/20">
                              <td className="px-3 py-1 font-mono">
                                <ClickableGloss gloss={v.gloss} category="right_hand" className="hover:underline cursor-pointer font-mono text-left" />
                              </td>
                              <td className="px-3 py-1 text-right font-mono text-muted-foreground">{v.freq}</td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>
                  </CardContent>
                </Card>
              </div>

              {/* Simultaneous signs */}
              {data.simultaneous.length > 0 && (
                <Card>
                  <CardHeader className="pb-3">
                    <CardTitle className="text-sm">
                      Simultaneous Signs
                      <span className="text-xs text-muted-foreground font-normal ml-2">
                        (overlapping left + right hand)
                      </span>
                    </CardTitle>
                  </CardHeader>
                  <CardContent className="p-0">
                    <div className="max-h-[300px] overflow-auto">
                      <table className="w-full text-sm">
                        <thead className="bg-muted sticky top-0 z-10">
                          <tr>
                            <th className="text-left px-3 py-1.5 font-medium cursor-pointer select-none hover:text-foreground" onClick={() => toggleSimulSort('left_gloss')}>Left{simulSortKey === 'left_gloss' ? (simulSortDir === 'asc' ? ' ↑' : ' ↓') : ''}</th>
                            <th className="text-left px-3 py-1.5 font-medium cursor-pointer select-none hover:text-foreground" onClick={() => toggleSimulSort('right_gloss')}>Right{simulSortKey === 'right_gloss' ? (simulSortDir === 'asc' ? ' ↑' : ' ↓') : ''}</th>
                            <th className="text-right px-3 py-1.5 font-medium cursor-pointer select-none hover:text-foreground" onClick={() => toggleSimulSort('freq')}>Freq{simulSortKey === 'freq' ? (simulSortDir === 'asc' ? ' ↑' : ' ↓') : ''}</th>
                          </tr>
                        </thead>
                        <tbody>
                          {sortedSimul.map((s, i) => (
                            <tr key={i} className="border-t hover:bg-muted/20">
                              <td className="px-3 py-1 font-mono">
                                <ClickableGloss gloss={s.left_gloss} category="left_hand" className="hover:underline cursor-pointer font-mono text-left" />
                              </td>
                              <td className="px-3 py-1 font-mono">
                                <ClickableGloss gloss={s.right_gloss} category="right_hand" className="hover:underline cursor-pointer font-mono text-left" />
                              </td>
                              <td className="px-3 py-1 text-right font-mono text-muted-foreground">{s.freq}</td>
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

export default HandednessAnalysis
