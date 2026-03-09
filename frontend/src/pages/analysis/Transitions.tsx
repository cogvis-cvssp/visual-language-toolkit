import { useState, useMemo, useCallback } from 'react'
import { AnalysisHelp } from '@/components/AnalysisHelp'
import {
  ArrowRight,
  Loader2,
  Database,
  SortAsc,
  SortDesc,
} from 'lucide-react'
import {
  BarChart,
  Bar,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip as RechartsTooltip,
  ResponsiveContainer,
  ScatterChart,
  Scatter,
  Cell,
  ZAxis,
} from 'recharts'
import { useActiveWorkspaceName } from '@/components/WorkspaceDatasetSelector'
import { useSignTransitions } from '@/hooks/useLinguistic'
import MetadataFilter from '@/components/MetadataFilter'
import type { FilterParams } from '@/api'

// ============================================================================
// Heatmap Cell Color
// ============================================================================

function heatColor(value: number, max: number): string {
  if (value === 0) return 'transparent'
  const ratio = Math.min(value / Math.max(max * 0.3, 0.01), 1)
  const hue = 200 - ratio * 170 // blue -> red
  const lightness = 85 - ratio * 45
  return `hsl(${hue}, 80%, ${lightness}%)`
}

// ============================================================================
// Main Component
// ============================================================================

export function TransitionsAnalysis() {
  const workspace = useActiveWorkspaceName()
  const [topN, setTopN] = useState(20)
  const [sortBy, setSortBy] = useState<'entropy' | 'predictability' | 'frequency'>('frequency')
  const [sortAsc, setSortAsc] = useState(false)
  const [hoveredSign, setHoveredSign] = useState<string | null>(null)
  const [filters, setFilters] = useState<FilterParams>({})

  const { data, isLoading, isError, error } = useSignTransitions(topN, workspace ?? undefined, filters)

  const maxProb = useMemo(() => {
    if (!data?.matrix) return 0
    return Math.max(...data.matrix.flat())
  }, [data?.matrix])

  // Sorted entropy scores for the table/chart
  const sortedEntropy = useMemo(() => {
    if (!data?.entropy_scores) return []
    const scores = [...data.entropy_scores]
    scores.sort((a, b) => {
      const va = sortBy === 'frequency' ? (data.frequencies[a.sign] || 0) : a[sortBy]
      const vb = sortBy === 'frequency' ? (data.frequencies[b.sign] || 0) : b[sortBy]
      return sortAsc ? va - vb : vb - va
    })
    return scores
  }, [data, sortBy, sortAsc])

  // Scatter data for entropy vs frequency
  const scatterData = useMemo(() => {
    if (!data) return []
    return data.entropy_scores.map((e) => ({
      sign: e.sign,
      entropy: e.entropy,
      frequency: data.frequencies[e.sign] || 0,
      predictability: e.predictability,
    }))
  }, [data])

  // Top followers for hovered sign
  const hoveredFollowers = useMemo(() => {
    if (!data || !hoveredSign) return []
    const idx = data.signs.indexOf(hoveredSign)
    if (idx < 0) return []
    const row = data.matrix[idx]
    return data.signs
      .map((s, i) => ({ sign: s, prob: row[i] }))
      .filter((x) => x.prob > 0)
      .sort((a, b) => b.prob - a.prob)
      .slice(0, 10)
  }, [data, hoveredSign])

  const handleSort = useCallback((col: typeof sortBy) => {
    setSortBy((prev) => {
      if (prev === col) {
        setSortAsc((a) => !a)
        return col
      }
      setSortAsc(false)
      return col
    })
  }, [])

  if (!workspace) {
    return (
      <div className="h-full flex items-center justify-center">
        <div className="text-center text-muted-foreground">
          <Database className="w-12 h-12 mx-auto mb-4 opacity-50" />
          <p className="font-medium">No Active Workspace</p>
          <p className="text-sm mt-1">Select a workspace to view sign transitions</p>
        </div>
      </div>
    )
  }

  if (isLoading) {
    return (
      <div className="h-full flex items-center justify-center">
        <Loader2 className="w-8 h-8 animate-spin text-muted-foreground" />
      </div>
    )
  }

  if (isError) {
    return (
      <div className="p-6 border border-destructive/50 bg-destructive/10 text-destructive">
        Error: {(error as Error).message}
      </div>
    )
  }

  if (!data) return null

  return (
    <div className="h-full overflow-auto">
      <div className="p-6 space-y-6 max-w-[1400px] mx-auto">
        {/* Header */}
        <div className="flex items-center justify-between">
          <div className="flex items-center gap-3">
            <ArrowRight className="w-6 h-6 text-primary" />
            <div>
              <h1 className="text-xl font-bold flex items-center gap-2">Sign Transitions <AnalysisHelp tool="transitions" /></h1>
              <p className="text-sm text-muted-foreground">
                Bigram transition probabilities: given sign X, what follows?
              </p>
            </div>
          </div>
          <div className="flex items-center gap-2">
            <label className="text-xs text-muted-foreground">Top N signs:</label>
            <select
              value={topN}
              onChange={(e) => setTopN(parseInt(e.target.value))}
              className="px-2 py-1 text-sm border bg-background font-mono"
            >
              {[10, 15, 20, 25, 30].map((n) => (
                <option key={n} value={n}>{n}</option>
              ))}
            </select>
          </div>
        </div>

        <MetadataFilter filters={filters} onChange={setFilters} />

        {/* Heatmap + Followers */}
        <div className="grid grid-cols-1 lg:grid-cols-[1fr_280px] gap-4">
          {/* Transition Heatmap */}
          <div className="border bg-card overflow-auto">
            <div className="px-4 py-3 border-b">
              <h3 className="text-sm font-semibold">Transition Probability Matrix</h3>
              <p className="text-xs text-muted-foreground">
                P(column | row) -- hover to inspect
              </p>
            </div>
            <div className="p-2 overflow-auto">
              <div className="inline-block min-w-fit">
                {/* Column headers */}
                <div className="flex">
                  <div className="w-[72px] flex-shrink-0" />
                  {data.signs.map((s) => (
                    <div
                      key={s}
                      className="w-7 h-[60px] flex items-end justify-center"
                      title={s}
                    >
                      <span className="text-[7px] font-mono transform -rotate-90 origin-bottom-left whitespace-nowrap truncate max-w-[55px]">
                        {s}
                      </span>
                    </div>
                  ))}
                </div>
                {/* Rows */}
                {data.matrix.map((row, i) => (
                  <div
                    key={data.signs[i]}
                    className="flex"
                    onMouseEnter={() => setHoveredSign(data.signs[i])}
                    onMouseLeave={() => setHoveredSign(null)}
                  >
                    <div className="w-[72px] flex-shrink-0 text-[8px] font-mono flex items-center justify-end pr-1 truncate">
                      {data.signs[i]}
                    </div>
                    {row.map((prob, j) => (
                      <div
                        key={j}
                        className="w-7 h-7 flex items-center justify-center text-[7px] font-mono border border-background/30"
                        style={{ backgroundColor: heatColor(prob, maxProb) }}
                        title={`P(${data.signs[j]} | ${data.signs[i]}) = ${prob.toFixed(3)}`}
                      >
                        {prob > 0.05 ? prob.toFixed(2) : ''}
                      </div>
                    ))}
                  </div>
                ))}
              </div>
            </div>
          </div>

          {/* Hovered sign followers */}
          <div className="border bg-card">
            <div className="px-4 py-3 border-b">
              <h3 className="text-sm font-semibold">
                {hoveredSign ? `After "${hoveredSign}"` : 'Hover a row'}
              </h3>
              <p className="text-xs text-muted-foreground">Top following signs</p>
            </div>
            <div className="p-3">
              {hoveredFollowers.length > 0 ? (
                <div className="space-y-1">
                  {hoveredFollowers.map((f) => (
                    <div key={f.sign} className="flex items-center gap-2">
                      <span className="font-mono text-xs w-16 truncate">{f.sign}</span>
                      <div className="flex-1 bg-muted h-4 relative overflow-hidden">
                        <div
                          className="h-full bg-primary/70"
                          style={{ width: `${f.prob * 100}%` }}
                        />
                      </div>
                      <span className="font-mono text-xs text-muted-foreground w-10 text-right">
                        {(f.prob * 100).toFixed(1)}%
                      </span>
                    </div>
                  ))}
                </div>
              ) : (
                <p className="text-xs text-muted-foreground text-center py-8">
                  Hover over a row in the matrix to see transition probabilities
                </p>
              )}
            </div>
          </div>
        </div>

        {/* Entropy Scatter + Table */}
        <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
          {/* Entropy vs Frequency Scatter */}
          <div className="border bg-card">
            <div className="px-4 py-3 border-b">
              <h3 className="text-sm font-semibold">Entropy vs. Frequency</h3>
              <p className="text-xs text-muted-foreground">
                High entropy = unpredictable transitions
              </p>
            </div>
            <div className="p-4 h-[350px]">
              <ResponsiveContainer width="100%" height="100%">
                <ScatterChart margin={{ top: 10, right: 20, bottom: 10, left: 10 }}>
                  <CartesianGrid strokeDasharray="3 3" className="opacity-30" />
                  <XAxis
                    dataKey="frequency"
                    name="Frequency"
                    tick={{ fontSize: 10 }}
                    label={{ value: 'Frequency', position: 'insideBottom', offset: -3, fontSize: 11 }}
                    scale="log"
                    domain={['auto', 'auto']}
                  />
                  <YAxis
                    dataKey="entropy"
                    name="Entropy"
                    tick={{ fontSize: 10 }}
                    label={{ value: 'Entropy (bits)', angle: -90, position: 'insideLeft', fontSize: 11 }}
                  />
                  <ZAxis dataKey="frequency" range={[30, 200]} />
                  <RechartsTooltip
                    contentStyle={{
                      fontSize: 12,
                      background: 'hsl(var(--card))',
                      border: '1px solid hsl(var(--border))',
                    }}
                    formatter={(value: number, name: string) => [
                      name === 'Entropy' ? value.toFixed(3) : value.toLocaleString(),
                      name,
                    ]}
                    labelFormatter={(_: unknown, payload: Array<{ payload?: { sign?: string } }>) =>
                      payload[0]?.payload?.sign || ''
                    }
                  />
                  <Scatter data={scatterData} fill="hsl(var(--primary))">
                    {scatterData.map((entry, i) => (
                      <Cell
                        key={i}
                        fill={`hsl(${200 + entry.predictability * 160}, 70%, 50%)`}
                      />
                    ))}
                  </Scatter>
                </ScatterChart>
              </ResponsiveContainer>
            </div>
          </div>

          {/* Predictability Bar Chart */}
          <div className="border bg-card">
            <div className="px-4 py-3 border-b">
              <h3 className="text-sm font-semibold">Predictability Score</h3>
              <p className="text-xs text-muted-foreground">
                1 = always same follower, 0 = random
              </p>
            </div>
            <div className="p-4 h-[350px]">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart
                  data={sortedEntropy.slice(0, 20)}
                  layout="vertical"
                  margin={{ top: 5, right: 20, bottom: 5, left: 60 }}
                >
                  <CartesianGrid strokeDasharray="3 3" className="opacity-30" />
                  <XAxis type="number" tick={{ fontSize: 10 }} domain={[0, 1]} />
                  <YAxis
                    type="category"
                    dataKey="sign"
                    tick={{ fontSize: 9, fontFamily: 'monospace' }}
                    width={55}
                  />
                  <RechartsTooltip
                    contentStyle={{
                      fontSize: 12,
                      background: 'hsl(var(--card))',
                      border: '1px solid hsl(var(--border))',
                    }}
                  />
                  <Bar dataKey="predictability" fill="hsl(var(--primary))" radius={[0, 4, 4, 0]}>
                    {sortedEntropy.slice(0, 20).map((entry, i) => (
                      <Cell
                        key={i}
                        fill={`hsl(${120 + (1 - entry.predictability) * 120}, 70%, 50%)`}
                      />
                    ))}
                  </Bar>
                </BarChart>
              </ResponsiveContainer>
            </div>
          </div>
        </div>

        {/* Entropy Table */}
        <div className="border bg-card">
          <div className="px-4 py-3 border-b">
            <h3 className="text-sm font-semibold">Entropy & Predictability Scores</h3>
          </div>
          <div className="max-h-[400px] overflow-auto">
            <table className="w-full text-sm">
              <thead className="bg-muted sticky top-0 z-10">
                <tr>
                  <th className="text-left px-3 py-2 font-medium">Sign</th>
                  <th
                    className="text-right px-3 py-2 font-medium cursor-pointer select-none hover:text-primary"
                    onClick={() => handleSort('frequency')}
                  >
                    Frequency {sortBy === 'frequency' && (sortAsc ? <SortAsc className="w-3 h-3 inline" /> : <SortDesc className="w-3 h-3 inline" />)}
                  </th>
                  <th
                    className="text-right px-3 py-2 font-medium cursor-pointer select-none hover:text-primary"
                    onClick={() => handleSort('entropy')}
                  >
                    Entropy (bits) {sortBy === 'entropy' && (sortAsc ? <SortAsc className="w-3 h-3 inline" /> : <SortDesc className="w-3 h-3 inline" />)}
                  </th>
                  <th
                    className="text-right px-3 py-2 font-medium cursor-pointer select-none hover:text-primary"
                    onClick={() => handleSort('predictability')}
                  >
                    Predictability {sortBy === 'predictability' && (sortAsc ? <SortAsc className="w-3 h-3 inline" /> : <SortDesc className="w-3 h-3 inline" />)}
                  </th>
                </tr>
              </thead>
              <tbody>
                {sortedEntropy.map((e) => (
                  <tr key={e.sign} className="border-t hover:bg-muted/20">
                    <td className="px-3 py-1.5 font-mono">{e.sign}</td>
                    <td className="px-3 py-1.5 text-right font-mono">
                      {(data.frequencies[e.sign] || 0).toLocaleString()}
                    </td>
                    <td className="px-3 py-1.5 text-right font-mono">{e.entropy.toFixed(3)}</td>
                    <td className="px-3 py-1.5 text-right">
                      <div className="flex items-center justify-end gap-2">
                        <div className="w-20 bg-muted h-2">
                          <div
                            className="h-full"
                            style={{
                              width: `${e.predictability * 100}%`,
                              backgroundColor: `hsl(${120 + (1 - e.predictability) * 120}, 70%, 50%)`,
                            }}
                          />
                        </div>
                        <span className="font-mono text-xs w-12 text-right">
                          {(e.predictability * 100).toFixed(1)}%
                        </span>
                      </div>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      </div>
    </div>
  )
}

export default TransitionsAnalysis
