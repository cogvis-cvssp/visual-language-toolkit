import { useState, useMemo } from 'react'
import { AnalysisHelp } from '@/components/AnalysisHelp'
import {
  BookOpen,
  Loader2,
  Database,
  Info,
} from 'lucide-react'
import {
  BarChart,
  Bar,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip as RechartsTooltip,
  ResponsiveContainer,
  RadarChart,
  Radar,
  PolarGrid,
  PolarAngleAxis,
  PolarRadiusAxis,
  Cell,
} from 'recharts'
import { useActiveWorkspaceName } from '@/components/WorkspaceDatasetSelector'
import { useLexicalRichness, usePerSignerRichness } from '@/hooks/useLinguistic'
import { Tooltip } from '@/components/ui/Tooltip'
import MetadataFilter from '@/components/MetadataFilter'
import { useSortable } from '@/hooks/useSortable'
import type { FilterParams } from '@/api'

// ============================================================================
// Metric Card with Tooltip
// ============================================================================

function MetricCard({
  label,
  value,
  description,
  highlight,
}: {
  label: string
  value: string | number
  description: string
  highlight?: boolean
}) {
  return (
    <div className={`border p-4 ${highlight ? 'border-primary bg-primary/5' : 'bg-card'}`}>
      <div className="flex items-center justify-between mb-1">
        <span className="text-xs text-muted-foreground font-medium">{label}</span>
        <Tooltip content={description} side="top">
          <Info className="w-3 h-3 text-muted-foreground cursor-help" />
        </Tooltip>
      </div>
      <div className="text-xl font-bold font-mono tabular-nums">
        {typeof value === 'number' ? value.toLocaleString() : value}
      </div>
    </div>
  )
}

// ============================================================================
// Main Component
// ============================================================================

export function LexicalRichnessAnalysis() {
  const workspace = useActiveWorkspaceName()
  const [mattrWindow, setMattrWindow] = useState(50)
  const [filters, setFilters] = useState<FilterParams>({})

  const { data, isLoading, isError, error } = useLexicalRichness(mattrWindow, workspace ?? undefined, filters)
  const { data: signerData } = usePerSignerRichness(mattrWindow, workspace ?? undefined, filters)
  const { sorted: sortedSigners, sortKey, sortDir, toggleSort } = useSortable(signerData)

  // Radar chart data for overview
  const radarData = useMemo(() => {
    if (!data) return []
    return [
      { metric: 'TTR', value: data.ttr, fullMark: 1 },
      { metric: 'MATTR', value: data.mattr, fullMark: 1 },
      { metric: "Simpson's D", value: data.simpsons_d, fullMark: 1 },
      { metric: 'Hapax %', value: data.hapax_pct / 100, fullMark: 1 },
      { metric: 'Predictability', value: 1 - Math.min(data.yules_k / 200, 1), fullMark: 1 },
    ]
  }, [data])

  // Signer comparison chart
  const signerChartData = useMemo(() => {
    if (!signerData) return []
    return signerData.map((s) => ({
      name: s.participant.length > 12 ? s.participant.slice(0, 12) + '...' : s.participant,
      fullName: s.participant,
      ttr: s.ttr,
      mattr: s.mattr,
      tokens: s.total_tokens,
      vocab: s.vocabulary_size,
    }))
  }, [signerData])

  if (!workspace) {
    return (
      <div className="h-full flex items-center justify-center">
        <div className="text-center text-muted-foreground">
          <Database className="w-12 h-12 mx-auto mb-4 opacity-50" />
          <p className="font-medium">No Active Workspace</p>
          <p className="text-sm mt-1">Select a workspace to analyze lexical richness</p>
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
            <BookOpen className="w-6 h-6 text-primary" />
            <div>
              <h1 className="text-xl font-bold flex items-center gap-2">Lexical Richness <AnalysisHelp tool="richness" /></h1>
              <p className="text-sm text-muted-foreground">
                Quantitative vocabulary diversity metrics
              </p>
            </div>
          </div>
          <div className="flex items-center gap-2">
            <label className="text-xs text-muted-foreground">MATTR window:</label>
            <input
              type="number"
              value={mattrWindow}
              onChange={(e) => setMattrWindow(Math.max(5, parseInt(e.target.value) || 50))}
              className="w-16 px-2 py-1 text-sm font-mono border bg-background"
              min={5}
              max={500}
            />
          </div>
        </div>

        <MetadataFilter filters={filters} onChange={setFilters} />

        {/* Primary Metrics */}
        <div className="grid grid-cols-2 md:grid-cols-4 gap-3">
          <MetricCard
            label="Total Tokens (N)"
            value={data.total_tokens}
            description="Total number of sign tokens in the corpus"
          />
          <MetricCard
            label="Vocabulary (V)"
            value={data.vocabulary_size}
            description="Number of unique sign types"
          />
          <MetricCard
            label="Type-Token Ratio"
            value={data.ttr.toFixed(4)}
            description="V/N -- basic vocabulary diversity. Higher = more diverse. Sensitive to text length."
            highlight
          />
          <MetricCard
            label="MATTR"
            value={data.mattr.toFixed(4)}
            description={`Moving Average TTR with window=${mattrWindow}. Length-independent diversity measure.`}
            highlight
          />
        </div>

        {/* Hapax & Advanced Metrics */}
        <div className="grid grid-cols-2 md:grid-cols-3 lg:grid-cols-6 gap-3">
          <MetricCard
            label="Hapax Legomena"
            value={`${data.hapax_count} (${data.hapax_pct}%)`}
            description="Words occurring exactly once. High % suggests rich, varied vocabulary."
          />
          <MetricCard
            label="Dis Legomena"
            value={`${data.dis_legomena_count} (${data.dis_legomena_pct}%)`}
            description="Words occurring exactly twice."
          />
          <MetricCard
            label="Yule's K"
            value={data.yules_k.toFixed(2)}
            description="Vocabulary consistency measure. Lower = more diverse. Length-independent."
          />
          <MetricCard
            label="Simpson's D"
            value={data.simpsons_d.toFixed(4)}
            description="Probability two random tokens are different types. Higher = more diverse."
          />
          <MetricCard
            label="Brunet's W"
            value={data.brunets_w.toFixed(2)}
            description="N^(V^-0.172). Lower = richer vocabulary."
          />
          <MetricCard
            label="Honore's R"
            value={data.honores_r.toFixed(2)}
            description="100*ln(N)/(1-V1/V). Higher = richer vocabulary. Based on hapax ratio."
          />
        </div>

        {/* Visual Row */}
        <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
          {/* Radar Chart */}
          <div className="border bg-card">
            <div className="px-4 py-3 border-b">
              <h3 className="text-sm font-semibold">Diversity Profile</h3>
              <p className="text-xs text-muted-foreground">Normalized diversity metrics (0-1)</p>
            </div>
            <div className="p-4 h-[350px]">
              <ResponsiveContainer width="100%" height="100%">
                <RadarChart data={radarData}>
                  <PolarGrid className="opacity-30" />
                  <PolarAngleAxis dataKey="metric" tick={{ fontSize: 11 }} />
                  <PolarRadiusAxis angle={90} domain={[0, 1]} tick={{ fontSize: 9 }} />
                  <Radar
                    dataKey="value"
                    stroke="hsl(var(--primary))"
                    fill="hsl(var(--primary))"
                    fillOpacity={0.3}
                    strokeWidth={2}
                  />
                </RadarChart>
              </ResponsiveContainer>
            </div>
          </div>

          {/* Per-signer comparison */}
          {signerChartData.length > 0 && (
            <div className="border bg-card">
              <div className="px-4 py-3 border-b">
                <h3 className="text-sm font-semibold">Per-Signer TTR Comparison</h3>
                <p className="text-xs text-muted-foreground">
                  Vocabulary diversity by signer (TTR and MATTR)
                </p>
              </div>
              <div className="p-4 h-[350px]">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart
                    data={signerChartData}
                    margin={{ top: 5, right: 20, bottom: 5, left: 10 }}
                  >
                    <CartesianGrid strokeDasharray="3 3" className="opacity-30" />
                    <XAxis dataKey="name" tick={{ fontSize: 10 }} />
                    <YAxis tick={{ fontSize: 10 }} domain={[0, 'auto']} />
                    <RechartsTooltip
                      contentStyle={{
                        fontSize: 12,
                        background: 'hsl(var(--card))',
                        border: '1px solid hsl(var(--border))',
                      }}
                      formatter={(value: number, name: string) => [
                        value.toFixed(4),
                        name === 'ttr' ? 'TTR' : 'MATTR',
                      ]}
                    />
                    <Bar dataKey="ttr" name="TTR" fill="hsl(var(--primary))" radius={[2, 2, 0, 0]}>
                      {signerChartData.map((_, i) => (
                        <Cell key={i} fill={`hsl(${200 + i * 30}, 70%, 55%)`} />
                      ))}
                    </Bar>
                    <Bar dataKey="mattr" name="MATTR" fill="hsl(var(--primary) / 0.5)" radius={[2, 2, 0, 0]} />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </div>
          )}
        </div>

        {/* Per-signer table */}
        {signerData && signerData.length > 0 && (
          <div className="border bg-card">
            <div className="px-4 py-3 border-b">
              <h3 className="text-sm font-semibold">Per-Signer Richness Details</h3>
            </div>
            <div className="max-h-[400px] overflow-auto">
              <table className="w-full text-sm">
                <thead className="bg-muted sticky top-0 z-10">
                  <tr>
                    <th className="text-left px-3 py-2 font-medium cursor-pointer select-none hover:text-foreground" onClick={() => toggleSort('participant')}>Signer{sortKey === 'participant' ? (sortDir === 'asc' ? ' ↑' : ' ↓') : ''}</th>
                    <th className="text-right px-3 py-2 font-medium cursor-pointer select-none hover:text-foreground" onClick={() => toggleSort('total_tokens')}>Tokens{sortKey === 'total_tokens' ? (sortDir === 'asc' ? ' ↑' : ' ↓') : ''}</th>
                    <th className="text-right px-3 py-2 font-medium cursor-pointer select-none hover:text-foreground" onClick={() => toggleSort('vocabulary_size')}>Vocab{sortKey === 'vocabulary_size' ? (sortDir === 'asc' ? ' ↑' : ' ↓') : ''}</th>
                    <th className="text-right px-3 py-2 font-medium cursor-pointer select-none hover:text-foreground" onClick={() => toggleSort('ttr')}>TTR{sortKey === 'ttr' ? (sortDir === 'asc' ? ' ↑' : ' ↓') : ''}</th>
                    <th className="text-right px-3 py-2 font-medium cursor-pointer select-none hover:text-foreground" onClick={() => toggleSort('mattr')}>MATTR{sortKey === 'mattr' ? (sortDir === 'asc' ? ' ↑' : ' ↓') : ''}</th>
                    <th className="text-right px-3 py-2 font-medium cursor-pointer select-none hover:text-foreground" onClick={() => toggleSort('hapax_count')}>Hapax{sortKey === 'hapax_count' ? (sortDir === 'asc' ? ' ↑' : ' ↓') : ''}</th>
                    <th className="text-right px-3 py-2 font-medium cursor-pointer select-none hover:text-foreground" onClick={() => toggleSort('yules_k')}>Yule's K{sortKey === 'yules_k' ? (sortDir === 'asc' ? ' ↑' : ' ↓') : ''}</th>
                  </tr>
                </thead>
                <tbody>
                  {sortedSigners.map((s) => (
                    <tr key={s.participant} className="border-t hover:bg-muted/20">
                      <td className="px-3 py-1.5 font-mono">{s.participant}</td>
                      <td className="px-3 py-1.5 text-right font-mono">{s.total_tokens.toLocaleString()}</td>
                      <td className="px-3 py-1.5 text-right font-mono">{s.vocabulary_size.toLocaleString()}</td>
                      <td className="px-3 py-1.5 text-right font-mono">{s.ttr.toFixed(4)}</td>
                      <td className="px-3 py-1.5 text-right font-mono">{s.mattr.toFixed(4)}</td>
                      <td className="px-3 py-1.5 text-right font-mono">{s.hapax_count}</td>
                      <td className="px-3 py-1.5 text-right font-mono text-muted-foreground">
                        {s.yules_k.toFixed(2)}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        )}
      </div>
    </div>
  )
}

export default LexicalRichnessAnalysis
