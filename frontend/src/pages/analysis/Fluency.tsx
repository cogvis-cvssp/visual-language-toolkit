import { useState, useMemo } from 'react'
import { AnalysisHelp } from '@/components/AnalysisHelp'
import {
  Timer,
  Loader2,
  Database,
  Users,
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
import { useFluencyStats, usePerSignerFluency } from '@/hooks/useLinguistic'
import MetadataFilter from '@/components/MetadataFilter'
import { useSortable } from '@/hooks/useSortable'
import type { FilterParams } from '@/api'

// ============================================================================
// Stat Card
// ============================================================================

function StatCard({ label, value }: { label: string; value: string }) {
  return (
    <div className="border bg-card p-4">
      <div className="text-xl font-bold font-mono tabular-nums">{value}</div>
      <div className="text-xs text-muted-foreground mt-0.5">{label}</div>
    </div>
  )
}

// ============================================================================
// Main Component
// ============================================================================

export function FluencyAnalysis() {
  const workspace = useActiveWorkspaceName()
  const [showTab, setShowTab] = useState<'files' | 'signers'>('files')
  const [filters, setFilters] = useState<FilterParams>({})

  const { data, isLoading, isError, error } = useFluencyStats(workspace ?? undefined, filters)
  const { data: signerData } = usePerSignerFluency(workspace ?? undefined, filters)
  const { sorted: sortedFiles, sortKey: fileSortKey, sortDir: fileSortDir, toggleSort: toggleFileSort } = useSortable(data?.file_stats)
  const { sorted: sortedSigners, sortKey: signerSortKey, sortDir: signerSortDir, toggleSort: toggleSignerSort } = useSortable(signerData)

  // Summary stats
  const summary = useMemo(() => {
    if (!data?.file_stats || data.file_stats.length === 0) return null
    const files = data.file_stats
    const avgSPM = files.reduce((s, f) => s + f.signs_per_min, 0) / files.length
    const avgDur = files.reduce((s, f) => s + f.avg_sign_duration_ms, 0) / files.length
    return {
      fileCount: files.length,
      avgSignsPerMin: avgSPM.toFixed(1),
      avgSignDuration: avgDur.toFixed(0),
      avgPause: data.global_avg_pause_ms.toFixed(0),
      medianPause: data.global_median_pause_ms.toFixed(0),
    }
  }, [data])

  // File-level signing rate bar chart
  const fileRateData = useMemo(() => {
    if (!data?.file_stats) return []
    return data.file_stats.slice(0, 30).map((f) => ({
      name: f.file_stem.length > 20 ? f.file_stem.slice(0, 20) + '...' : f.file_stem,
      fullName: f.file_name,
      signs_per_min: f.signs_per_min,
      sign_count: f.sign_count,
      avg_duration: f.avg_sign_duration_ms,
    }))
  }, [data])

  // Duration vs frequency scatter data
  const scatterData = useMemo(() => {
    if (!data?.duration_vs_frequency) return []
    return data.duration_vs_frequency.slice(0, 100)
  }, [data])

  if (!workspace) {
    return (
      <div className="h-full flex items-center justify-center">
        <div className="text-center text-muted-foreground">
          <Database className="w-12 h-12 mx-auto mb-4 opacity-50" />
          <p className="font-medium">No Active Workspace</p>
          <p className="text-sm mt-1">Select a workspace to analyze fluency</p>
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
        <div className="flex items-center gap-3">
          <Timer className="w-6 h-6 text-primary" />
          <div>
            <h1 className="text-xl font-bold flex items-center gap-2">Temporal / Fluency Analysis <AnalysisHelp tool="fluency" /></h1>
            <p className="text-sm text-muted-foreground">
              Signing rate, pause patterns, and temporal dynamics
            </p>
          </div>
        </div>

        <MetadataFilter filters={filters} onChange={setFilters} />

        {/* Summary Stats */}
        {summary && (
          <div className="grid grid-cols-2 md:grid-cols-5 gap-3">
            <StatCard label="Files Analyzed" value={summary.fileCount.toString()} />
            <StatCard label="Avg Signs/Min" value={summary.avgSignsPerMin} />
            <StatCard label="Avg Sign Duration" value={`${summary.avgSignDuration}ms`} />
            <StatCard label="Avg Pause" value={`${summary.avgPause}ms`} />
            <StatCard label="Median Pause" value={`${summary.medianPause}ms`} />
          </div>
        )}

        {/* Tab switcher */}
        <div className="flex gap-1 border-b">
          <button
            onClick={() => setShowTab('files')}
            className={`px-4 py-2 text-sm font-medium border-b-2 ${
              showTab === 'files'
                ? 'border-primary text-foreground'
                : 'border-transparent text-muted-foreground hover:text-foreground'
            }`}
          >
            <Timer className="w-4 h-4 inline mr-2" />
            Per File
          </button>
          <button
            onClick={() => setShowTab('signers')}
            className={`px-4 py-2 text-sm font-medium border-b-2 ${
              showTab === 'signers'
                ? 'border-primary text-foreground'
                : 'border-transparent text-muted-foreground hover:text-foreground'
            }`}
          >
            <Users className="w-4 h-4 inline mr-2" />
            Per Signer
          </button>
        </div>

        {showTab === 'files' ? (
          <>
            {/* Signs per minute bar chart */}
            <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
              <div className="border bg-card">
                <div className="px-4 py-3 border-b">
                  <h3 className="text-sm font-semibold">Signs per Minute by File</h3>
                  <p className="text-xs text-muted-foreground">Signing rate ranked</p>
                </div>
                <div className="p-4 h-[400px]">
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart
                      data={fileRateData}
                      layout="vertical"
                      margin={{ top: 5, right: 20, bottom: 5, left: 100 }}
                    >
                      <CartesianGrid strokeDasharray="3 3" className="opacity-30" />
                      <XAxis type="number" tick={{ fontSize: 10 }} />
                      <YAxis
                        type="category"
                        dataKey="name"
                        tick={{ fontSize: 9, fontFamily: 'monospace' }}
                        width={95}
                      />
                      <RechartsTooltip
                        contentStyle={{
                          fontSize: 12,
                          background: 'hsl(var(--card))',
                          border: '1px solid hsl(var(--border))',
                        }}
                        formatter={(value: number, name: string) => [
                          name === 'signs_per_min' ? `${value} signs/min` : `${value}ms`,
                          name === 'signs_per_min' ? 'Rate' : 'Avg Duration',
                        ]}
                      />
                      <Bar dataKey="signs_per_min" fill="hsl(var(--primary))" radius={[0, 4, 4, 0]}>
                        {fileRateData.map((_, i) => (
                          <Cell key={i} fill={`hsl(${200 + i * 5}, 70%, ${50 + i}%)`} />
                        ))}
                      </Bar>
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              </div>

              {/* Pause Histogram */}
              {data.pause_histogram.length > 0 && (
                <div className="border bg-card">
                  <div className="px-4 py-3 border-b">
                    <h3 className="text-sm font-semibold">Inter-Sign Pause Distribution</h3>
                    <p className="text-xs text-muted-foreground">Gap duration between consecutive signs</p>
                  </div>
                  <div className="p-4 h-[400px]">
                    <ResponsiveContainer width="100%" height="100%">
                      <BarChart data={data.pause_histogram} margin={{ top: 5, right: 20, bottom: 5, left: 0 }}>
                        <CartesianGrid strokeDasharray="3 3" className="opacity-30" />
                        <XAxis
                          dataKey="bin_start"
                          tick={{ fontSize: 10 }}
                          tickFormatter={(v) => `${v}ms`}
                        />
                        <YAxis tick={{ fontSize: 10 }} />
                        <RechartsTooltip
                          contentStyle={{
                            fontSize: 12,
                            background: 'hsl(var(--card))',
                            border: '1px solid hsl(var(--border))',
                          }}
                          labelFormatter={(v) => `${v}ms - ${v + (data.pause_histogram[1]?.bin_start - data.pause_histogram[0]?.bin_start || 100)}ms`}
                          formatter={(value: number) => [value.toLocaleString(), 'Pauses']}
                        />
                        <Bar dataKey="count" fill="hsl(220, 70%, 55%)" radius={[2, 2, 0, 0]} />
                      </BarChart>
                    </ResponsiveContainer>
                  </div>
                </div>
              )}
            </div>

            {/* Duration vs Frequency Scatter */}
            {scatterData.length > 0 && (
              <div className="border bg-card">
                <div className="px-4 py-3 border-b">
                  <h3 className="text-sm font-semibold">Duration vs. Frequency</h3>
                  <p className="text-xs text-muted-foreground">
                    Do more frequent signs tend to be shorter? (Zipf-like effect)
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
                        dataKey="mean_duration_ms"
                        name="Mean Duration"
                        tick={{ fontSize: 10 }}
                        label={{ value: 'Mean Duration (ms)', angle: -90, position: 'insideLeft', fontSize: 11 }}
                      />
                      <ZAxis dataKey="frequency" range={[20, 150]} />
                      <RechartsTooltip
                        contentStyle={{
                          fontSize: 12,
                          background: 'hsl(var(--card))',
                          border: '1px solid hsl(var(--border))',
                        }}
                        formatter={(value: number, name: string) => [
                          name === 'Mean Duration' ? `${value.toFixed(0)}ms` : value.toLocaleString(),
                          name,
                        ]}
                        labelFormatter={(_: unknown, payload: Array<{ payload?: { gloss?: string } }>) =>
                          payload[0]?.payload?.gloss || ''
                        }
                      />
                      <Scatter data={scatterData} fill="hsl(var(--primary))">
                        {scatterData.map((_, i) => (
                          <Cell key={i} fill={`hsl(${200 + (i * 3) % 160}, 60%, 55%)`} />
                        ))}
                      </Scatter>
                    </ScatterChart>
                  </ResponsiveContainer>
                </div>
              </div>
            )}

            {/* File Stats Table */}
            <div className="border bg-card">
              <div className="px-4 py-3 border-b">
                <h3 className="text-sm font-semibold">Per-File Fluency Details</h3>
              </div>
              <div className="max-h-[400px] overflow-auto">
                <table className="w-full text-sm">
                  <thead className="bg-muted sticky top-0 z-10">
                    <tr>
                      <th className="text-left px-3 py-2 font-medium cursor-pointer select-none hover:text-foreground" onClick={() => toggleFileSort('file_stem')}>File{fileSortKey === 'file_stem' ? (fileSortDir === 'asc' ? ' ↑' : ' ↓') : ''}</th>
                      <th className="text-right px-3 py-2 font-medium cursor-pointer select-none hover:text-foreground" onClick={() => toggleFileSort('sign_count')}>Signs{fileSortKey === 'sign_count' ? (fileSortDir === 'asc' ? ' ↑' : ' ↓') : ''}</th>
                      <th className="text-right px-3 py-2 font-medium cursor-pointer select-none hover:text-foreground" onClick={() => toggleFileSort('span_sec')}>Duration (s){fileSortKey === 'span_sec' ? (fileSortDir === 'asc' ? ' ↑' : ' ↓') : ''}</th>
                      <th className="text-right px-3 py-2 font-medium cursor-pointer select-none hover:text-foreground" onClick={() => toggleFileSort('signs_per_min')}>Signs/min{fileSortKey === 'signs_per_min' ? (fileSortDir === 'asc' ? ' ↑' : ' ↓') : ''}</th>
                      <th className="text-right px-3 py-2 font-medium cursor-pointer select-none hover:text-foreground" onClick={() => toggleFileSort('avg_sign_duration_ms')}>Avg Sign (ms){fileSortKey === 'avg_sign_duration_ms' ? (fileSortDir === 'asc' ? ' ↑' : ' ↓') : ''}</th>
                      <th className="text-right px-3 py-2 font-medium cursor-pointer select-none hover:text-foreground" onClick={() => toggleFileSort('pause_count')}>Pauses{fileSortKey === 'pause_count' ? (fileSortDir === 'asc' ? ' ↑' : ' ↓') : ''}</th>
                      <th className="text-right px-3 py-2 font-medium cursor-pointer select-none hover:text-foreground" onClick={() => toggleFileSort('avg_pause_ms')}>Avg Pause (ms){fileSortKey === 'avg_pause_ms' ? (fileSortDir === 'asc' ? ' ↑' : ' ↓') : ''}</th>
                      <th className="text-right px-3 py-2 font-medium cursor-pointer select-none hover:text-foreground" onClick={() => toggleFileSort('median_pause_ms')}>Med Pause (ms){fileSortKey === 'median_pause_ms' ? (fileSortDir === 'asc' ? ' ↑' : ' ↓') : ''}</th>
                    </tr>
                  </thead>
                  <tbody>
                    {sortedFiles.map((f) => (
                      <tr key={f.file_name} className="border-t hover:bg-muted/20">
                        <td className="px-3 py-1.5 font-mono text-xs truncate max-w-[200px]" title={f.file_name}>
                          {f.file_stem}
                        </td>
                        <td className="px-3 py-1.5 text-right font-mono">{f.sign_count}</td>
                        <td className="px-3 py-1.5 text-right font-mono">{f.span_sec.toFixed(1)}</td>
                        <td className="px-3 py-1.5 text-right font-mono font-bold">{f.signs_per_min.toFixed(1)}</td>
                        <td className="px-3 py-1.5 text-right font-mono">{f.avg_sign_duration_ms.toFixed(0)}</td>
                        <td className="px-3 py-1.5 text-right font-mono text-muted-foreground">{f.pause_count}</td>
                        <td className="px-3 py-1.5 text-right font-mono text-muted-foreground">{f.avg_pause_ms.toFixed(0)}</td>
                        <td className="px-3 py-1.5 text-right font-mono text-muted-foreground">{f.median_pause_ms.toFixed(0)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          </>
        ) : (
          /* Signer Tab */
          <>
            {signerData && signerData.length > 0 ? (
              <>
                {/* Signer comparison chart */}
                <div className="border bg-card">
                  <div className="px-4 py-3 border-b">
                    <h3 className="text-sm font-semibold">Signing Rate by Signer</h3>
                    <p className="text-xs text-muted-foreground">Signs per minute comparison</p>
                  </div>
                  <div className="p-4 h-[350px]">
                    <ResponsiveContainer width="100%" height="100%">
                      <BarChart
                        data={signerData}
                        margin={{ top: 5, right: 20, bottom: 5, left: 10 }}
                      >
                        <CartesianGrid strokeDasharray="3 3" className="opacity-30" />
                        <XAxis dataKey="participant" tick={{ fontSize: 10 }} />
                        <YAxis tick={{ fontSize: 10 }} />
                        <RechartsTooltip
                          contentStyle={{
                            fontSize: 12,
                            background: 'hsl(var(--card))',
                            border: '1px solid hsl(var(--border))',
                          }}
                        />
                        <Bar dataKey="signs_per_min" name="Signs/min" fill="hsl(var(--primary))" radius={[4, 4, 0, 0]}>
                          {signerData.map((_, i) => (
                            <Cell key={i} fill={`hsl(${200 + i * 30}, 70%, 55%)`} />
                          ))}
                        </Bar>
                      </BarChart>
                    </ResponsiveContainer>
                  </div>
                </div>

                {/* Signer table */}
                <div className="border bg-card">
                  <div className="px-4 py-3 border-b">
                    <h3 className="text-sm font-semibold">Per-Signer Fluency Details</h3>
                  </div>
                  <div className="max-h-[300px] overflow-auto">
                    <table className="w-full text-sm">
                      <thead className="bg-muted sticky top-0 z-10">
                        <tr>
                          <th className="text-left px-3 py-2 font-medium cursor-pointer select-none hover:text-foreground" onClick={() => toggleSignerSort('participant')}>Signer{signerSortKey === 'participant' ? (signerSortDir === 'asc' ? ' ↑' : ' ↓') : ''}</th>
                          <th className="text-right px-3 py-2 font-medium cursor-pointer select-none hover:text-foreground" onClick={() => toggleSignerSort('sign_count')}>Signs{signerSortKey === 'sign_count' ? (signerSortDir === 'asc' ? ' ↑' : ' ↓') : ''}</th>
                          <th className="text-right px-3 py-2 font-medium cursor-pointer select-none hover:text-foreground" onClick={() => toggleSignerSort('signs_per_min')}>Signs/min{signerSortKey === 'signs_per_min' ? (signerSortDir === 'asc' ? ' ↑' : ' ↓') : ''}</th>
                          <th className="text-right px-3 py-2 font-medium cursor-pointer select-none hover:text-foreground" onClick={() => toggleSignerSort('avg_sign_duration_ms')}>Avg Sign (ms){signerSortKey === 'avg_sign_duration_ms' ? (signerSortDir === 'asc' ? ' ↑' : ' ↓') : ''}</th>
                          <th className="text-right px-3 py-2 font-medium cursor-pointer select-none hover:text-foreground" onClick={() => toggleSignerSort('avg_pause_ms')}>Avg Pause (ms){signerSortKey === 'avg_pause_ms' ? (signerSortDir === 'asc' ? ' ↑' : ' ↓') : ''}</th>
                        </tr>
                      </thead>
                      <tbody>
                        {sortedSigners.map((s) => (
                          <tr key={s.participant} className="border-t hover:bg-muted/20">
                            <td className="px-3 py-1.5 font-mono">{s.participant}</td>
                            <td className="px-3 py-1.5 text-right font-mono">{s.sign_count.toLocaleString()}</td>
                            <td className="px-3 py-1.5 text-right font-mono font-bold">{s.signs_per_min.toFixed(1)}</td>
                            <td className="px-3 py-1.5 text-right font-mono">{s.avg_sign_duration_ms.toFixed(0)}</td>
                            <td className="px-3 py-1.5 text-right font-mono text-muted-foreground">
                              {s.avg_pause_ms.toFixed(0)}
                            </td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </div>
              </>
            ) : (
              <div className="border p-8 text-center text-muted-foreground">
                <Users className="w-12 h-12 mx-auto mb-4 opacity-50" />
                <p className="font-medium">No Signer Data Available</p>
                <p className="text-sm mt-1">
                  ELAN files need PARTICIPANT attributes on tiers for per-signer analysis
                </p>
              </div>
            )}
          </>
        )}
      </div>
    </div>
  )
}

export default FluencyAnalysis
