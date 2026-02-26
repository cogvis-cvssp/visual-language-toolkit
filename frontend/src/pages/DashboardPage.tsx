import { useState, useMemo } from 'react'
import {
  BarChart3,
  FileText,
  Hash,
  Users,
  Database,
  TrendingDown,
  Clock,
  Layers,
  BookOpen,
  Timer,
  Activity,
} from 'lucide-react'
import { SkeletonStatGrid, SkeletonChart } from '@/components/common/LoadingState'
import {
  BarChart,
  Bar,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip as RechartsTooltip,
  ResponsiveContainer,
  AreaChart,
  Area,
  Cell,
  PieChart,
  Pie,
} from 'recharts'
import { useActiveWorkspaceName } from '@/components/WorkspaceDatasetSelector'
import {
  useDashboardStats,
  useFrequencyDistribution,
  useDurationHistogram,
} from '@/hooks/useLinguistic'
import { useCorpusGlosses } from '@/hooks/useCorpus'
import SourceFilter from '@/components/SourceFilter'

// ============================================================================
// Helpers
// ============================================================================

function fmt(n: number): string {
  return n.toLocaleString()
}

function fmtDuration(totalSec: number): string {
  if (totalSec < 60) return `${totalSec.toFixed(0)}s`
  const mins = Math.floor(totalSec / 60)
  const secs = Math.floor(totalSec % 60)
  if (mins < 60) return `${mins}m ${secs}s`
  const hrs = Math.floor(mins / 60)
  const rm = mins % 60
  return `${hrs}h ${rm}m`
}

function fmtMs(ms: number): string {
  if (ms < 1000) return `${ms}ms`
  return `${(ms / 1000).toFixed(2)}s`
}

// ============================================================================
// Stat Card
// ============================================================================

function StatCard({
  label,
  value,
  sub,
  icon: Icon,
}: {
  label: string
  value: string | number
  sub?: string
  icon: React.ComponentType<{ className?: string }>
}) {
  return (
    <div className="border bg-card p-4 flex items-start gap-3">
      <div className="p-2 bg-primary/10 shrink-0">
        <Icon className="w-4 h-4 text-primary" />
      </div>
      <div className="min-w-0">
        <div className="text-2xl font-bold font-mono tabular-nums truncate">
          {typeof value === 'number' ? fmt(value) : value}
        </div>
        <div className="text-xs text-muted-foreground mt-0.5">{label}</div>
        {sub && <div className="text-[10px] text-muted-foreground/70 mt-0.5">{sub}</div>}
      </div>
    </div>
  )
}

// ============================================================================
// Charts
// ============================================================================

const ZIPF_GRADIENT = ['hsl(var(--primary))', 'hsl(var(--primary) / 0.3)']

function ZipfChart({ data }: { data: { rank: number; gloss: string; frequency: number }[] }) {
  const chartData = useMemo(() => data.slice(0, 200), [data])

  return (
    <div className="border bg-card">
      <div className="px-4 py-3 border-b flex items-center justify-between">
        <div>
          <h3 className="text-sm font-semibold">Frequency Distribution (Zipf's Law)</h3>
          <p className="text-xs text-muted-foreground">Log-scale rank vs frequency</p>
        </div>
        <TrendingDown className="w-4 h-4 text-muted-foreground" />
      </div>
      <div className="p-4 h-[300px]">
        <ResponsiveContainer width="100%" height="100%">
          <AreaChart data={chartData} margin={{ top: 5, right: 20, bottom: 5, left: 0 }}>
            <defs>
              <linearGradient id="zipfGradient" x1="0" y1="0" x2="0" y2="1">
                <stop offset="5%" stopColor={ZIPF_GRADIENT[0]} stopOpacity={0.8} />
                <stop offset="95%" stopColor={ZIPF_GRADIENT[1]} stopOpacity={0.1} />
              </linearGradient>
            </defs>
            <CartesianGrid strokeDasharray="3 3" className="opacity-30" />
            <XAxis
              dataKey="rank"
              tick={{ fontSize: 10 }}
              label={{ value: 'Rank', position: 'insideBottom', offset: -2, fontSize: 11 }}
            />
            <YAxis
              tick={{ fontSize: 10 }}
              label={{ value: 'Frequency', angle: -90, position: 'insideLeft', fontSize: 11 }}
              scale="log"
              domain={['auto', 'auto']}
              allowDataOverflow
            />
            <RechartsTooltip
              contentStyle={{ fontSize: 12, background: 'hsl(var(--card))', border: '1px solid hsl(var(--border))' }}
              formatter={(value: number, _name: string, props: { payload?: { gloss?: string } }) => [
                `${value.toLocaleString()} (${props.payload?.gloss ?? ''})`,
                'Frequency',
              ]}
            />
            <Area
              type="monotone"
              dataKey="frequency"
              stroke="hsl(var(--primary))"
              fill="url(#zipfGradient)"
              strokeWidth={2}
            />
          </AreaChart>
        </ResponsiveContainer>
      </div>
    </div>
  )
}

function DurationHistogramChart({ data }: { data: { bin_start: number; bin_end: number; count: number }[] }) {
  return (
    <div className="border bg-card">
      <div className="px-4 py-3 border-b">
        <h3 className="text-sm font-semibold">Sign Duration Distribution</h3>
        <p className="text-xs text-muted-foreground">Milliseconds per sign</p>
      </div>
      <div className="p-4 h-[300px]">
        <ResponsiveContainer width="100%" height="100%">
          <BarChart data={data} margin={{ top: 5, right: 20, bottom: 5, left: 0 }}>
            <CartesianGrid strokeDasharray="3 3" className="opacity-30" />
            <XAxis
              dataKey="bin_start"
              tick={{ fontSize: 10 }}
              tickFormatter={(v) => `${v}ms`}
            />
            <YAxis tick={{ fontSize: 10 }} />
            <RechartsTooltip
              contentStyle={{ fontSize: 12, background: 'hsl(var(--card))', border: '1px solid hsl(var(--border))' }}
              labelFormatter={(v) => `${v}ms - ${v + (data[1]?.bin_start - data[0]?.bin_start || 100)}ms`}
              formatter={(value: number) => [value.toLocaleString(), 'Count']}
            />
            <Bar dataKey="count" fill="hsl(var(--primary))" radius={[2, 2, 0, 0]}>
              {data.map((_, i) => (
                <Cell
                  key={i}
                  fill={`hsl(var(--primary) / ${0.4 + (i / data.length) * 0.6})`}
                />
              ))}
            </Bar>
          </BarChart>
        </ResponsiveContainer>
      </div>
    </div>
  )
}

function TopGlossesChart({ data }: { data: { gloss: string; frequency: number }[] }) {
  const top20 = useMemo(() => data.slice(0, 20), [data])

  return (
    <div className="border bg-card">
      <div className="px-4 py-3 border-b">
        <h3 className="text-sm font-semibold">Top 20 Glosses</h3>
        <p className="text-xs text-muted-foreground">Most frequent signs in corpus</p>
      </div>
      <div className="p-4 h-[400px]">
        <ResponsiveContainer width="100%" height="100%">
          <BarChart data={top20} layout="vertical" margin={{ top: 5, right: 20, bottom: 5, left: 80 }}>
            <CartesianGrid strokeDasharray="3 3" className="opacity-30" />
            <XAxis type="number" tick={{ fontSize: 10 }} />
            <YAxis
              type="category"
              dataKey="gloss"
              tick={{ fontSize: 10, fontFamily: 'monospace' }}
              width={75}
            />
            <RechartsTooltip
              contentStyle={{ fontSize: 12, background: 'hsl(var(--card))', border: '1px solid hsl(var(--border))' }}
              formatter={(value: number) => [value.toLocaleString(), 'Frequency']}
            />
            <Bar dataKey="frequency" fill="hsl(var(--primary))" radius={[0, 4, 4, 0]}>
              {top20.map((_, i) => (
                <Cell key={i} fill={`hsl(${200 + i * 6}, 70%, ${50 + i}%)`} />
              ))}
            </Bar>
          </BarChart>
        </ResponsiveContainer>
      </div>
    </div>
  )
}

function SignerBreakdownChart({ data }: { data: { signer: string; tokens: number }[] }) {
  if (!data.length) return null
  const COLORS = [
    'hsl(200,70%,50%)', 'hsl(220,70%,55%)', 'hsl(250,65%,55%)',
    'hsl(280,60%,55%)', 'hsl(310,55%,55%)', 'hsl(340,60%,55%)',
    'hsl(10,70%,55%)', 'hsl(30,80%,50%)', 'hsl(50,80%,45%)',
    'hsl(170,60%,45%)',
  ]

  return (
    <div className="border bg-card">
      <div className="px-4 py-3 border-b">
        <h3 className="text-sm font-semibold">Signer Contribution</h3>
        <p className="text-xs text-muted-foreground">Token count by signer (top 10)</p>
      </div>
      <div className="p-4 flex items-center gap-4">
        <div className="w-[180px] h-[180px] shrink-0">
          <ResponsiveContainer width="100%" height="100%">
            <PieChart>
              <Pie
                data={data}
                dataKey="tokens"
                nameKey="signer"
                cx="50%"
                cy="50%"
                outerRadius={80}
                innerRadius={40}
                strokeWidth={1}
                stroke="hsl(var(--background))"
              >
                {data.map((_, i) => (
                  <Cell key={i} fill={COLORS[i % COLORS.length]} />
                ))}
              </Pie>
              <RechartsTooltip
                contentStyle={{ fontSize: 11, background: 'hsl(var(--card))', border: '1px solid hsl(var(--border))' }}
                formatter={(value: number) => [fmt(value), 'Tokens']}
              />
            </PieChart>
          </ResponsiveContainer>
        </div>
        <div className="flex-1 space-y-1.5 overflow-hidden">
          {data.map((s, i) => (
            <div key={s.signer} className="flex items-center gap-2 text-xs">
              <div
                className="w-2.5 h-2.5 rounded-full shrink-0"
                style={{ background: COLORS[i % COLORS.length] }}
              />
              <span className="font-mono truncate flex-1">{s.signer}</span>
              <span className="font-mono text-muted-foreground tabular-nums">{fmt(s.tokens)}</span>
            </div>
          ))}
        </div>
      </div>
    </div>
  )
}

// ============================================================================
// Vocabulary Health Panel
// ============================================================================

function VocabHealthPanel({
  vocabSize,
  totalTokens,
  hapax,
  disLeg,
  ttr,
}: {
  vocabSize: number
  totalTokens: number
  hapax: number
  disLeg: number
  ttr: number
}) {
  const hapaxPct = vocabSize > 0 ? (hapax / vocabSize) * 100 : 0
  const disPct = vocabSize > 0 ? (disLeg / vocabSize) * 100 : 0
  const coveredPct = vocabSize > 0 ? ((vocabSize - hapax) / vocabSize) * 100 : 0

  return (
    <div className="border bg-card">
      <div className="px-4 py-3 border-b">
        <h3 className="text-sm font-semibold">Vocabulary Health</h3>
        <p className="text-xs text-muted-foreground">Lexical coverage indicators</p>
      </div>
      <div className="p-4 space-y-3">
        {/* TTR bar */}
        <div>
          <div className="flex justify-between text-xs mb-1">
            <span className="text-muted-foreground">Type-Token Ratio</span>
            <span className="font-mono font-medium">{(ttr * 100).toFixed(1)}%</span>
          </div>
          <div className="h-2 bg-muted rounded-full overflow-hidden">
            <div
              className="h-full bg-primary rounded-full transition-all"
              style={{ width: `${Math.min(ttr * 100, 100)}%` }}
            />
          </div>
          <p className="text-[10px] text-muted-foreground/70 mt-0.5">
            {fmt(vocabSize)} types / {fmt(totalTokens)} tokens
          </p>
        </div>

        {/* Hapax bar */}
        <div>
          <div className="flex justify-between text-xs mb-1">
            <span className="text-muted-foreground">Hapax Legomena</span>
            <span className="font-mono font-medium">{fmt(hapax)} ({hapaxPct.toFixed(1)}%)</span>
          </div>
          <div className="h-2 bg-muted rounded-full overflow-hidden">
            <div
              className="h-full bg-yellow-500 rounded-full transition-all"
              style={{ width: `${hapaxPct}%` }}
            />
          </div>
          <p className="text-[10px] text-muted-foreground/70 mt-0.5">
            Signs appearing exactly once
          </p>
        </div>

        {/* Dis legomena bar */}
        <div>
          <div className="flex justify-between text-xs mb-1">
            <span className="text-muted-foreground">Dis Legomena</span>
            <span className="font-mono font-medium">{fmt(disLeg)} ({disPct.toFixed(1)}%)</span>
          </div>
          <div className="h-2 bg-muted rounded-full overflow-hidden">
            <div
              className="h-full bg-orange-500 rounded-full transition-all"
              style={{ width: `${disPct}%` }}
            />
          </div>
          <p className="text-[10px] text-muted-foreground/70 mt-0.5">
            Signs appearing exactly twice
          </p>
        </div>

        {/* Well-attested coverage */}
        <div>
          <div className="flex justify-between text-xs mb-1">
            <span className="text-muted-foreground">Well-Attested Coverage</span>
            <span className="font-mono font-medium">{coveredPct.toFixed(1)}%</span>
          </div>
          <div className="h-2 bg-muted rounded-full overflow-hidden">
            <div
              className="h-full bg-green-500 rounded-full transition-all"
              style={{ width: `${coveredPct}%` }}
            />
          </div>
          <p className="text-[10px] text-muted-foreground/70 mt-0.5">
            Types with frequency &ge; 2
          </p>
        </div>
      </div>
    </div>
  )
}

// ============================================================================
// Main Component
// ============================================================================

export function DashboardPage() {
  const workspace = useActiveWorkspaceName()
  const [source, setSource] = useState<'all' | 'human' | 'model'>('all')
  const srcParam = source === 'all' ? undefined : source
  const { data: stats, isLoading: statsLoading } = useDashboardStats(workspace ?? undefined, srcParam)
  const { data: freqDist, isLoading: freqLoading } = useFrequencyDistribution(500, workspace ?? undefined, srcParam)
  const { data: durHist } = useDurationHistogram(30, 3000, workspace ?? undefined, srcParam)
  const { data: topGlosses } = useCorpusGlosses(20, workspace ?? undefined)

  if (!workspace) {
    return (
      <div className="h-full flex items-center justify-center">
        <div className="text-center text-muted-foreground">
          <Database className="w-12 h-12 mx-auto mb-4 opacity-50" />
          <p className="font-medium">No Active Workspace</p>
          <p className="text-sm mt-1">Create or switch to a workspace to see the dashboard</p>
        </div>
      </div>
    )
  }

  if (statsLoading || freqLoading) {
    return (
      <div className="h-full overflow-auto">
        <div className="p-6 space-y-6 max-w-[1400px] mx-auto">
          <div className="flex items-center gap-3">
            <BarChart3 className="w-6 h-6 text-primary" />
            <div>
              <h1 className="text-xl font-bold">Corpus Dashboard</h1>
              <p className="text-sm text-muted-foreground font-mono">{workspace}</p>
            </div>
          </div>
          <SkeletonStatGrid cards={5} />
          <SkeletonStatGrid cards={5} />
          <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
            <SkeletonChart title="placeholder" height="h-[200px]" />
            <SkeletonChart title="placeholder" height="h-[200px]" />
          </div>
          <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
            <SkeletonChart title="placeholder" />
            <SkeletonChart title="placeholder" />
          </div>
        </div>
      </div>
    )
  }

  return (
    <div className="h-full overflow-auto">
      <div className="p-6 space-y-6 max-w-[1400px] mx-auto">
        {/* Header */}
        <div className="flex items-center justify-between">
          <div className="flex items-center gap-3">
            <BarChart3 className="w-6 h-6 text-primary" />
            <div>
              <h1 className="text-xl font-bold">Corpus Dashboard</h1>
              <p className="text-sm text-muted-foreground font-mono">{workspace}</p>
            </div>
          </div>
          <SourceFilter value={source} onChange={setSource} />
        </div>

        {/* Primary Stat Cards - 5 columns */}
        {stats && (
          <div className="grid grid-cols-2 md:grid-cols-3 lg:grid-cols-5 gap-3">
            <StatCard label="Total Signs" value={stats.total_tokens} icon={Hash} />
            <StatCard label="Unique Glosses" value={stats.vocabulary_size} icon={BookOpen} />
            <StatCard label="Files" value={stats.total_files} icon={FileText} />
            <StatCard label="Signers" value={stats.signer_count} icon={Users} />
            <StatCard
              label="Corpus Duration"
              value={fmtDuration(stats.total_duration_sec)}
              icon={Clock}
            />
          </div>
        )}

        {/* Secondary Stat Cards - 5 columns */}
        {stats && (
          <div className="grid grid-cols-2 md:grid-cols-3 lg:grid-cols-5 gap-3">
            <StatCard
              label="Avg Signs / File"
              value={stats.avg_signs_per_file.toFixed(1)}
              icon={Activity}
            />
            <StatCard
              label="Mean Duration"
              value={fmtMs(stats.avg_duration_ms)}
              icon={Timer}
            />
            <StatCard
              label="Median Duration"
              value={fmtMs(stats.median_duration_ms)}
              icon={Timer}
            />
            <StatCard
              label="Tier Types"
              value={stats.unique_tier_names}
              sub="Distinct tier names across all files"
              icon={Layers}
            />
            <StatCard
              label="Type-Token Ratio"
              value={`${(stats.ttr * 100).toFixed(1)}%`}
              icon={BarChart3}
            />
          </div>
        )}

        {/* Middle row: Vocab Health + Signer Breakdown */}
        {stats && (
          <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
            <VocabHealthPanel
              vocabSize={stats.vocabulary_size}
              totalTokens={stats.total_tokens}
              hapax={stats.hapax_count}
              disLeg={stats.dis_legomena_count}
              ttr={stats.ttr}
            />
            <SignerBreakdownChart data={stats.top_signers} />
          </div>
        )}

        {/* Charts Row: Zipf + Duration */}
        <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
          {freqDist && <ZipfChart data={freqDist} />}
          {durHist && <DurationHistogramChart data={durHist} />}
        </div>

        {/* Top Glosses */}
        {topGlosses && <TopGlossesChart data={topGlosses} />}
      </div>
    </div>
  )
}

export default DashboardPage
