import { useState } from 'react'
import { Play, FileText, User, ChevronDown, ChevronRight } from 'lucide-react'
import { formatTime } from '@/lib/utils'
import { GlossVideoPopup } from '@/components/explore/GlossVideoPopup'
import type { ChatToolCall } from '@/api'
import type { GlossOccurrence } from '@/types'

// ============================================================================
// Main dispatcher
// ============================================================================

export function ToolResultRenderer({ toolCall }: { toolCall: ChatToolCall }) {
  const { name, result_data } = toolCall
  if (result_data == null) return null

  switch (name) {
    case 'get_gloss_occurrences':
    case 'search_glosses':
      return <OccurrenceList data={result_data} />

    case 'get_top_glosses':
    case 'get_frequency_distribution':
      return <FrequencyList data={result_data} />

    case 'get_corpus_summary':
    case 'get_dashboard_stats':
    case 'get_corpus_status':
      return <StatsCard data={result_data} />

    case 'get_gloss_duration_stats':
      return <DurationStats data={result_data} isSingle />

    case 'get_all_duration_stats':
      return <DurationStats data={result_data} />

    case 'compare_signer_durations':
    case 'get_per_signer_fluency':
      return <SignerTable data={result_data} />

    case 'get_concordance':
      return <ConcordanceView data={result_data} />

    case 'get_ngrams':
      return <NgramList data={result_data} />

    case 'get_cooccurrence':
      return <CooccurrenceList data={result_data} />

    case 'get_lexical_richness':
    case 'get_per_signer_richness':
      return <RichnessCard data={result_data} />

    case 'get_transitions':
      return <TransitionSummary data={result_data} />

    case 'get_fluency_stats':
      return <FluencyCard data={result_data} />

    case 'get_minimal_pairs':
      return <MinimalPairsList data={result_data} />

    case 'get_vocabulary_stats':
      return <VocabCard data={result_data} />

    case 'get_duration_histogram':
      return <HistogramView data={result_data} />

    case 'get_file_list':
      return <FileListView data={result_data} />

    case 'run_sql_query':
      return <SqlQueryResult data={result_data} />

    case 'compare_cross_workspace':
      // Handled by CompareView in ChatPage
      return null

    default:
      return <RawJSON data={result_data} />
  }
}

// ============================================================================
// Sub-renderers
// ============================================================================

function OccurrenceList({ data }: { data: unknown }) {
  const items = Array.isArray(data) ? (data as Record<string, unknown>[]) : []
  const [popupGloss, setPopupGloss] = useState<string | null>(null)
  const [popupOcc, setPopupOcc] = useState<GlossOccurrence | undefined>()

  if (items.length === 0) return <EmptyResult />

  const handleClick = (item: Record<string, unknown>) => {
    setPopupOcc({
      label: String(item.label ?? ''),
      start_ms: Number(item.start_ms ?? 0),
      end_ms: Number(item.end_ms ?? 0),
      duration_ms: Number(item.duration_ms ?? 0),
      annotation_id: String(item.annotation_id ?? ''),
      confidence: item.confidence as number | null,
      source: String(item.source ?? ''),
      tier: String(item.tier ?? ''),
      participant: String(item.participant ?? ''),
      file_path: String(item.file_path ?? ''),
      file_name: String(item.file_name ?? ''),
      file_stem: String(item.file_stem ?? ''),
    })
    setPopupGloss(String(item.label ?? ''))
  }

  return (
    <div className="mt-2 border rounded-sm overflow-hidden">
      <div className="max-h-48 overflow-auto divide-y">
        {items.slice(0, 20).map((item, i) => (
          <button
            key={i}
            onClick={() => handleClick(item)}
            className="w-full text-left px-2.5 py-1.5 text-xs hover:bg-muted/50 transition-colors flex items-center gap-2"
          >
            <Play className="w-3 h-3 flex-shrink-0 text-muted-foreground" />
            <span className="font-mono text-muted-foreground w-20 flex-shrink-0">
              {formatTime(Number(item.start_ms ?? 0) / 1000)} - {formatTime(Number(item.end_ms ?? 0) / 1000)}
            </span>
            <span className="font-mono w-12 flex-shrink-0">{Number(item.duration_ms ?? 0)}ms</span>
            {item.participant ? (
              <span className="flex items-center gap-1 text-muted-foreground flex-shrink-0">
                <User className="w-3 h-3" />
                {String(item.participant)}
              </span>
            ) : null}
            <span className="text-muted-foreground truncate ml-auto">{String(item.file_name ?? '')}</span>
          </button>
        ))}
      </div>
      {items.length > 20 && (
        <div className="px-2.5 py-1 bg-muted/30 text-[10px] text-muted-foreground text-center">
          Showing 20 of {items.length}
        </div>
      )}
      {popupGloss && (
        <GlossVideoPopup
          open={!!popupGloss}
          onOpenChange={(open) => { if (!open) setPopupGloss(null) }}
          gloss={popupGloss}
          initialOccurrence={popupOcc}
        />
      )}
    </div>
  )
}

function FrequencyList({ data }: { data: unknown }) {
  const items = Array.isArray(data) ? (data as Record<string, unknown>[]) : []
  if (items.length === 0) return <EmptyResult />

  const maxFreq = Math.max(...items.map((i) => Number(i.frequency ?? i.freq ?? 0)))

  return (
    <div className="mt-2 border rounded-sm overflow-hidden">
      <div className="max-h-56 overflow-auto divide-y">
        {items.slice(0, 30).map((item, i) => {
          const freq = Number(item.frequency ?? item.freq ?? 0)
          const pct = maxFreq > 0 ? (freq / maxFreq) * 100 : 0
          return (
            <div key={i} className="flex items-center gap-2 px-2.5 py-1 text-xs">
              <span className="w-6 text-muted-foreground text-right font-mono">{String(item.rank ?? i + 1)}</span>
              <span className="font-mono font-medium w-28 truncate">{String(item.gloss ?? item.label ?? '')}</span>
              <div className="flex-1 h-3 bg-muted relative rounded-sm overflow-hidden">
                <div className="h-full bg-primary/60 transition-all" style={{ width: `${pct}%` }} />
              </div>
              <span className="w-12 text-right font-mono text-muted-foreground">{freq}</span>
            </div>
          )
        })}
      </div>
      {items.length > 30 && (
        <div className="px-2.5 py-1 bg-muted/30 text-[10px] text-muted-foreground text-center">
          Showing 30 of {items.length}
        </div>
      )}
    </div>
  )
}

function StatsCard({ data }: { data: unknown }) {
  const obj = (typeof data === 'object' && data !== null) ? data as Record<string, unknown> : {}
  const entries = Object.entries(obj).filter(([, v]) => typeof v !== 'object')

  return (
    <div className="mt-2 grid grid-cols-2 gap-1">
      {entries.map(([key, value]) => (
        <div key={key} className="flex items-center gap-2 px-2 py-1 bg-muted/30 rounded-sm text-xs">
          <span className="text-muted-foreground">{formatKey(key)}</span>
          <span className="ml-auto font-mono font-medium">{formatValue(value)}</span>
        </div>
      ))}
    </div>
  )
}

function DurationStats({ data, isSingle }: { data: unknown; isSingle?: boolean }) {
  if (isSingle) {
    const obj = data as Record<string, unknown>
    return (
      <div className="mt-2 grid grid-cols-3 gap-1">
        {['count', 'mean_ms', 'std_ms', 'min_ms', 'max_ms', 'median_ms'].map((k) => (
          <div key={k} className="px-2 py-1 bg-muted/30 rounded-sm text-xs text-center">
            <div className="text-muted-foreground">{formatKey(k)}</div>
            <div className="font-mono font-medium">{formatValue(obj[k])}</div>
          </div>
        ))}
      </div>
    )
  }

  const items = Array.isArray(data) ? (data as Record<string, unknown>[]) : []
  if (items.length === 0) return <EmptyResult />

  return (
    <div className="mt-2 border rounded-sm overflow-auto">
      <table className="w-full text-xs">
        <thead className="bg-muted/50">
          <tr>
            <th className="text-left px-2 py-1 font-medium">Gloss</th>
            <th className="text-right px-2 py-1 font-medium">N</th>
            <th className="text-right px-2 py-1 font-medium">Mean</th>
            <th className="text-right px-2 py-1 font-medium">Std</th>
            <th className="text-right px-2 py-1 font-medium">Med</th>
            <th className="text-right px-2 py-1 font-medium">Min</th>
            <th className="text-right px-2 py-1 font-medium">Max</th>
          </tr>
        </thead>
        <tbody>
          {items.slice(0, 20).map((item, i) => (
            <tr key={i} className="border-t">
              <td className="px-2 py-1 font-mono">{String(item.gloss ?? '')}</td>
              <td className="px-2 py-1 text-right font-mono">{String(item.count ?? '')}</td>
              <td className="px-2 py-1 text-right font-mono">{String(item.mean_ms ?? '')}</td>
              <td className="px-2 py-1 text-right font-mono text-muted-foreground">{String(item.std_ms ?? '')}</td>
              <td className="px-2 py-1 text-right font-mono">{String(item.median_ms ?? '')}</td>
              <td className="px-2 py-1 text-right font-mono text-muted-foreground">{String(item.min_ms ?? '')}</td>
              <td className="px-2 py-1 text-right font-mono text-muted-foreground">{String(item.max_ms ?? '')}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  )
}

function SignerTable({ data }: { data: unknown }) {
  const items = Array.isArray(data) ? (data as Record<string, unknown>[]) : []
  if (items.length === 0) return <EmptyResult />

  const keys = Object.keys(items[0]).filter((k) => typeof items[0][k] !== 'object')

  return (
    <div className="mt-2 border rounded-sm overflow-auto">
      <table className="w-full text-xs">
        <thead className="bg-muted/50">
          <tr>
            {keys.map((k) => (
              <th key={k} className="px-2 py-1 font-medium text-left">{formatKey(k)}</th>
            ))}
          </tr>
        </thead>
        <tbody>
          {items.slice(0, 20).map((item, i) => (
            <tr key={i} className="border-t">
              {keys.map((k) => (
                <td key={k} className="px-2 py-1 font-mono">{formatValue(item[k])}</td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  )
}

function ConcordanceView({ data }: { data: unknown }) {
  const items = Array.isArray(data) ? (data as Record<string, unknown>[]) : []
  if (items.length === 0) return <EmptyResult />

  return (
    <div className="mt-2 border rounded-sm overflow-hidden">
      <div className="max-h-56 overflow-auto divide-y">
        {items.slice(0, 20).map((item, i) => {
          const left = Array.isArray(item.left) ? (item.left as string[]) : []
          const right = Array.isArray(item.right) ? (item.right as string[]) : []
          return (
            <div key={i} className="flex items-center px-2.5 py-1.5 text-xs gap-1">
              <span className="flex-1 text-right text-muted-foreground font-mono truncate">
                {left.join(' ')}
              </span>
              <span className="px-1.5 py-0.5 bg-primary text-primary-foreground font-mono font-bold whitespace-nowrap">
                {String(item.target ?? '')}
              </span>
              <span className="flex-1 text-left text-muted-foreground font-mono truncate">
                {right.join(' ')}
              </span>
              <span className="text-[10px] text-muted-foreground/60 w-20 truncate text-right">
                {String(item.file_name ?? '')}
              </span>
            </div>
          )
        })}
      </div>
    </div>
  )
}

function NgramList({ data }: { data: unknown }) {
  const items = Array.isArray(data) ? (data as Record<string, unknown>[]) : []
  if (items.length === 0) return <EmptyResult />

  const maxFreq = Math.max(...items.map((i) => Number(i.frequency ?? 0)))

  return (
    <div className="mt-2 border rounded-sm overflow-hidden">
      <div className="max-h-56 overflow-auto divide-y">
        {items.slice(0, 20).map((item, i) => {
          const freq = Number(item.frequency ?? 0)
          const ngram = Array.isArray(item.ngram) ? (item.ngram as string[]).join(' ') : String(item.ngram ?? '')
          const pct = maxFreq > 0 ? (freq / maxFreq) * 100 : 0
          return (
            <div key={i} className="flex items-center gap-2 px-2.5 py-1 text-xs">
              <span className="font-mono font-medium w-40 truncate">{ngram}</span>
              <div className="flex-1 h-3 bg-muted relative rounded-sm overflow-hidden">
                <div className="h-full bg-primary/60" style={{ width: `${pct}%` }} />
              </div>
              <span className="w-10 text-right font-mono text-muted-foreground">{freq}</span>
            </div>
          )
        })}
      </div>
    </div>
  )
}

function CooccurrenceList({ data }: { data: unknown }) {
  const items = Array.isArray(data) ? (data as Record<string, unknown>[]) : []
  if (items.length === 0) return <EmptyResult />

  const maxCount = Math.max(...items.map((i) => Number(i.count ?? 0)))

  return (
    <div className="mt-2 border rounded-sm overflow-hidden">
      <div className="max-h-48 overflow-auto divide-y">
        {items.slice(0, 20).map((item, i) => {
          const count = Number(item.count ?? 0)
          const pct = maxCount > 0 ? (count / maxCount) * 100 : 0
          return (
            <div key={i} className="flex items-center gap-2 px-2.5 py-1 text-xs">
              <span className="font-mono font-medium w-28 truncate">{String(item.label ?? '')}</span>
              <div className="flex-1 h-3 bg-muted relative rounded-sm overflow-hidden">
                <div className="h-full bg-primary/60" style={{ width: `${pct}%` }} />
              </div>
              <span className="w-10 text-right font-mono text-muted-foreground">{count}</span>
            </div>
          )
        })}
      </div>
    </div>
  )
}

function RichnessCard({ data }: { data: unknown }) {
  if (Array.isArray(data)) {
    // per_signer_richness returns a list
    return <SignerTable data={data} />
  }
  const obj = data as Record<string, unknown>
  const metricsOrder = [
    'total_tokens', 'vocabulary_size', 'ttr', 'mattr',
    'hapax_count', 'hapax_pct', 'dis_legomena_count', 'dis_legomena_pct',
    'yules_k', 'simpsons_d', 'brunets_w', 'honores_r',
  ]
  const entries = metricsOrder
    .filter((k) => k in obj)
    .map((k) => [k, obj[k]] as [string, unknown])

  return (
    <div className="mt-2 grid grid-cols-2 gap-1">
      {entries.map(([key, value]) => (
        <div key={key} className="flex items-center gap-2 px-2 py-1 bg-muted/30 rounded-sm text-xs">
          <span className="text-muted-foreground">{formatKey(key)}</span>
          <span className="ml-auto font-mono font-medium">{formatValue(value)}</span>
        </div>
      ))}
    </div>
  )
}

function TransitionSummary({ data }: { data: unknown }) {
  const obj = (typeof data === 'object' && data !== null) ? data as Record<string, unknown> : {}
  const scores = Array.isArray(obj.entropy_scores) ? (obj.entropy_scores as Record<string, unknown>[]) : []

  if (scores.length === 0) return <EmptyResult />

  // Show top 10 most and least predictable
  const sorted = [...scores].sort((a, b) => Number(b.predictability ?? 0) - Number(a.predictability ?? 0))

  return (
    <div className="mt-2 border rounded-sm overflow-auto">
      <table className="w-full text-xs">
        <thead className="bg-muted/50">
          <tr>
            <th className="text-left px-2 py-1 font-medium">Sign</th>
            <th className="text-right px-2 py-1 font-medium">Entropy</th>
            <th className="text-right px-2 py-1 font-medium">Predictability</th>
          </tr>
        </thead>
        <tbody>
          {sorted.slice(0, 15).map((item, i) => (
            <tr key={i} className="border-t">
              <td className="px-2 py-1 font-mono">{String(item.sign ?? '')}</td>
              <td className="px-2 py-1 text-right font-mono">{formatValue(item.entropy)}</td>
              <td className="px-2 py-1 text-right font-mono">{formatValue(item.predictability)}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  )
}

function FluencyCard({ data }: { data: unknown }) {
  const obj = (typeof data === 'object' && data !== null) ? data as Record<string, unknown> : {}
  const fileStats = Array.isArray(obj.file_stats) ? (obj.file_stats as Record<string, unknown>[]) : []

  return (
    <div className="mt-2 space-y-2">
      {/* Global stats */}
      <div className="grid grid-cols-2 gap-1">
        {['global_avg_pause_ms', 'global_median_pause_ms'].map((k) =>
          k in obj ? (
            <div key={k} className="flex items-center gap-2 px-2 py-1 bg-muted/30 rounded-sm text-xs">
              <span className="text-muted-foreground">{formatKey(k)}</span>
              <span className="ml-auto font-mono font-medium">{formatValue(obj[k])}</span>
            </div>
          ) : null
        )}
      </div>
      {/* Per-file table */}
      {fileStats.length > 0 && (
        <div className="border rounded-sm overflow-auto">
          <table className="w-full text-xs">
            <thead className="bg-muted/50">
              <tr>
                <th className="text-left px-2 py-1 font-medium">File</th>
                <th className="text-right px-2 py-1 font-medium">Signs/min</th>
                <th className="text-right px-2 py-1 font-medium">Avg dur (ms)</th>
                <th className="text-right px-2 py-1 font-medium">Avg pause (ms)</th>
              </tr>
            </thead>
            <tbody>
              {fileStats.slice(0, 10).map((item, i) => (
                <tr key={i} className="border-t">
                  <td className="px-2 py-1 font-mono truncate max-w-[120px]">{String(item.file_stem ?? item.file_name ?? '')}</td>
                  <td className="px-2 py-1 text-right font-mono">{formatValue(item.signs_per_min)}</td>
                  <td className="px-2 py-1 text-right font-mono">{formatValue(item.avg_sign_duration_ms)}</td>
                  <td className="px-2 py-1 text-right font-mono text-muted-foreground">{formatValue(item.avg_pause_ms)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </div>
  )
}

function MinimalPairsList({ data }: { data: unknown }) {
  const obj = (typeof data === 'object' && data !== null) ? data as Record<string, unknown> : {}
  const pairs = Array.isArray(obj.pairs) ? (obj.pairs as Record<string, unknown>[]) : []

  if (pairs.length === 0) return <EmptyResult />

  return (
    <div className="mt-2 border rounded-sm overflow-hidden">
      <div className="max-h-48 overflow-auto divide-y">
        {pairs.slice(0, 20).map((pair, i) => (
          <div key={i} className="flex items-center gap-2 px-2.5 py-1.5 text-xs">
            <span className="font-mono font-medium">{String(pair.gloss1 ?? '')}</span>
            <span className="text-muted-foreground">~</span>
            <span className="font-mono font-medium">{String(pair.gloss2 ?? '')}</span>
            <span className="ml-auto text-muted-foreground font-mono">
              {(Number(pair.similarity ?? 0) * 100).toFixed(0)}%
            </span>
          </div>
        ))}
      </div>
    </div>
  )
}

function VocabCard({ data }: { data: unknown }) {
  const obj = (typeof data === 'object' && data !== null) ? data as Record<string, unknown> : {}
  const freqs = (typeof obj.frequencies === 'object' && obj.frequencies !== null)
    ? obj.frequencies as Record<string, number>
    : {}
  const topEntries = Object.entries(freqs)
    .sort((a, b) => b[1] - a[1])
    .slice(0, 15)
  const maxFreq = topEntries.length > 0 ? topEntries[0][1] : 1

  return (
    <div className="mt-2 space-y-2">
      <div className="grid grid-cols-2 gap-1">
        {['vocabulary_size', 'total_tokens'].map((k) =>
          k in obj ? (
            <div key={k} className="flex items-center gap-2 px-2 py-1 bg-muted/30 rounded-sm text-xs">
              <span className="text-muted-foreground">{formatKey(k)}</span>
              <span className="ml-auto font-mono font-medium">{formatValue(obj[k])}</span>
            </div>
          ) : null
        )}
      </div>
      {topEntries.length > 0 && (
        <div className="border rounded-sm overflow-hidden divide-y">
          {topEntries.map(([gloss, freq]) => (
            <div key={gloss} className="flex items-center gap-2 px-2.5 py-1 text-xs">
              <span className="font-mono font-medium w-28 truncate">{gloss}</span>
              <div className="flex-1 h-3 bg-muted relative rounded-sm overflow-hidden">
                <div className="h-full bg-primary/60" style={{ width: `${(freq / maxFreq) * 100}%` }} />
              </div>
              <span className="w-10 text-right font-mono text-muted-foreground">{freq}</span>
            </div>
          ))}
        </div>
      )}
    </div>
  )
}

function HistogramView({ data }: { data: unknown }) {
  const bins = Array.isArray(data) ? (data as Record<string, unknown>[]) : []
  if (bins.length === 0) return <EmptyResult />

  const maxCount = Math.max(...bins.map((b) => Number(b.count ?? 0)))

  return (
    <div className="mt-2 border rounded-sm p-2">
      <div className="flex items-end gap-px h-24">
        {bins.map((bin, i) => {
          const count = Number(bin.count ?? 0)
          const pct = maxCount > 0 ? (count / maxCount) * 100 : 0
          return (
            <div
              key={i}
              className="flex-1 bg-primary/60 hover:bg-primary/80 transition-colors"
              style={{ height: `${pct}%` }}
              title={`${bin.bin_start}-${bin.bin_end}ms: ${count}`}
            />
          )
        })}
      </div>
      <div className="flex justify-between text-[10px] text-muted-foreground mt-1">
        <span>{String(bins[0]?.bin_start ?? 0)}ms</span>
        <span>{String(bins[bins.length - 1]?.bin_end ?? '')}ms</span>
      </div>
    </div>
  )
}

function FileListView({ data }: { data: unknown }) {
  const items = Array.isArray(data) ? (data as Record<string, unknown>[]) : []
  if (items.length === 0) return <EmptyResult />

  return (
    <div className="mt-2 border rounded-sm overflow-hidden">
      <div className="max-h-48 overflow-auto divide-y">
        {items.map((item, i) => (
          <div key={i} className="flex items-center gap-2 px-2.5 py-1.5 text-xs">
            <FileText className="w-3 h-3 text-muted-foreground flex-shrink-0" />
            <span className="font-mono truncate flex-1">{String(item.name ?? item.stem ?? '')}</span>
            <span className="text-muted-foreground font-mono flex-shrink-0">
              {String(item.segment_count ?? 0)} segments
            </span>
          </div>
        ))}
      </div>
    </div>
  )
}

function SqlQueryResult({ data }: { data: unknown }) {
  const obj = (typeof data === 'object' && data !== null) ? data as Record<string, unknown> : {}

  // Error case
  if ('error' in obj && typeof obj.error === 'string') {
    return (
      <div className="mt-2 px-3 py-2 bg-destructive/10 border border-destructive/30 rounded-sm text-xs">
        <span className="text-destructive font-medium">SQL Error:</span>{' '}
        <span className="font-mono">{obj.error}</span>
      </div>
    )
  }

  const rows = Array.isArray(data) ? (data as Record<string, unknown>[]) : []
  if (rows.length === 0) return <EmptyResult />

  // Check if rows look like occurrences (have start_ms + end_ms + file reference)
  const first = rows[0]
  const isOccurrence = (
    'start_ms' in first &&
    'end_ms' in first &&
    ('file_path' in first || 'path' in first)
  )

  if (isOccurrence) {
    // Normalize to the shape OccurrenceList expects
    const normalized = rows.map((row) => ({
      label: String(row.label ?? row.gloss ?? ''),
      start_ms: Number(row.start_ms ?? 0),
      end_ms: Number(row.end_ms ?? 0),
      duration_ms: Number(row.duration_ms ?? (Number(row.end_ms ?? 0) - Number(row.start_ms ?? 0))),
      annotation_id: String(row.annotation_id ?? ''),
      confidence: row.confidence as number | null ?? null,
      source: String(row.source ?? ''),
      tier: String(row.tier ?? row.tier_id ?? ''),
      participant: String(row.participant ?? ''),
      file_path: String(row.file_path ?? row.path ?? ''),
      file_name: String(row.file_name ?? row.name ?? ''),
      file_stem: String(row.file_stem ?? row.stem ?? ''),
    }))
    return <OccurrenceList data={normalized} />
  }

  // Generic table
  const keys = Object.keys(first).filter((k) => !k.startsWith('_'))
  const capped = rows.slice(0, 50)

  return (
    <div className="mt-2 border rounded-sm overflow-auto">
      <table className="w-full text-xs">
        <thead className="bg-muted/50">
          <tr>
            {keys.map((k) => (
              <th key={k} className="px-2 py-1 font-medium text-left">{formatKey(k)}</th>
            ))}
          </tr>
        </thead>
        <tbody>
          {capped.map((row, i) => (
            <tr key={i} className="border-t">
              {keys.map((k) => (
                <td key={k} className="px-2 py-1 font-mono">{formatValue(row[k])}</td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
      {rows.length > 50 && (
        <div className="px-2.5 py-1 bg-muted/30 text-[10px] text-muted-foreground text-center">
          Showing 50 of {rows.length}
        </div>
      )}
    </div>
  )
}

function RawJSON({ data }: { data: unknown }) {
  const [expanded, setExpanded] = useState(false)
  const json = JSON.stringify(data, null, 2)
  const preview = json.length > 200 ? json.slice(0, 200) + '...' : json

  return (
    <div className="mt-2">
      <button
        onClick={() => setExpanded(!expanded)}
        className="flex items-center gap-1 text-[10px] text-muted-foreground hover:text-foreground"
      >
        {expanded ? <ChevronDown className="w-3 h-3" /> : <ChevronRight className="w-3 h-3" />}
        Raw data
      </button>
      {expanded && (
        <pre className="mt-1 p-2 bg-muted/50 text-[10px] font-mono overflow-auto max-h-40 whitespace-pre-wrap break-all">
          {json}
        </pre>
      )}
      {!expanded && (
        <pre className="mt-1 p-2 bg-muted/50 text-[10px] font-mono overflow-hidden max-h-12 whitespace-pre-wrap break-all text-muted-foreground">
          {preview}
        </pre>
      )}
    </div>
  )
}

// ============================================================================
// Helpers
// ============================================================================

function EmptyResult() {
  return (
    <div className="mt-2 px-2.5 py-2 text-xs text-muted-foreground bg-muted/30 rounded-sm">
      No data returned
    </div>
  )
}

function formatKey(key: string): string {
  return key
    .replace(/_/g, ' ')
    .replace(/\b\w/g, (c) => c.toUpperCase())
    .replace(/Ms$/, '(ms)')
    .replace(/Pct$/, '(%)')
}

function formatValue(value: unknown): string {
  if (value == null) return '-'
  if (typeof value === 'number') {
    if (Number.isInteger(value)) return value.toLocaleString()
    return value.toFixed(2)
  }
  return String(value)
}
