import { useState, useMemo } from 'react'
import {
  BarChart3,
  Loader2,
  AlertCircle,
  ChevronDown,
} from 'lucide-react'
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/Card'
import { Tabs, TabsContent, TabsList, TabsTrigger } from '@/components/ui/Tabs'
import { useBatchCompare, useCompareAnnotations } from '@/hooks/useEvaluation'
import { useActiveWorkspaceName } from '@/components/WorkspaceDatasetSelector'
import { cn } from '@/lib/utils'

// ============================================================================
// Types for evaluation API responses
// ============================================================================

interface BatchCompareItem {
  file_stem: string
  human_segments: number
  ai_segments: number
  precision: number
  recall: number
  f1: number
  mean_boundary_error_ms: number
}

interface CompareDetail {
  file_stem: string
  human_segments: Array<{ start_ms: number; end_ms: number; label: string }>
  ai_segments: Array<{ start_ms: number; end_ms: number; label: string }>
  matches: Array<{ human_idx: number; ai_idx: number }>
  precision: number
  recall: number
  f1: number
  mean_start_error_ms: number
  mean_end_error_ms: number
  over_segmentation_ratio: number
}

// ============================================================================
// Helper: F1 color coding
// ============================================================================

function f1Color(f1: number): string {
  if (f1 >= 0.8) return 'text-green-600 dark:text-green-400'
  if (f1 >= 0.5) return 'text-yellow-600 dark:text-yellow-500'
  return 'text-red-600 dark:text-red-400'
}

function f1Bg(f1: number): string {
  if (f1 >= 0.8) return 'bg-green-500/10'
  if (f1 >= 0.5) return 'bg-yellow-500/10'
  return 'bg-red-500/10'
}

// ============================================================================
// Metric display helper
// ============================================================================

function MetricBox({
  label,
  value,
  unit,
  colorClass,
}: {
  label: string
  value: string | number
  unit?: string
  colorClass?: string
}) {
  return (
    <div className="p-3 bg-muted/50 border border-border">
      <div className="text-xs text-muted-foreground mb-1">{label}</div>
      <div className={cn('text-lg font-mono font-semibold', colorClass)}>
        {value}
        {unit && <span className="text-xs text-muted-foreground ml-1">{unit}</span>}
      </div>
    </div>
  )
}

// ============================================================================
// Overview Tab -- Batch comparison table
// ============================================================================

function OverviewTab({
  toleranceMs,
  onSelectFile,
}: {
  toleranceMs: number
  onSelectFile: (stem: string) => void
}) {
  const { data, isLoading, isError, error } = useBatchCompare(toleranceMs)

  if (isLoading) {
    return (
      <div className="flex items-center justify-center py-16">
        <Loader2 className="w-6 h-6 animate-spin text-muted-foreground" />
        <span className="ml-3 text-muted-foreground">Comparing annotations...</span>
      </div>
    )
  }

  if (isError) {
    return (
      <div className="flex items-center justify-center py-16 text-muted-foreground">
        <AlertCircle className="w-5 h-5 mr-2 text-destructive" />
        <span>{(error as Error)?.message || 'Failed to load comparison data'}</span>
      </div>
    )
  }

  const items = (data ?? []) as BatchCompareItem[]

  if (items.length === 0) {
    return (
      <div className="flex flex-col items-center justify-center py-16 text-muted-foreground">
        <BarChart3 className="w-10 h-10 mb-3 opacity-40" />
        <p className="text-sm">No paired human/AI annotations found.</p>
        <p className="text-xs mt-1">
          Process videos first, then re-ingest the workspace so both human and AI ELAN tiers are available.
        </p>
      </div>
    )
  }

  // Summary stats
  const avgF1 = items.reduce((s, i) => s + i.f1, 0) / items.length
  const avgPrecision = items.reduce((s, i) => s + i.precision, 0) / items.length
  const avgRecall = items.reduce((s, i) => s + i.recall, 0) / items.length

  return (
    <div className="space-y-4">
      {/* Summary row */}
      <div className="grid grid-cols-3 gap-3">
        <MetricBox
          label="Avg Precision"
          value={(avgPrecision * 100).toFixed(1)}
          unit="%"
        />
        <MetricBox
          label="Avg Recall"
          value={(avgRecall * 100).toFixed(1)}
          unit="%"
        />
        <MetricBox
          label="Avg F1"
          value={(avgF1 * 100).toFixed(1)}
          unit="%"
          colorClass={f1Color(avgF1)}
        />
      </div>

      {/* Table */}
      <div className="border border-border overflow-auto max-h-[500px]">
        <table className="w-full text-sm">
          <thead className="sticky top-0 bg-card border-b border-border z-10">
            <tr>
              <th className="text-left px-3 py-2 font-medium text-muted-foreground">Video</th>
              <th className="text-right px-3 py-2 font-medium text-muted-foreground">Human</th>
              <th className="text-right px-3 py-2 font-medium text-muted-foreground">AI</th>
              <th className="text-right px-3 py-2 font-medium text-muted-foreground">Precision</th>
              <th className="text-right px-3 py-2 font-medium text-muted-foreground">Recall</th>
              <th className="text-right px-3 py-2 font-medium text-muted-foreground">F1</th>
              <th className="text-right px-3 py-2 font-medium text-muted-foreground">Boundary Err</th>
            </tr>
          </thead>
          <tbody>
            {items.map((item) => (
              <tr
                key={item.file_stem}
                onClick={() => onSelectFile(item.file_stem)}
                className="border-b border-border last:border-0 hover:bg-muted/50 cursor-pointer transition-colors"
              >
                <td className="px-3 py-2 font-mono truncate max-w-[200px]">{item.file_stem}</td>
                <td className="px-3 py-2 text-right font-mono">{item.human_segments}</td>
                <td className="px-3 py-2 text-right font-mono">{item.ai_segments}</td>
                <td className="px-3 py-2 text-right font-mono">
                  {(item.precision * 100).toFixed(1)}%
                </td>
                <td className="px-3 py-2 text-right font-mono">
                  {(item.recall * 100).toFixed(1)}%
                </td>
                <td className={cn('px-3 py-2 text-right font-mono font-semibold', f1Color(item.f1))}>
                  <span className={cn('px-1.5 py-0.5', f1Bg(item.f1))}>
                    {(item.f1 * 100).toFixed(1)}%
                  </span>
                </td>
                <td className="px-3 py-2 text-right font-mono">
                  {item.mean_boundary_error_ms.toFixed(0)}ms
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  )
}

// ============================================================================
// Detail Tab -- Single video comparison with timeline bars
// ============================================================================

function DetailTab({
  fileStem,
  toleranceMs,
  allStems,
  onChangeFile,
}: {
  fileStem: string | null
  toleranceMs: number
  allStems: string[]
  onChangeFile: (stem: string) => void
}) {
  const { data, isLoading, isError, error } = useCompareAnnotations(fileStem, toleranceMs)

  if (!fileStem) {
    return (
      <div className="flex flex-col items-center justify-center py-16 text-muted-foreground">
        <BarChart3 className="w-10 h-10 mb-3 opacity-40" />
        <p className="text-sm">Select a video from the Overview tab or the dropdown below.</p>
        {allStems.length > 0 && (
          <div className="mt-4">
            <FileStemSelector stems={allStems} value={null} onChange={onChangeFile} />
          </div>
        )}
      </div>
    )
  }

  return (
    <div className="space-y-4">
      {/* File selector */}
      <div className="flex items-center gap-3">
        <span className="text-xs text-muted-foreground font-medium">File:</span>
        <FileStemSelector stems={allStems} value={fileStem} onChange={onChangeFile} />
      </div>

      {isLoading && (
        <div className="flex items-center justify-center py-12">
          <Loader2 className="w-5 h-5 animate-spin text-muted-foreground" />
          <span className="ml-2 text-muted-foreground text-sm">Loading comparison...</span>
        </div>
      )}

      {isError && (
        <div className="flex items-center justify-center py-12 text-muted-foreground">
          <AlertCircle className="w-5 h-5 mr-2 text-destructive" />
          <span className="text-sm">{(error as Error)?.message || 'Failed to load comparison'}</span>
        </div>
      )}

      {data && <DetailContent detail={data as CompareDetail} />}
    </div>
  )
}

function DetailContent({ detail }: { detail: CompareDetail }) {
  // Calculate timeline bounds
  const allSegments = [...detail.human_segments, ...detail.ai_segments]
  const maxMs = allSegments.length > 0
    ? Math.max(...allSegments.map((s) => s.end_ms))
    : 1000

  // Set of matched indices for highlight
  const matchedHumanIdx = new Set(detail.matches.map((m) => m.human_idx))
  const matchedAiIdx = new Set(detail.matches.map((m) => m.ai_idx))

  return (
    <div className="space-y-4">
      {/* Metrics panel */}
      <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-6 gap-2">
        <MetricBox
          label="Precision"
          value={(detail.precision * 100).toFixed(1)}
          unit="%"
        />
        <MetricBox
          label="Recall"
          value={(detail.recall * 100).toFixed(1)}
          unit="%"
        />
        <MetricBox
          label="F1"
          value={(detail.f1 * 100).toFixed(1)}
          unit="%"
          colorClass={f1Color(detail.f1)}
        />
        <MetricBox
          label="Mean Start Err"
          value={detail.mean_start_error_ms.toFixed(0)}
          unit="ms"
        />
        <MetricBox
          label="Mean End Err"
          value={detail.mean_end_error_ms.toFixed(0)}
          unit="ms"
        />
        <MetricBox
          label="Over-seg Ratio"
          value={detail.over_segmentation_ratio.toFixed(2)}
        />
      </div>

      {/* Timeline bars */}
      <Card>
        <CardHeader className="pb-2">
          <CardTitle className="text-sm">Segment Alignment</CardTitle>
          <CardDescription className="text-xs">
            Human annotations (top, green) vs AI predictions (bottom, blue).
            Matched pairs share a highlighted background.
          </CardDescription>
        </CardHeader>
        <CardContent className="space-y-3">
          {/* Human segments row */}
          <div>
            <div className="text-xs text-muted-foreground mb-1 font-medium">Human ({detail.human_segments.length})</div>
            <TimelineBar
              segments={detail.human_segments}
              maxMs={maxMs}
              matchedIndices={matchedHumanIdx}
              variant="human"
            />
          </div>

          {/* AI segments row */}
          <div>
            <div className="text-xs text-muted-foreground mb-1 font-medium">AI ({detail.ai_segments.length})</div>
            <TimelineBar
              segments={detail.ai_segments}
              maxMs={maxMs}
              matchedIndices={matchedAiIdx}
              variant="ai"
            />
          </div>

          {/* Time axis */}
          <div className="flex justify-between text-[10px] text-muted-foreground font-mono pt-1 border-t border-border">
            <span>0s</span>
            <span>{(maxMs / 2000).toFixed(1)}s</span>
            <span>{(maxMs / 1000).toFixed(1)}s</span>
          </div>
        </CardContent>
      </Card>
    </div>
  )
}

// ============================================================================
// Timeline bar component -- horizontal div-based bar
// ============================================================================

function TimelineBar({
  segments,
  maxMs,
  matchedIndices,
  variant,
}: {
  segments: Array<{ start_ms: number; end_ms: number; label: string }>
  maxMs: number
  matchedIndices: Set<number>
  variant: 'human' | 'ai'
}) {
  const barColorMatched = variant === 'human'
    ? 'bg-green-500/70 border-green-600/50'
    : 'bg-blue-500/70 border-blue-600/50'
  const barColorUnmatched = variant === 'human'
    ? 'bg-green-500/30 border-green-500/20'
    : 'bg-blue-500/30 border-blue-500/20'

  return (
    <div className="relative h-8 bg-muted/40 border border-border overflow-hidden">
      {segments.map((seg, idx) => {
        const left = (seg.start_ms / maxMs) * 100
        const width = ((seg.end_ms - seg.start_ms) / maxMs) * 100
        const isMatched = matchedIndices.has(idx)

        return (
          <div
            key={`${seg.start_ms}-${idx}`}
            className={cn(
              'absolute top-0 bottom-0 border-x flex items-center justify-center overflow-hidden',
              isMatched ? barColorMatched : barColorUnmatched
            )}
            style={{
              left: `${left}%`,
              width: `${Math.max(width, 0.3)}%`,
            }}
            title={`${seg.label || '?'} (${(seg.start_ms / 1000).toFixed(2)}s - ${(seg.end_ms / 1000).toFixed(2)}s)${isMatched ? ' [matched]' : ''}`}
          >
            {/* Only show label if segment is wide enough */}
            {width > 3 && (
              <span className="text-[9px] font-mono text-foreground truncate px-0.5 leading-none">
                {seg.label}
              </span>
            )}
          </div>
        )
      })}
    </div>
  )
}

// ============================================================================
// File stem dropdown selector
// ============================================================================

function FileStemSelector({
  stems,
  value,
  onChange,
}: {
  stems: string[]
  value: string | null
  onChange: (stem: string) => void
}) {
  return (
    <div className="relative inline-block">
      <select
        value={value ?? ''}
        onChange={(e) => e.target.value && onChange(e.target.value)}
        className="appearance-none bg-background border border-border px-3 py-1.5 pr-8 text-sm font-mono cursor-pointer hover:border-primary/50 transition-colors"
      >
        <option value="">Select a video...</option>
        {stems.map((stem) => (
          <option key={stem} value={stem}>{stem}</option>
        ))}
      </select>
      <ChevronDown className="w-3.5 h-3.5 absolute right-2 top-1/2 -translate-y-1/2 pointer-events-none text-muted-foreground" />
    </div>
  )
}

// ============================================================================
// Main Page Component
// ============================================================================

export function EvaluationPage() {
  const workspaceName = useActiveWorkspaceName()
  const [toleranceMs, setToleranceMs] = useState(100)
  const [activeTab, setActiveTab] = useState('overview')
  const [selectedFileStem, setSelectedFileStem] = useState<string | null>(null)

  // Fetch batch data for the stem list (used in detail tab's dropdown)
  const { data: batchData } = useBatchCompare(toleranceMs)
  const allStems = useMemo(
    () => ((batchData ?? []) as BatchCompareItem[]).map((i) => i.file_stem),
    [batchData]
  )

  const handleSelectFile = (stem: string) => {
    setSelectedFileStem(stem)
    setActiveTab('detail')
  }

  if (!workspaceName) {
    return (
      <div className="h-full flex items-center justify-center p-6">
        <div className="text-center">
          <BarChart3 className="w-12 h-12 mx-auto mb-4 text-muted-foreground" />
          <h1 className="text-2xl font-bold mb-2">Evaluation</h1>
          <p className="text-muted-foreground">
            Open a workspace with processed annotations to evaluate AI predictions.
          </p>
        </div>
      </div>
    )
  }

  return (
    <div className="p-8 space-y-6 max-w-[1200px] mx-auto">
      {/* Header */}
      <div>
        <h1 className="text-xl font-bold mb-1">Evaluation</h1>
        <p className="text-sm text-muted-foreground">
          Compare AI-predicted segments against human annotations.
        </p>
      </div>

      {/* Tolerance slider */}
      <Card>
        <CardContent className="py-3">
          <div className="flex items-center gap-4">
            <label className="text-xs font-medium text-muted-foreground whitespace-nowrap">
              Boundary tolerance
            </label>
            <input
              type="range"
              min={50}
              max={500}
              step={10}
              value={toleranceMs}
              onChange={(e) => setToleranceMs(Number(e.target.value))}
              className="flex-1 h-1.5 bg-muted accent-primary cursor-pointer"
            />
            <span className="text-sm font-mono w-16 text-right">{toleranceMs}ms</span>
          </div>
        </CardContent>
      </Card>

      {/* Tabs */}
      <Tabs value={activeTab} onValueChange={setActiveTab}>
        <TabsList>
          <TabsTrigger value="overview">Overview</TabsTrigger>
          <TabsTrigger value="detail">
            Detail
            {selectedFileStem && (
              <span className="ml-1.5 text-xs text-muted-foreground font-mono">
                ({selectedFileStem.slice(0, 12)})
              </span>
            )}
          </TabsTrigger>
        </TabsList>

        <TabsContent value="overview" className="mt-4">
          <OverviewTab toleranceMs={toleranceMs} onSelectFile={handleSelectFile} />
        </TabsContent>

        <TabsContent value="detail" className="mt-4">
          <DetailTab
            fileStem={selectedFileStem}
            toleranceMs={toleranceMs}
            allStems={allStems}
            onChangeFile={handleSelectFile}
          />
        </TabsContent>
      </Tabs>
    </div>
  )
}

export default EvaluationPage
