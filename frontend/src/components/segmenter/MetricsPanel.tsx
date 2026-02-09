import { Loader2, Info } from 'lucide-react'
import type { SegmentationMetrics } from '@/hooks/useSegmenterApi'

interface MetricsPanelProps {
  metrics: SegmentationMetrics | null
  isLoading: boolean
  groundTruthCount: number
  predictionCount: number
}

export function MetricsPanel({ metrics, isLoading, groundTruthCount, predictionCount }: MetricsPanelProps) {
  if (isLoading) {
    return (
      <div className="flex items-center justify-center p-4">
        <Loader2 className="w-4 h-4 animate-spin text-muted-foreground" />
        <span className="ml-2 text-sm text-muted-foreground">Calculating metrics...</span>
      </div>
    )
  }

  return (
    <div className="grid grid-cols-2 gap-4 p-6">
      <div className="p-4 bg-muted/40 rounded-sm">
        <div className="text-xs text-muted-foreground uppercase tracking-wider mb-1">Ground Truth</div>
        <div className="text-3xl font-bold text-emerald-500">{groundTruthCount}</div>
        <div className="text-xs text-muted-foreground">segments</div>
      </div>
      <div className="p-4 bg-muted/40 rounded-sm">
        <div className="text-xs text-muted-foreground uppercase tracking-wider mb-1">Predictions</div>
        <div className="text-3xl font-bold text-amber-500">{predictionCount}</div>
        <div className="text-xs text-muted-foreground">segments</div>
      </div>
      {metrics && (
        <>
          <div className="p-4 bg-muted/40 rounded-sm">
            <div className="text-xs text-muted-foreground uppercase tracking-wider mb-1">Boundary F1</div>
            <div className="text-3xl font-bold text-blue-500">{(metrics.boundaryF1 * 100).toFixed(1)}%</div>
            <div className="text-xs text-muted-foreground">
              P: {(metrics.boundaryPrecision * 100).toFixed(1)}% / R: {(metrics.boundaryRecall * 100).toFixed(1)}%
            </div>
          </div>
          <div className="p-4 bg-muted/40 rounded-sm">
            <div className="text-xs text-muted-foreground uppercase tracking-wider mb-1">Mean IoU</div>
            <div className="text-3xl font-bold text-purple-500">{(metrics.meanIou * 100).toFixed(1)}%</div>
            <div className="text-xs text-muted-foreground">intersection over union</div>
          </div>
        </>
      )}
      {!metrics && groundTruthCount > 0 && predictionCount > 0 && (
        <div className="col-span-2 p-3 bg-blue-500/10 border border-blue-500/20 rounded-sm">
          <div className="flex items-center gap-2 text-sm text-blue-400">
            <Info className="w-4 h-4" />
            Click "Evaluate" to calculate F1 and IoU metrics
          </div>
        </div>
      )}
    </div>
  )
}
