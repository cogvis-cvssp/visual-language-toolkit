/**
 * CompareToolbar - Accept/Reject AI segments during compare mode.
 *
 * Shows segment counts and bulk actions for converting AI predictions
 * into user annotations or rejecting them.
 */

import { useMemo } from 'react'
import { Check, CheckCheck, X, Bot } from 'lucide-react'
import { Button } from '@/components/ui/Button'
import { useAnnotationStore, type AnnotationSegment } from '@/stores/useAnnotationStore'
import type { SegmentationMetrics } from '@/types'

export interface CompareToolbarProps {
  metrics: SegmentationMetrics | null
}

/** Compute boundary F1/IoU client-side from two segment arrays. */
export function computeCompareMetrics(
  humanSegs: AnnotationSegment[],
  aiSegs: AnnotationSegment[],
  toleranceSec = 0.1,
): SegmentationMetrics | null {
  if (humanSegs.length === 0 || aiSegs.length === 0) return null

  const humanBounds = humanSegs.flatMap(s => [s.start, s.end]).sort((a, b) => a - b)
  const aiBounds = aiSegs.flatMap(s => [s.start, s.end]).sort((a, b) => a - b)

  // Boundary precision: fraction of AI boundaries that match a human boundary
  let matched = 0
  for (const ab of aiBounds) {
    if (humanBounds.some(hb => Math.abs(hb - ab) <= toleranceSec)) matched++
  }
  const boundaryPrecision = aiBounds.length > 0 ? matched / aiBounds.length : 0

  // Boundary recall: fraction of human boundaries that match an AI boundary
  let recalled = 0
  for (const hb of humanBounds) {
    if (aiBounds.some(ab => Math.abs(ab - hb) <= toleranceSec)) recalled++
  }
  const boundaryRecall = humanBounds.length > 0 ? recalled / humanBounds.length : 0

  const boundaryF1 =
    boundaryPrecision + boundaryRecall > 0
      ? (2 * boundaryPrecision * boundaryRecall) / (boundaryPrecision + boundaryRecall)
      : 0

  // Mean IoU over paired segments (greedy nearest-match)
  const usedAi = new Set<number>()
  let totalIou = 0
  let pairCount = 0
  for (const h of humanSegs) {
    let bestIou = 0
    let bestIdx = -1
    for (let i = 0; i < aiSegs.length; i++) {
      if (usedAi.has(i)) continue
      const a = aiSegs[i]
      const overlapStart = Math.max(h.start, a.start)
      const overlapEnd = Math.min(h.end, a.end)
      const intersection = Math.max(0, overlapEnd - overlapStart)
      const union = (h.end - h.start) + (a.end - a.start) - intersection
      const iou = union > 0 ? intersection / union : 0
      if (iou > bestIou) {
        bestIou = iou
        bestIdx = i
      }
    }
    if (bestIdx >= 0 && bestIou > 0) {
      usedAi.add(bestIdx)
      totalIou += bestIou
      pairCount++
    }
  }
  const meanIou = pairCount > 0 ? totalIou / pairCount : 0

  return { boundaryPrecision, boundaryRecall, boundaryF1, meanIou }
}

export function CompareToolbar({ metrics }: CompareToolbarProps) {
  const segments = useAnnotationStore(s => s.segments)
  const selectedIds = useAnnotationStore(s => s.selectedIds)
  const execute = useAnnotationStore(s => s.execute)

  const { aiSegments, humanCount, aiCount, pendingCount } = useMemo(() => {
    const ai = segments.filter(s => s.source === 'ai')
    const human = segments.filter(s => s.source !== 'ai')
    return {
      aiSegments: ai,
      humanCount: human.length,
      aiCount: ai.length,
      pendingCount: ai.length,
    }
  }, [segments])

  // Find selected AI segment (for single accept/reject)
  const selectedAiSegment = useMemo(() => {
    if (selectedIds.size !== 1) return null
    const id = Array.from(selectedIds)[0]
    return aiSegments.find(s => s.id === id) ?? null
  }, [selectedIds, aiSegments])

  const handleAccept = () => {
    if (!selectedAiSegment) return
    execute({
      type: 'update',
      id: selectedAiSegment.id,
      before: { source: 'ai' },
      after: { source: 'user' },
    })
  }

  const handleAcceptAll = () => {
    if (aiSegments.length === 0) return
    execute({
      type: 'batch',
      commands: aiSegments.map(s => ({
        type: 'update' as const,
        id: s.id,
        before: { source: 'ai' as const },
        after: { source: 'user' as const },
      })),
    })
  }

  const handleReject = () => {
    if (!selectedAiSegment) return
    execute({ type: 'delete', segment: selectedAiSegment })
  }

  return (
    <div className="flex items-center gap-3 px-3 py-1.5 bg-zinc-900/80 border-b border-zinc-800">
      {/* Segment counts */}
      <div className="flex items-center gap-2 text-xs text-zinc-400">
        <Bot className="w-3.5 h-3.5 text-amber-500" />
        <span>
          <span className="text-zinc-200 font-medium">{aiCount}</span> AI
        </span>
        <span className="text-zinc-600">|</span>
        <span>
          <span className="text-zinc-200 font-medium">{humanCount}</span> human
        </span>
        {pendingCount > 0 && (
          <>
            <span className="text-zinc-600">|</span>
            <span className="text-amber-400">{pendingCount} pending</span>
          </>
        )}
      </div>

      {/* Metrics summary (inline) */}
      {metrics && (
        <div className="flex items-center gap-2 text-xs text-zinc-400 border-l border-zinc-700 pl-3">
          <span>
            F1: <span className="text-blue-400 font-medium">{(metrics.boundaryF1 * 100).toFixed(0)}%</span>
          </span>
          <span>
            IoU: <span className="text-purple-400 font-medium">{(metrics.meanIou * 100).toFixed(0)}%</span>
          </span>
        </div>
      )}

      <div className="flex-1" />

      {/* Accept / Reject selected */}
      <Button
        variant="ghost"
        size="sm"
        className="h-7 gap-1.5 text-xs text-emerald-400 hover:text-emerald-300 hover:bg-emerald-500/10"
        onClick={handleAccept}
        disabled={!selectedAiSegment}
        title="Accept selected AI segment"
      >
        <Check className="w-3.5 h-3.5" />
        Accept
      </Button>

      <Button
        variant="ghost"
        size="sm"
        className="h-7 gap-1.5 text-xs text-red-400 hover:text-red-300 hover:bg-red-500/10"
        onClick={handleReject}
        disabled={!selectedAiSegment}
        title="Reject selected AI segment"
      >
        <X className="w-3.5 h-3.5" />
        Reject
      </Button>

      <div className="w-px h-5 bg-zinc-700" />

      {/* Accept all */}
      <Button
        variant="ghost"
        size="sm"
        className="h-7 gap-1.5 text-xs text-emerald-400 hover:text-emerald-300 hover:bg-emerald-500/10"
        onClick={handleAcceptAll}
        disabled={aiCount === 0}
        title="Accept all AI segments"
      >
        <CheckCheck className="w-3.5 h-3.5" />
        Accept All
      </Button>
    </div>
  )
}
