import { useState, useRef, useEffect, useMemo, useCallback } from 'react'
import {
  Trash2,
  Scissors,
  Copy,
  Merge,
  MousePointer,
  SkipForward,
  SkipBack,
} from 'lucide-react'
import { Button } from '@/components/ui/Button'
import { Input } from '@/components/ui/Input'
import { Tooltip } from '@/components/ui/Tooltip'
import { cn } from '@/lib/utils'
import {
  useAnnotationStore,
  type AnnotationSegment,
} from '@/stores/useAnnotationStore'

// ============================================================================
// Timecode Helpers
// ============================================================================

function formatTimecode(seconds: number): string {
  const mins = Math.floor(seconds / 60)
  const secs = Math.floor(seconds % 60)
  const ms = Math.floor((seconds % 1) * 1000)
  return `${mins.toString().padStart(2, '0')}:${secs.toString().padStart(2, '0')}.${ms.toString().padStart(3, '0')}`
}

function parseTimecode(str: string): number | null {
  // Accepts MM:SS.mmm or SS.mmm
  const full = /^(\d+):(\d{1,2})\.(\d{1,3})$/
  const short = /^(\d+)\.(\d{1,3})$/
  let match = str.match(full)
  if (match) {
    const mins = parseInt(match[1], 10)
    const secs = parseInt(match[2], 10)
    const ms = parseInt(match[3].padEnd(3, '0'), 10)
    return mins * 60 + secs + ms / 1000
  }
  match = str.match(short)
  if (match) {
    const secs = parseInt(match[1], 10)
    const ms = parseInt(match[2].padEnd(3, '0'), 10)
    return secs + ms / 1000
  }
  return null
}

// ============================================================================
// Source Badge
// ============================================================================

function SourceBadge({ source }: { source: AnnotationSegment['source'] }) {
  const styles = {
    file: 'bg-zinc-700 text-zinc-300',
    user: 'bg-blue-900/60 text-blue-300',
    ai: 'bg-purple-900/60 text-purple-300',
  }
  return (
    <span className={cn('px-1.5 py-0.5 text-[10px] font-medium uppercase rounded-sm', styles[source])}>
      {source}
    </span>
  )
}

// ============================================================================
// Label Autocomplete Input
// ============================================================================

interface LabelSuggestion {
  label: string
  count: number
}

interface LabelInputProps {
  value: string
  suggestions: LabelSuggestion[]
  onChange: (value: string) => void
  onCommit: () => void
  inputRef: React.RefObject<HTMLInputElement>
}

function LabelInput({ value, suggestions, onChange, onCommit, inputRef }: LabelInputProps) {
  const listId = 'annotation-label-suggestions'

  // Filter suggestions by prefix match (case-insensitive)
  const filtered = value
    ? suggestions.filter(s => s.label.toLowerCase().startsWith(value.toLowerCase()))
    : suggestions

  return (
    <div className="relative">
      <Input
        id="annotation-label-input"
        ref={inputRef}
        value={value}
        onChange={e => onChange(e.target.value)}
        onKeyDown={e => {
          if (e.key === 'Enter') {
            e.preventDefault()
            onCommit()
          }
          if (e.key === 'Escape') {
            e.preventDefault()
            ;(e.target as HTMLInputElement).blur()
            const store = useAnnotationStore.getState()
            store.deselectAll()
          }
        }}
        list={listId}
        variant="monospace"
        inputSize="compact"
        placeholder="Label..."
        className="bg-zinc-900 border-zinc-700 focus-visible:ring-blue-500/50"
      />
      <datalist id={listId}>
        {filtered.map(s => (
          <option key={s.label} value={s.label} label={`${s.label} (${s.count})`} />
        ))}
      </datalist>
    </div>
  )
}

// ============================================================================
// Timecode Input
// ============================================================================

interface TimecodeInputProps {
  value: number
  onChange: (seconds: number) => void
  onSeek?: (seconds: number) => void
  label: string
  seekIcon: 'start' | 'end'
}

function TimecodeInput({ value, onChange, onSeek, label, seekIcon }: TimecodeInputProps) {
  const [editing, setEditing] = useState(false)
  const [editText, setEditText] = useState('')

  const handleStartEdit = () => {
    setEditText(formatTimecode(value))
    setEditing(true)
  }

  const handleCommit = () => {
    const parsed = parseTimecode(editText)
    if (parsed !== null && parsed >= 0) {
      onChange(parsed)
    }
    setEditing(false)
  }

  return (
    <div className="flex items-center justify-between gap-2">
      <span className="text-[11px] text-zinc-500 w-10 shrink-0">{label}</span>
      <div className="flex items-center gap-1 flex-1 justify-end">
        {editing ? (
          <Input
            value={editText}
            onChange={e => setEditText(e.target.value)}
            onBlur={handleCommit}
            onKeyDown={e => {
              if (e.key === 'Enter') handleCommit()
              if (e.key === 'Escape') setEditing(false)
            }}
            autoFocus
            variant="monospace"
            inputSize="compact"
            className="w-24 bg-zinc-900 border-zinc-700 text-right"
          />
        ) : (
          <button
            onClick={handleStartEdit}
            className="text-xs font-mono text-zinc-300 hover:text-white px-1 py-0.5 hover:bg-zinc-800 rounded-sm transition-colors text-right"
          >
            {formatTimecode(value)}
          </button>
        )}
        {onSeek && (
          <Tooltip content={`Seek to ${label.toLowerCase()}`} side="left">
            <Button
              variant="ghost"
              size="icon-sm"
              onClick={() => onSeek(value)}
              className="text-zinc-500 hover:text-zinc-300"
            >
              {seekIcon === 'start' ? <SkipBack size={12} /> : <SkipForward size={12} />}
            </Button>
          </Tooltip>
        )}
      </div>
    </div>
  )
}

// ============================================================================
// Single Selection Panel
// ============================================================================

interface SingleSelectionProps {
  segment: AnnotationSegment
  allTiers: { id: string; name: string }[]
  labelSuggestions: LabelSuggestion[]
  labelInputRef: React.RefObject<HTMLInputElement>
}

function SingleSelection({ segment, allTiers, labelSuggestions, labelInputRef }: SingleSelectionProps) {
  const updateSegment = useAnnotationStore(s => s.updateSegment)
  const deleteSegment = useAnnotationStore(s => s.deleteSegment)
  const splitSegment = useAnnotationStore(s => s.splitSegment)
  const addSegment = useAnnotationStore(s => s.addSegment)
  const deselectAll = useAnnotationStore(s => s.deselectAll)
  const selectSegment = useAnnotationStore(s => s.selectSegment)
  const playheadTime = useAnnotationStore(s => s.playheadTime)
  const setPlayheadTime = useAnnotationStore(s => s.setPlayheadTime)

  const duration = segment.end - segment.start
  const canSplit = playheadTime > segment.start && playheadTime < segment.end

  const handleLabelCommit = useCallback(() => {
    deselectAll()
  }, [deselectAll])

  return (
    <div className="space-y-3">
      {/* Source badge */}
      <div className="flex items-center justify-between">
        <SourceBadge source={segment.source} />
        {segment.confidence !== undefined && (
          <span className="text-[10px] font-mono text-zinc-500">
            {(segment.confidence * 100).toFixed(1)}%
          </span>
        )}
      </div>

      {/* Label */}
      <div className="space-y-1">
        <label htmlFor="annotation-label-input" className="text-[11px] text-zinc-500">Label</label>
        <LabelInput
          value={segment.label}
          suggestions={labelSuggestions}
          onChange={val => updateSegment(segment.id, { label: val })}
          onCommit={handleLabelCommit}
          inputRef={labelInputRef}
        />
      </div>

      {/* Tier */}
      <div className="flex items-center justify-between gap-2">
        <label htmlFor="annotation-tier-select" className="text-[11px] text-zinc-500 w-10 shrink-0">Tier</label>
        <select
          id="annotation-tier-select"
          value={segment.tier}
          onChange={e => updateSegment(segment.id, { tier: e.target.value })}
          className="flex-1 h-7 px-2 text-xs bg-zinc-900 border border-zinc-700 text-zinc-300 rounded-none focus:outline-none focus:ring-1 focus:ring-blue-500/50"
        >
          {allTiers.map(t => (
            <option key={t.id} value={t.name}>
              {t.name}
            </option>
          ))}
        </select>
      </div>

      {/* Timecodes */}
      <div className="space-y-1 border-t border-zinc-800 pt-2">
        <TimecodeInput
          value={segment.start}
          onChange={val => updateSegment(segment.id, { start: val })}
          onSeek={setPlayheadTime}
          label="Start"
          seekIcon="start"
        />
        <TimecodeInput
          value={segment.end}
          onChange={val => updateSegment(segment.id, { end: val })}
          onSeek={setPlayheadTime}
          label="End"
          seekIcon="end"
        />
        <div className="flex items-center justify-between">
          <span className="text-[11px] text-zinc-500 w-10 shrink-0">Dur</span>
          <span className="text-xs font-mono text-zinc-400">
            {formatTimecode(duration)}
          </span>
        </div>
      </div>

      {/* Actions */}
      <div className="flex items-center gap-1 border-t border-zinc-800 pt-2">
        <Tooltip content="Delete segment" side="bottom">
          <Button
            variant="ghost"
            size="icon-sm"
            onClick={() => deleteSegment(segment.id)}
            className="text-zinc-500 hover:text-red-400"
          >
            <Trash2 size={14} />
          </Button>
        </Tooltip>
        <Tooltip content={canSplit ? 'Split at playhead' : 'Move playhead inside segment to split'} side="bottom">
          <Button
            variant="ghost"
            size="icon-sm"
            onClick={() => splitSegment(segment.id, playheadTime)}
            disabled={!canSplit}
            className="text-zinc-500 hover:text-yellow-400 disabled:text-zinc-700"
          >
            <Scissors size={14} />
          </Button>
        </Tooltip>
        <Tooltip content="Duplicate segment" side="bottom">
          <Button
            variant="ghost"
            size="icon-sm"
            onClick={() => {
              const newId = addSegment({
                start: segment.end,
                end: segment.end + duration,
                label: segment.label,
                tier: segment.tier,
                source: 'user',
              })
              selectSegment(newId)
            }}
            className="text-zinc-500 hover:text-blue-400"
          >
            <Copy size={14} />
          </Button>
        </Tooltip>
      </div>
    </div>
  )
}

// ============================================================================
// Multi Selection Panel
// ============================================================================

interface MultiSelectionProps {
  segments: AnnotationSegment[]
  allTiers: { id: string; name: string }[]
}

function MultiSelection({ segments, allTiers }: MultiSelectionProps) {
  const deleteSegments = useAnnotationStore(s => s.deleteSegments)
  const mergeSegments = useAnnotationStore(s => s.mergeSegments)
  const updateSegment = useAnnotationStore(s => s.updateSegment)

  const ids = segments.map(s => s.id)
  const totalDuration = segments.reduce((acc, s) => acc + (s.end - s.start), 0)

  // Check if merge is possible: all same tier and adjacent
  const canMerge = useMemo(() => {
    if (segments.length < 2) return false
    const tier = segments[0].tier
    if (!segments.every(s => s.tier === tier)) return false
    return true
  }, [segments])

  const handleBulkSetTier = (tierName: string) => {
    for (const seg of segments) {
      updateSegment(seg.id, { tier: tierName })
    }
  }

  return (
    <div className="space-y-3">
      <div className="flex items-center justify-between">
        <span className="text-xs text-zinc-400">
          <span className="text-white font-medium">{segments.length}</span> segments selected
        </span>
      </div>

      <div className="space-y-1">
        <div className="flex items-center justify-between">
          <span className="text-[11px] text-zinc-500">Total duration</span>
          <span className="text-xs font-mono text-zinc-300">{formatTimecode(totalDuration)}</span>
        </div>
      </div>

      {/* Bulk set tier */}
      <div className="space-y-1">
        <span className="text-[11px] text-zinc-500">Set tier for all</span>
        <select
          value=""
          onChange={e => {
            if (e.target.value) handleBulkSetTier(e.target.value)
          }}
          className="w-full h-7 px-2 text-xs bg-zinc-900 border border-zinc-700 text-zinc-300 rounded-none focus:outline-none focus:ring-1 focus:ring-blue-500/50"
        >
          <option value="" disabled>
            Move to tier...
          </option>
          {allTiers.map(t => (
            <option key={t.id} value={t.name}>
              {t.name}
            </option>
          ))}
        </select>
      </div>

      {/* Actions */}
      <div className="flex items-center gap-1 border-t border-zinc-800 pt-2">
        <Tooltip content="Delete all selected" side="bottom">
          <Button
            variant="ghost"
            size="icon-sm"
            onClick={() => deleteSegments(ids)}
            className="text-zinc-500 hover:text-red-400"
          >
            <Trash2 size={14} />
          </Button>
        </Tooltip>
        <Tooltip
          content={canMerge ? 'Merge selected segments' : 'Can only merge segments on the same tier'}
          side="bottom"
        >
          <Button
            variant="ghost"
            size="icon-sm"
            onClick={() => mergeSegments(ids)}
            disabled={!canMerge}
            className="text-zinc-500 hover:text-green-400 disabled:text-zinc-700"
          >
            <Merge size={14} />
          </Button>
        </Tooltip>
      </div>
    </div>
  )
}

// ============================================================================
// Empty State
// ============================================================================

function EmptyState() {
  return (
    <div className="flex flex-col items-center justify-center py-8 px-4 text-center space-y-2">
      <MousePointer size={20} className="text-zinc-600" />
      <p className="text-xs text-zinc-500">Select a segment to edit its properties</p>
      <p className="text-[10px] text-zinc-600">Draw on a tier to create a new segment</p>
    </div>
  )
}

// ============================================================================
// Main Component
// ============================================================================

export function AnnotationPanel() {
  const segments = useAnnotationStore(s => s.segments)
  const selectedIds = useAnnotationStore(s => s.selectedIds)
  const tiers = useAnnotationStore(s => s.tiers)

  const labelInputRef = useRef<HTMLInputElement>(null)
  const prevSelectionSize = useRef(selectedIds.size)

  // Auto-focus label input when selecting a single segment
  useEffect(() => {
    if (selectedIds.size === 1 && prevSelectionSize.current !== 1) {
      // Small delay so the input is rendered before focusing
      requestAnimationFrame(() => {
        labelInputRef.current?.focus()
        labelInputRef.current?.select()
      })
    }
    prevSelectionSize.current = selectedIds.size
  }, [selectedIds])

  // Listen for 'focus-label' events dispatched after draw-to-create
  useEffect(() => {
    const handleFocusLabel = () => {
      requestAnimationFrame(() => {
        labelInputRef.current?.focus()
        labelInputRef.current?.select()
      })
    }
    window.addEventListener('focus-label', handleFocusLabel)
    return () => window.removeEventListener('focus-label', handleFocusLabel)
  }, [])

  // Build label suggestions sorted by frequency (most used first)
  const labelSuggestions: LabelSuggestion[] = useMemo(() => {
    const freq = new Map<string, number>()
    for (const seg of segments) {
      if (seg.label) {
        freq.set(seg.label, (freq.get(seg.label) ?? 0) + 1)
      }
    }
    return [...freq.entries()]
      .sort((a, b) => b[1] - a[1])
      .map(([label, count]) => ({ label, count }))
  }, [segments])

  const allTiers = useMemo(
    () => tiers.map(t => ({ id: t.id, name: t.name })),
    [tiers]
  )

  const selectedSegments = useMemo(
    () => segments.filter(s => selectedIds.has(s.id)),
    [segments, selectedIds]
  )

  return (
    <div className="h-full flex flex-col bg-zinc-950 border-l border-zinc-800">
      <div className="px-3 py-2 border-b border-zinc-800">
        <h3 className="text-xs font-medium text-zinc-400 uppercase tracking-wider">Properties</h3>
      </div>
      <div className="flex-1 overflow-y-auto px-3 py-2">
        {selectedSegments.length === 0 && <EmptyState />}
        {selectedSegments.length === 1 && (
          <SingleSelection
            segment={selectedSegments[0]}
            allTiers={allTiers}
            labelSuggestions={labelSuggestions}
            labelInputRef={labelInputRef}
          />
        )}
        {selectedSegments.length > 1 && (
          <MultiSelection segments={selectedSegments} allTiers={allTiers} />
        )}
      </div>
    </div>
  )
}
