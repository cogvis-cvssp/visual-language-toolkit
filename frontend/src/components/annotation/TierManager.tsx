import { useState, useRef, useEffect, useMemo, useCallback, type KeyboardEvent } from 'react'
import {
  Eye,
  EyeOff,
  Star,
  ChevronUp,
  ChevronDown,
  Plus,
  X,
} from 'lucide-react'
import { Button } from '@/components/ui/Button'
import { Input } from '@/components/ui/Input'
import { Tooltip } from '@/components/ui/Tooltip'
import { cn } from '@/lib/utils'
import {
  useAnnotationStore,
  type TierConfig,
  TIER_COLORS,
} from '@/stores/useAnnotationStore'

// ============================================================================
// Color Picker
// ============================================================================

const COLOR_PALETTE = [
  { name: 'blue', hex: '#3b82f6', bg: 'bg-blue-500' },
  { name: 'emerald', hex: '#10b981', bg: 'bg-emerald-500' },
  { name: 'purple', hex: '#8b5cf6', bg: 'bg-purple-500' },
  { name: 'amber', hex: '#f59e0b', bg: 'bg-amber-500' },
  { name: 'pink', hex: '#ec4899', bg: 'bg-pink-500' },
  { name: 'cyan', hex: '#06b6d4', bg: 'bg-cyan-500' },
  { name: 'orange', hex: '#f97316', bg: 'bg-orange-500' },
  { name: 'indigo', hex: '#6366f1', bg: 'bg-indigo-500' },
]

interface ColorPickerProps {
  currentColor: string
  onSelect: (hex: string) => void
  onClose: () => void
}

function ColorPicker({ currentColor, onSelect, onClose }: ColorPickerProps) {
  const ref = useRef<HTMLDivElement>(null)

  useEffect(() => {
    const handler = (e: MouseEvent) => {
      if (ref.current && !ref.current.contains(e.target as Node)) {
        onClose()
      }
    }
    document.addEventListener('mousedown', handler)
    return () => document.removeEventListener('mousedown', handler)
  }, [onClose])

  return (
    <div
      ref={ref}
      className="absolute right-0 top-full mt-1 z-50 bg-zinc-800 border border-zinc-700 p-1.5 shadow-lg"
    >
      <div className="grid grid-cols-4 gap-1">
        {COLOR_PALETTE.map(c => (
          <button
            key={c.name}
            onClick={() => {
              onSelect(c.hex)
              onClose()
            }}
            className={cn(
              'w-5 h-5 rounded-sm transition-transform hover:scale-125',
              currentColor === c.hex && 'ring-2 ring-white ring-offset-1 ring-offset-zinc-800'
            )}
            style={{ backgroundColor: c.hex }}
            title={c.name}
          />
        ))}
      </div>
    </div>
  )
}

// ============================================================================
// Inline Rename Input
// ============================================================================

interface InlineRenameProps {
  value: string
  onCommit: (newName: string) => void
  onCancel: () => void
}

function InlineRename({ value, onCommit, onCancel }: InlineRenameProps) {
  const [text, setText] = useState(value)
  const inputRef = useRef<HTMLInputElement>(null)

  useEffect(() => {
    inputRef.current?.focus()
    inputRef.current?.select()
  }, [])

  const handleCommit = () => {
    const trimmed = text.trim()
    if (trimmed && trimmed !== value) {
      onCommit(trimmed)
    } else {
      onCancel()
    }
  }

  return (
    <Input
      ref={inputRef}
      value={text}
      onChange={e => setText(e.target.value)}
      onBlur={handleCommit}
      onKeyDown={e => {
        if (e.key === 'Enter') handleCommit()
        if (e.key === 'Escape') onCancel()
      }}
      variant="monospace"
      inputSize="compact"
      className="bg-zinc-900 border-zinc-600 w-full"
    />
  )
}

// ============================================================================
// Delete Confirmation
// ============================================================================

interface DeleteConfirmProps {
  tierName: string
  segmentCount: number
  onConfirm: () => void
  onCancel: () => void
}

function DeleteConfirm({ tierName, segmentCount, onConfirm, onCancel }: DeleteConfirmProps) {
  return (
    <div className="flex flex-col gap-1.5 p-2 bg-red-950/50 border border-red-900/50">
      <p className="text-[11px] text-red-300">
        Delete tier &quot;{tierName}&quot;
        {segmentCount > 0 && ` and its ${segmentCount} segment${segmentCount !== 1 ? 's' : ''}`}?
      </p>
      <div className="flex items-center gap-1">
        <Button variant="destructive" size="xs" onClick={onConfirm} className="text-[10px]">
          Delete
        </Button>
        <Button variant="ghost" size="xs" onClick={onCancel} className="text-[10px] text-zinc-400">
          Cancel
        </Button>
      </div>
    </div>
  )
}

// ============================================================================
// Tier Row
// ============================================================================

interface TierRowProps {
  tier: TierConfig
  segmentCount: number
  isActive: boolean
  isFirst: boolean
  isLast: boolean
  onMoveUp: () => void
  onMoveDown: () => void
}

function TierRow({ tier, segmentCount, isActive, isFirst, isLast, onMoveUp, onMoveDown }: TierRowProps) {
  const toggleTierVisibility = useAnnotationStore(s => s.toggleTierVisibility)
  const setActiveTier = useAnnotationStore(s => s.setActiveTier)
  const renameTier = useAnnotationStore(s => s.renameTier)
  const deleteTier = useAnnotationStore(s => s.deleteTier)

  const [renaming, setRenaming] = useState(false)
  const [showColorPicker, setShowColorPicker] = useState(false)
  const [showDeleteConfirm, setShowDeleteConfirm] = useState(false)

  const handleRename = useCallback(
    (newName: string) => {
      renameTier(tier.id, newName)
      setRenaming(false)
    },
    [renameTier, tier.id]
  )

  const handleColorChange = useCallback(
    (hex: string) => {
      // Color changes go through direct store update since there's no dedicated command
      const store = useAnnotationStore.getState()
      const updatedTiers = store.tiers.map(t =>
        t.id === tier.id ? { ...t, color: hex } : t
      )
      useAnnotationStore.setState({ tiers: updatedTiers, isDirty: true })
    },
    [tier.id]
  )

  if (showDeleteConfirm) {
    return (
      <DeleteConfirm
        tierName={tier.name}
        segmentCount={segmentCount}
        onConfirm={() => {
          deleteTier(tier.id)
          setShowDeleteConfirm(false)
        }}
        onCancel={() => setShowDeleteConfirm(false)}
      />
    )
  }

  return (
    <div
      role="listitem"
      tabIndex={0}
      data-tier-row
      aria-label={`Tier: ${tier.name}${isActive ? ' (active)' : ''}, ${segmentCount} segments`}
      className={cn(
        'group flex items-center gap-1 px-1.5 py-1 border-l-2 transition-colors outline-none focus-visible:ring-2 focus-visible:ring-blue-500 focus-visible:ring-inset',
        isActive
          ? 'border-l-blue-500 bg-blue-950/20'
          : 'border-l-transparent hover:bg-zinc-900/50'
      )}
    >
      {/* Grip / reorder */}
      <div className="flex flex-col opacity-0 group-hover:opacity-100 transition-opacity">
        <button
          onClick={onMoveUp}
          disabled={isFirst}
          className="text-zinc-600 hover:text-zinc-400 disabled:invisible"
        >
          <ChevronUp size={10} />
        </button>
        <button
          onClick={onMoveDown}
          disabled={isLast}
          className="text-zinc-600 hover:text-zinc-400 disabled:invisible"
        >
          <ChevronDown size={10} />
        </button>
      </div>

      {/* Visibility toggle */}
      <button
        onClick={() => toggleTierVisibility(tier.id)}
        className={cn(
          'shrink-0 transition-colors',
          tier.visible ? 'text-zinc-400 hover:text-zinc-200' : 'text-zinc-700 hover:text-zinc-500'
        )}
      >
        {tier.visible ? <Eye size={13} /> : <EyeOff size={13} />}
      </button>

      {/* Active indicator */}
      <Tooltip content={isActive ? 'Active tier' : 'Set as active tier'} side="top">
        <button
          onClick={() => setActiveTier(tier.id)}
          className={cn(
            'shrink-0 transition-colors',
            isActive ? 'text-blue-400' : 'text-zinc-700 hover:text-zinc-500'
          )}
        >
          <Star size={12} fill={isActive ? 'currentColor' : 'none'} />
        </button>
      </Tooltip>

      {/* Color swatch */}
      <div className="relative shrink-0">
        <button
          onClick={() => setShowColorPicker(v => !v)}
          className="w-3 h-3 rounded-sm border border-zinc-700 hover:border-zinc-500 transition-colors"
          style={{ backgroundColor: tier.color }}
          title="Change color"
        />
        {showColorPicker && (
          <ColorPicker
            currentColor={tier.color}
            onSelect={handleColorChange}
            onClose={() => setShowColorPicker(false)}
          />
        )}
      </div>

      {/* Tier name */}
      <div className="flex-1 min-w-0">
        {renaming ? (
          <InlineRename
            value={tier.name}
            onCommit={handleRename}
            onCancel={() => setRenaming(false)}
          />
        ) : (
          <button
            onDoubleClick={() => setRenaming(true)}
            className="w-full text-left text-xs text-zinc-300 truncate hover:text-white transition-colors"
            title={`Double-click to rename "${tier.name}"`}
          >
            {tier.name}
          </button>
        )}
      </div>

      {/* Segment count */}
      <span className="text-[10px] font-mono text-zinc-600 shrink-0 tabular-nums">
        {segmentCount}
      </span>

      {/* Delete */}
      <button
        onClick={() => {
          if (segmentCount > 0) {
            setShowDeleteConfirm(true)
          } else {
            deleteTier(tier.id)
          }
        }}
        className="shrink-0 opacity-0 group-hover:opacity-100 text-zinc-600 hover:text-red-400 transition-all"
        title="Delete tier"
      >
        <X size={12} />
      </button>
    </div>
  )
}

// ============================================================================
// New Tier Input
// ============================================================================

interface NewTierInputProps {
  onAdd: (name: string) => void
  onCancel: () => void
}

function NewTierInput({ onAdd, onCancel }: NewTierInputProps) {
  const [name, setName] = useState('')
  const inputRef = useRef<HTMLInputElement>(null)

  useEffect(() => {
    inputRef.current?.focus()
  }, [])

  const handleSubmit = () => {
    const trimmed = name.trim()
    if (trimmed) {
      onAdd(trimmed)
    } else {
      onCancel()
    }
  }

  return (
    <div className="flex items-center gap-1 px-1.5 py-1">
      <Plus size={12} className="text-zinc-600 shrink-0" />
      <Input
        ref={inputRef}
        value={name}
        onChange={e => setName(e.target.value)}
        onBlur={handleSubmit}
        onKeyDown={e => {
          if (e.key === 'Enter') handleSubmit()
          if (e.key === 'Escape') onCancel()
        }}
        placeholder="Tier name..."
        variant="monospace"
        inputSize="compact"
        className="bg-zinc-900 border-zinc-700 flex-1"
      />
    </div>
  )
}

// ============================================================================
// Main Component
// ============================================================================

export function TierManager() {
  const tiers = useAnnotationStore(s => s.tiers)
  const activeTierId = useAnnotationStore(s => s.activeTierId)
  const segments = useAnnotationStore(s => s.segments)
  const addTier = useAnnotationStore(s => s.addTier)
  const reorderTiers = useAnnotationStore(s => s.reorderTiers)

  const [showNewTier, setShowNewTier] = useState(false)
  const listRef = useRef<HTMLDivElement>(null)

  // Keyboard navigation for tier list
  const handleListKeyDown = useCallback(
    (e: KeyboardEvent<HTMLDivElement>) => {
      const items = listRef.current?.querySelectorAll<HTMLElement>('[data-tier-row]')
      if (!items || items.length === 0) return

      const currentIdx = Array.from(items).findIndex(el => el === document.activeElement || el.contains(document.activeElement as Node))

      let nextIdx: number | null = null
      switch (e.key) {
        case 'ArrowDown':
          e.preventDefault()
          nextIdx = currentIdx < items.length - 1 ? currentIdx + 1 : 0
          break
        case 'ArrowUp':
          e.preventDefault()
          nextIdx = currentIdx > 0 ? currentIdx - 1 : items.length - 1
          break
        case 'Home':
          e.preventDefault()
          nextIdx = 0
          break
        case 'End':
          e.preventDefault()
          nextIdx = items.length - 1
          break
      }

      if (nextIdx !== null) {
        items[nextIdx].focus()
      }
    },
    []
  )

  // Sort tiers by order
  const sortedTiers = useMemo(
    () => [...tiers].sort((a, b) => a.order - b.order),
    [tiers]
  )

  // Segment counts by tier name
  const countsByTier = useMemo(() => {
    const counts = new Map<string, number>()
    for (const seg of segments) {
      counts.set(seg.tier, (counts.get(seg.tier) ?? 0) + 1)
    }
    return counts
  }, [segments])

  const handleAddTier = useCallback(
    (name: string) => {
      const colorIndex = tiers.length % TIER_COLORS.length
      addTier({
        name,
        color: TIER_COLORS[colorIndex],
        visible: true,
        active: false,
        order: tiers.length,
        linguisticType: 'default-lt',
      })
      setShowNewTier(false)
    },
    [addTier, tiers.length]
  )

  const handleMoveUp = useCallback(
    (index: number) => {
      if (index <= 0) return
      const ids = sortedTiers.map(t => t.id)
      ;[ids[index - 1], ids[index]] = [ids[index], ids[index - 1]]
      reorderTiers(ids)
    },
    [sortedTiers, reorderTiers]
  )

  const handleMoveDown = useCallback(
    (index: number) => {
      if (index >= sortedTiers.length - 1) return
      const ids = sortedTiers.map(t => t.id)
      ;[ids[index], ids[index + 1]] = [ids[index + 1], ids[index]]
      reorderTiers(ids)
    },
    [sortedTiers, reorderTiers]
  )

  return (
    <div className="h-full flex flex-col bg-zinc-950 border-l border-zinc-800">
      <div className="px-3 py-2 border-b border-zinc-800 flex items-center justify-between">
        <h3 className="text-xs font-medium text-zinc-400 uppercase tracking-wider">Tiers</h3>
        <Tooltip content="Add new tier" side="left">
          <Button
            variant="ghost"
            size="icon-sm"
            onClick={() => setShowNewTier(true)}
            className="text-zinc-500 hover:text-zinc-300"
          >
            <Plus size={14} />
          </Button>
        </Tooltip>
      </div>
      <div ref={listRef} role="list" aria-label="Annotation tiers" onKeyDown={handleListKeyDown} className="flex-1 overflow-y-auto">
        {sortedTiers.length === 0 && !showNewTier && (
          <div className="px-3 py-6 text-center">
            <p className="text-xs text-zinc-600">No tiers yet</p>
            <button
              onClick={() => setShowNewTier(true)}
              className="mt-1 text-[11px] text-blue-500 hover:text-blue-400"
            >
              Create a tier
            </button>
          </div>
        )}
        {sortedTiers.map((tier, i) => (
          <TierRow
            key={tier.id}
            tier={tier}
            segmentCount={countsByTier.get(tier.name) ?? 0}
            isActive={tier.id === activeTierId}
            isFirst={i === 0}
            isLast={i === sortedTiers.length - 1}
            onMoveUp={() => handleMoveUp(i)}
            onMoveDown={() => handleMoveDown(i)}
          />
        ))}
        {showNewTier && (
          <NewTierInput onAdd={handleAddTier} onCancel={() => setShowNewTier(false)} />
        )}
      </div>
    </div>
  )
}
