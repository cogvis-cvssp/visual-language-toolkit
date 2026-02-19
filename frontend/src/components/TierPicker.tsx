import { useMemo } from 'react'
import { useAvailableTiers } from '@/hooks/useLinguistic'
import { useActiveWorkspaceName } from '@/components/WorkspaceDatasetSelector'
import { CATEGORY_LABELS, getTierColors } from '@/lib/tierColors'
import type { AvailableTier } from '@/types'

interface TierPickerProps {
  selected: string[]
  onChange: (selected: string[]) => void
  label?: string
  suggestedCategories?: string[]
}

export function TierPicker({ selected, onChange, label, suggestedCategories }: TierPickerProps) {
  const workspaceName = useActiveWorkspaceName()
  const { data: tiers, isLoading } = useAvailableTiers(workspaceName ?? undefined)

  const grouped = useMemo(() => {
    if (!tiers) return {}
    const groups: Record<string, AvailableTier[]> = {}
    for (const t of tiers) {
      const cat = t.suggested_category || 'other'
      if (!groups[cat]) groups[cat] = []
      groups[cat].push(t)
    }
    return groups
  }, [tiers])

  // Order: suggested categories first, then the rest
  const orderedCategories = useMemo(() => {
    const cats = Object.keys(grouped)
    const preferred = suggestedCategories ?? []
    const first = preferred.filter(c => cats.includes(c))
    const rest = cats.filter(c => !first.includes(c))
    return [...first, ...rest]
  }, [grouped, suggestedCategories])

  const toggle = (tierId: string) => {
    if (selected.includes(tierId)) {
      onChange(selected.filter(t => t !== tierId))
    } else {
      onChange([...selected, tierId])
    }
  }

  const toggleAll = (category: string) => {
    const tierIds = (grouped[category] || []).map(t => t.tier_id)
    const allSelected = tierIds.every(id => selected.includes(id))
    if (allSelected) {
      onChange(selected.filter(id => !tierIds.includes(id)))
    } else {
      const newSet = new Set([...selected, ...tierIds])
      onChange([...newSet])
    }
  }

  if (isLoading) {
    return <div className="text-sm text-muted-foreground">Loading tiers...</div>
  }

  if (!tiers || tiers.length === 0) {
    return <div className="text-sm text-muted-foreground">No tiers available</div>
  }

  return (
    <div className="space-y-2">
      {label && <div className="text-sm font-medium">{label}</div>}
      <div className="space-y-1.5 max-h-48 overflow-y-auto border rounded-sm p-2 bg-background">
        {orderedCategories.map(cat => {
          const catTiers = grouped[cat] || []
          const allSelected = catTiers.every(t => selected.includes(t.tier_id))
          return (
            <div key={cat}>
              <button
                type="button"
                onClick={() => toggleAll(cat)}
                className={`text-xs font-semibold uppercase tracking-wider px-1 py-0.5 rounded cursor-pointer transition-colors ${
                  allSelected ? getTierColors(cat).text : 'text-muted-foreground hover:text-foreground'
                }`}
              >
                {CATEGORY_LABELS[cat] || cat}
              </button>
              <div className="flex flex-wrap gap-1 mt-0.5 mb-1.5">
                {catTiers.map(t => {
                  const colors = getTierColors(cat)
                  return (
                  <label
                    key={t.tier_id}
                    className={`inline-flex items-center gap-1 px-2 py-0.5 text-xs rounded-sm cursor-pointer border transition-colors ${
                      selected.includes(t.tier_id)
                        ? `${colors.bg} ${colors.border} ${colors.text}`
                        : 'border-transparent text-muted-foreground hover:text-foreground hover:bg-muted'
                    }`}
                  >
                    <input
                      type="checkbox"
                      checked={selected.includes(t.tier_id)}
                      onChange={() => toggle(t.tier_id)}
                      className="sr-only"
                      aria-label={`${t.tier_id} (${t.segment_count} segments)`}
                    />
                    {t.tier_id}
                    <span className="text-muted-foreground">({t.segment_count})</span>
                  </label>
                  )
                })}
              </div>
            </div>
          )
        })}
      </div>
      <div className="text-xs text-muted-foreground">
        {selected.length} tier{selected.length !== 1 ? 's' : ''} selected
      </div>
    </div>
  )
}

export default TierPicker
