import { useMemo } from 'react'
import { useAvailableTiers } from '@/hooks/useLinguistic'
import { useActiveWorkspaceName } from '@/components/WorkspaceDatasetSelector'

/**
 * Soft pastel color sets for each tier category.
 * Designed for readability in both light and dark modes.
 */
interface TierColorSet {
  bg: string
  text: string
  border: string
}

export const TIER_CATEGORY_COLORS: Record<string, TierColorSet> = {
  gloss: {
    bg: 'bg-sky-100/70 dark:bg-sky-400/10',
    text: 'text-sky-800 dark:text-sky-300',
    border: 'border-sky-300/50 dark:border-sky-500/25',
  },
  right_hand: {
    bg: 'bg-teal-100/70 dark:bg-teal-400/10',
    text: 'text-teal-800 dark:text-teal-300',
    border: 'border-teal-300/50 dark:border-teal-500/25',
  },
  left_hand: {
    bg: 'bg-cyan-100/70 dark:bg-cyan-400/10',
    text: 'text-cyan-800 dark:text-cyan-300',
    border: 'border-cyan-300/50 dark:border-cyan-500/25',
  },
  nonmanual: {
    bg: 'bg-rose-100/70 dark:bg-rose-400/10',
    text: 'text-rose-800 dark:text-rose-300',
    border: 'border-rose-300/50 dark:border-rose-500/25',
  },
  constructed_action: {
    bg: 'bg-amber-100/70 dark:bg-amber-400/10',
    text: 'text-amber-800 dark:text-amber-300',
    border: 'border-amber-300/50 dark:border-amber-500/25',
  },
  clause: {
    bg: 'bg-emerald-100/70 dark:bg-emerald-400/10',
    text: 'text-emerald-800 dark:text-emerald-300',
    border: 'border-emerald-300/50 dark:border-emerald-500/25',
  },
  discourse: {
    bg: 'bg-violet-100/70 dark:bg-violet-400/10',
    text: 'text-violet-800 dark:text-violet-300',
    border: 'border-violet-300/50 dark:border-violet-500/25',
  },
  translation: {
    bg: 'bg-indigo-100/60 dark:bg-indigo-400/10',
    text: 'text-indigo-700 dark:text-indigo-400',
    border: 'border-indigo-300/40 dark:border-indigo-500/20',
  },
  boundary: {
    bg: 'bg-orange-100/60 dark:bg-orange-400/10',
    text: 'text-orange-700 dark:text-orange-400',
    border: 'border-orange-300/40 dark:border-orange-500/20',
  },
  metadata: {
    bg: 'bg-stone-100/60 dark:bg-stone-400/10',
    text: 'text-stone-600 dark:text-stone-400',
    border: 'border-stone-300/40 dark:border-stone-500/20',
  },
  ignore: {
    bg: 'bg-gray-100/40 dark:bg-gray-500/8',
    text: 'text-gray-500 dark:text-gray-500',
    border: 'border-gray-300/30 dark:border-gray-600/15',
  },
  other: {
    bg: 'bg-zinc-100/60 dark:bg-zinc-400/10',
    text: 'text-zinc-600 dark:text-zinc-400',
    border: 'border-zinc-300/40 dark:border-zinc-500/20',
  },
}

const DEFAULT_COLORS = TIER_CATEGORY_COLORS.other

export function getTierColors(category?: string): TierColorSet {
  if (!category) return DEFAULT_COLORS
  return TIER_CATEGORY_COLORS[category] ?? DEFAULT_COLORS
}

/** Combine bg + text + border into a single className string */
export function tierColorClass(category?: string): string {
  const c = getTierColors(category)
  return `${c.bg} ${c.text} ${c.border}`
}

/** Human-readable label for a tier category */
export const CATEGORY_LABELS: Record<string, string> = {
  gloss: 'Gloss',
  right_hand: 'Right Hand',
  left_hand: 'Left Hand',
  nonmanual: 'Non-Manual',
  constructed_action: 'Constructed Action',
  clause: 'Clause',
  discourse: 'Discourse',
  translation: 'Translation',
  boundary: 'Boundary',
  metadata: 'Metadata',
  ignore: 'Ignore',
  other: 'Other',
}

/**
 * Format a label based on its tier category.
 * - Gloss / right_hand / left_hand → UPPER CASE
 * - Nonmanual (mouthings, etc.) → lower case
 * - Everything else → unchanged
 */
export function formatLabel(label: string, category?: string): string {
  if (!category) return label.toUpperCase()
  switch (category) {
    case 'gloss':
    case 'right_hand':
    case 'left_hand':
      return label.toUpperCase()
    case 'nonmanual':
      return label.toLowerCase()
    default:
      return label
  }
}

/**
 * Hook that returns a map from tier_id -> suggested_category
 * for the current workspace. Use this to resolve tier names
 * from API responses to their color category.
 */
export function useTierCategoryMap(): Map<string, string> {
  const workspaceName = useActiveWorkspaceName()
  const { data: tiers } = useAvailableTiers(workspaceName ?? undefined)

  return useMemo(() => {
    const map = new Map<string, string>()
    if (tiers) {
      for (const t of tiers) {
        map.set(t.tier_id, t.suggested_category || 'other')
      }
    }
    return map
  }, [tiers])
}
