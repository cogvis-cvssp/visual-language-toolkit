import { useState, useCallback, useMemo } from 'react'
import { useMetadataKeys, useMetadataValues, useTierRoles } from '@/hooks/useCorpus'
import { useWorkspaceStore } from '@/stores/workspaceStore'
import type { FilterParams } from '@/api'

interface MetadataFilterProps {
  filters: FilterParams
  onChange: (filters: FilterParams) => void
}

const ROLE_LABELS: Record<string, string> = {
  gloss: 'Gloss',
  left_hand: 'Left Hand',
  right_hand: 'Right Hand',
  boundary: 'Boundary',
  translation: 'Translation',
  ignore: 'Ignore',
}

export default function MetadataFilter({ filters, onChange }: MetadataFilterProps) {
  const workspace = useWorkspaceStore((s) => s.activeWorkspaceName)
  const { data: metadataKeys, isLoading: isLoadingKeys } = useMetadataKeys(workspace ?? undefined)
  const { data: tierRolesData, isLoading: isLoadingRoles } = useTierRoles(workspace ?? undefined)

  const [selectedKey, setSelectedKey] = useState<string>('')
  const { data: keyValues } = useMetadataValues(selectedKey || undefined, workspace ?? undefined)

  // Available tier roles from actual data
  const availableRoles = useMemo(() => {
    if (!tierRolesData) return []
    const roles = new Set(tierRolesData.map((t) => t.role))
    return Array.from(roles).sort()
  }, [tierRolesData])

  // Currently active tier role filters
  const activeTierRoles = filters.tierRoles ?? ['gloss', 'left_hand', 'right_hand']

  const handleMetadataChange = useCallback(
    (key: string, value: string) => {
      if (!value) {
        // Remove this key from filter
        const next = { ...filters.metadataFilter }
        delete next[key]
        onChange({
          ...filters,
          metadataFilter: Object.keys(next).length > 0 ? next : undefined,
        })
      } else {
        onChange({
          ...filters,
          metadataFilter: { ...filters.metadataFilter, [key]: value },
        })
      }
    },
    [filters, onChange]
  )

  const handleTierRoleToggle = useCallback(
    (role: string) => {
      const current = new Set(activeTierRoles)
      if (current.has(role)) {
        current.delete(role)
      } else {
        current.add(role)
      }
      const next = Array.from(current)
      onChange({
        ...filters,
        tierRoles: next.length > 0 ? next : undefined,
      })
    },
    [filters, activeTierRoles, onChange]
  )

  const handleClear = useCallback(() => {
    onChange({})
    setSelectedKey('')
  }, [onChange])

  const hasActiveFilters =
    (filters.metadataFilter && Object.keys(filters.metadataFilter).length > 0) ||
    (filters.tierRoles && filters.tierRoles.length > 0)

  // Show loading state while filter data loads
  if (isLoadingKeys || isLoadingRoles) {
    return (
      <div className="flex items-center gap-2 rounded-lg border border-border bg-muted/30 px-4 py-3 text-sm">
        <span className="text-muted-foreground font-medium text-xs uppercase tracking-wider shrink-0">Filter</span>
        <div className="h-3 w-24 bg-muted animate-pulse rounded" />
        <div className="h-3 w-16 bg-muted animate-pulse rounded" style={{ animationDelay: '100ms' }} />
      </div>
    )
  }

  // Don't render if there's nothing to filter by
  if (!metadataKeys?.length && availableRoles.length <= 1) return null

  return (
    <div className="flex flex-wrap items-center gap-2 rounded-lg border border-border bg-muted/30 px-4 py-3 text-sm overflow-hidden">
      <span className="text-muted-foreground font-medium text-xs uppercase tracking-wider shrink-0">Filter</span>

      {/* Metadata key/value filter */}
      {metadataKeys && metadataKeys.length > 0 && (
        <div className="flex items-center gap-1.5">
          <select
            value={selectedKey}
            onChange={(e) => setSelectedKey(e.target.value)}
            className="rounded bg-background px-2 py-1.5 text-xs text-foreground border border-border focus:border-ring focus:outline-none h-7 leading-none"
          >
            <option value="">Metadata...</option>
            {metadataKeys.map((k) => (
              <option key={k.key} value={k.key}>
                {k.key} ({k.unique_values})
              </option>
            ))}
          </select>
          {selectedKey && keyValues && (
            <>
              <span className="text-muted-foreground">=</span>
              <select
                value={filters.metadataFilter?.[selectedKey] ?? ''}
                onChange={(e) => handleMetadataChange(selectedKey, e.target.value)}
                className="rounded bg-background px-2 py-1.5 text-xs text-foreground border border-border focus:border-ring focus:outline-none h-7 leading-none"
              >
                <option value="">All</option>
                {keyValues.map((v) => (
                  <option key={v.value} value={v.value}>
                    {v.value} ({v.file_count})
                  </option>
                ))}
              </select>
            </>
          )}
        </div>
      )}

      {/* Active metadata filter chips */}
      {filters.metadataFilter &&
        Object.entries(filters.metadataFilter).map(([k, v]) => (
          <span
            key={k}
            className="inline-flex items-center gap-1 rounded-full bg-primary/15 px-2.5 py-1 text-xs leading-none text-primary"
          >
            {k}={v}
            <button
              onClick={() => handleMetadataChange(k, '')}
              className="ml-0.5 hover:text-primary/80"
            >
              x
            </button>
          </span>
        ))}

      {/* Divider if both sections present */}
      {metadataKeys && metadataKeys.length > 0 && availableRoles.length > 1 && (
        <span className="text-border">|</span>
      )}

      {/* Tier role toggles */}
      {availableRoles.length > 1 && (
        <div className="flex items-center gap-1">
          <span className="text-muted-foreground text-xs">Tiers:</span>
          {availableRoles
            .filter((r) => r !== 'ignore')
            .map((role) => (
              <button
                key={role}
                onClick={() => handleTierRoleToggle(role)}
                className={`rounded px-2 py-1 text-xs leading-none transition-colors ${
                  activeTierRoles.includes(role)
                    ? 'bg-success/15 text-success border border-success/40'
                    : 'bg-muted/50 text-muted-foreground border border-border'
                }`}
              >
                {ROLE_LABELS[role] ?? role}
              </button>
            ))}
        </div>
      )}

      {/* Clear button */}
      {hasActiveFilters && (
        <button
          onClick={handleClear}
          className="rounded px-2 py-1 text-xs leading-none text-muted-foreground hover:text-foreground hover:bg-accent transition-colors"
        >
          Clear
        </button>
      )}
    </div>
  )
}
