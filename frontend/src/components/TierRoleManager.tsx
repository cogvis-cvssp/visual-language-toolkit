import { useState, useEffect, useMemo } from 'react'
import { X, RotateCcw } from 'lucide-react'
import { useTierRoles, useSetTierRoles, useDeleteTierRole, useDeleteAllTierRoles, useAutoDetectTierRoles } from '@/hooks/useCorpus'
import { useWorkspaceStore } from '@/stores/workspaceStore'

const ROLE_OPTIONS = [
  { value: 'gloss', label: 'Gloss' },
  { value: 'left_hand', label: 'Left Hand' },
  { value: 'right_hand', label: 'Right Hand' },
  { value: 'nonmanual', label: 'Non-Manual' },
  { value: 'constructed_action', label: 'Constructed Action' },
  { value: 'clause', label: 'Clause' },
  { value: 'discourse', label: 'Discourse' },
  { value: 'translation', label: 'Translation' },
  { value: 'boundary', label: 'Boundary' },
  { value: 'metadata', label: 'Metadata' },
  { value: 'other', label: 'Other' },
  { value: 'ignore', label: 'Ignore' },
]

export default function TierRoleManager() {
  const workspace = useWorkspaceStore((s) => s.activeWorkspaceName)
  const { data: tierRoles, isLoading } = useTierRoles(workspace ?? undefined)
  const setTierRoles = useSetTierRoles()
  const deleteTierRole = useDeleteTierRole()
  const deleteAllTierRoles = useDeleteAllTierRoles()
  const autoDetect = useAutoDetectTierRoles()

  const [assignments, setAssignments] = useState<Record<string, string>>({})
  const [expanded, setExpanded] = useState(false)
  const [hasChanges, setHasChanges] = useState(false)

  // Track which tiers have explicit (non-default) roles
  const customRoles = useMemo(() => {
    if (!tierRoles) return new Set<string>()
    return new Set(tierRoles.filter((t) => t.is_explicit).map((t) => t.tier_id))
  }, [tierRoles])

  // Initialize assignments from data
  useEffect(() => {
    if (tierRoles) {
      const initial: Record<string, string> = {}
      for (const tier of tierRoles) {
        initial[tier.tier_id] = tier.role
      }
      setAssignments(initial)
      setHasChanges(false)
    }
  }, [tierRoles])

  const handleRoleChange = (tierId: string, role: string) => {
    setAssignments((prev) => ({ ...prev, [tierId]: role }))
    setHasChanges(true)
  }

  const handleAutoDetect = () => {
    autoDetect.mutate(
      { workspace: workspace ?? undefined },
      {
        onSuccess: (suggestions) => {
          const next = { ...assignments }
          for (const item of suggestions) {
            next[item.tier_id] = item.suggested_role
          }
          setAssignments(next)
          setHasChanges(true)
        },
      }
    )
  }

  const handleResetOne = (tierId: string) => {
    deleteTierRole.mutate(
      { pattern: tierId, workspace: workspace ?? undefined },
      {
        onSuccess: () => {
          setAssignments((prev) => ({ ...prev, [tierId]: 'other' }))
        },
      }
    )
  }

  const handleResetAll = () => {
    deleteAllTierRoles.mutate(
      { workspace: workspace ?? undefined },
      {
        onSuccess: () => {
          setAssignments((prev) => {
            const next = { ...prev }
            for (const key of Object.keys(next)) next[key] = 'other'
            return next
          })
          setHasChanges(false)
        },
      }
    )
  }

  const handleSave = () => {
    setTierRoles.mutate(
      { assignments, workspace: workspace ?? undefined },
      { onSuccess: () => setHasChanges(false) }
    )
  }

  if (isLoading) {
    return (
      <div className="rounded-xl border border-border bg-muted/30 overflow-hidden">
        <div className="flex w-full items-center justify-between px-4 py-3">
          <div className="flex items-center gap-2">
            <div className="h-4 w-20 bg-muted animate-pulse rounded" />
            <div className="h-3 w-12 bg-muted animate-pulse rounded" style={{ animationDelay: '100ms' }} />
          </div>
          <div className="h-4 w-4 bg-muted animate-pulse rounded" />
        </div>
      </div>
    )
  }

  if (!tierRoles || tierRoles.length === 0) return null

  return (
    <div className="rounded-xl border border-border bg-muted/30 overflow-hidden">
      <button
        onClick={() => setExpanded(!expanded)}
        className="flex w-full items-center justify-between px-4 py-3 hover:bg-accent transition-colors"
      >
        <div className="flex items-center gap-2">
          <span className="text-sm font-medium text-foreground">Tier Roles</span>
          <span className="text-xs text-muted-foreground">
            {tierRoles.length} tier{tierRoles.length !== 1 ? 's' : ''}
          </span>
          {customRoles.size > 0 && (
            <span className="rounded-full bg-primary/15 px-1.5 py-0.5 text-[10px] text-primary">
              {customRoles.size} custom
            </span>
          )}
          {hasChanges && (
            <span className="rounded-full bg-amber-500/20 px-1.5 py-0.5 text-[10px] text-amber-400">
              unsaved
            </span>
          )}
        </div>
        <svg
          className={`h-4 w-4 text-muted-foreground transition-transform ${expanded ? 'rotate-180' : ''}`}
          fill="none"
          viewBox="0 0 24 24"
          stroke="currentColor"
        >
          <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M19 9l-7 7-7-7" />
        </svg>
      </button>

      {expanded && (
        <div className="border-t border-border px-4 py-3">
          <div className="mb-3 flex items-center gap-2">
            <p className="text-xs text-muted-foreground flex-1">
              Assign roles to tier IDs to control which tiers appear in analysis.
              Tiers marked as "Ignore" are excluded from all analysis tools.
            </p>
            <div className="flex items-center gap-1.5">
              {customRoles.size > 0 && (
                <button
                  onClick={handleResetAll}
                  disabled={deleteAllTierRoles.isPending}
                  className="rounded bg-muted px-2 py-1 text-xs text-foreground hover:bg-accent transition-colors whitespace-nowrap"
                  title="Reset all roles to default"
                >
                  <RotateCcw className="w-3 h-3 inline mr-1" />
                  Reset all
                </button>
              )}
              <button
                onClick={handleAutoDetect}
                disabled={autoDetect.isPending}
                className="rounded bg-muted px-2 py-1 text-xs text-foreground hover:bg-accent transition-colors whitespace-nowrap"
              >
                {autoDetect.isPending ? 'Detecting...' : 'Auto-detect'}
              </button>
            </div>
          </div>

          <div className="overflow-x-auto">
            <table className="w-full text-xs">
              <thead>
                <tr className="text-muted-foreground border-b border-border">
                  <th className="py-1.5 text-left font-medium">Tier ID</th>
                  <th className="py-1.5 text-left font-medium">Type</th>
                  <th className="py-1.5 text-right font-medium">Segments</th>
                  <th className="py-1.5 text-right font-medium">Files</th>
                  <th className="py-1.5 text-left font-medium pl-3">Role</th>
                  <th className="py-1.5 w-8"></th>
                </tr>
              </thead>
              <tbody>
                {tierRoles.map((tier) => {
                  const currentAssignment = assignments[tier.tier_id] ?? 'other'
                  const isCustom = customRoles.has(tier.tier_id) || currentAssignment !== 'other'
                  return (
                    <tr key={tier.tier_id} className="border-b border-border/50 hover:bg-accent/50">
                      <td className="py-1.5 text-foreground font-mono">{tier.tier_id}</td>
                      <td className="py-1.5 text-muted-foreground">{tier.linguistic_type ?? '-'}</td>
                      <td className="py-1.5 text-right text-muted-foreground tabular-nums">
                        {tier.segment_count.toLocaleString()}
                      </td>
                      <td className="py-1.5 text-right text-muted-foreground tabular-nums">{tier.file_count}</td>
                      <td className="py-1.5 pl-3">
                        <select
                          value={currentAssignment}
                          onChange={(e) => handleRoleChange(tier.tier_id, e.target.value)}
                          className="rounded bg-muted px-1.5 py-0.5 text-xs text-foreground border border-border focus:border-ring focus:outline-none"
                        >
                          {ROLE_OPTIONS.map((opt) => (
                            <option key={opt.value} value={opt.value}>
                              {opt.label}
                            </option>
                          ))}
                        </select>
                      </td>
                      <td className="py-1.5 text-center">
                        {isCustom && (
                          <button
                            onClick={() => handleResetOne(tier.tier_id)}
                            className="text-muted-foreground hover:text-foreground transition-colors"
                            title="Reset to default"
                          >
                            <X className="w-3.5 h-3.5" />
                          </button>
                        )}
                      </td>
                    </tr>
                  )
                })}
              </tbody>
            </table>
          </div>

          {hasChanges && (
            <div className="mt-3 flex justify-end">
              <button
                onClick={handleSave}
                disabled={setTierRoles.isPending}
                className="rounded bg-primary px-3 py-1.5 text-xs font-medium text-primary-foreground hover:bg-primary/90 disabled:opacity-50 transition-colors"
              >
                {setTierRoles.isPending ? 'Saving...' : 'Save Roles'}
              </button>
            </div>
          )}
        </div>
      )}
    </div>
  )
}
