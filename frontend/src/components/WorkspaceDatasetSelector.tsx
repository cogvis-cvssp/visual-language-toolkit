import { useWorkspaceStore } from '@/stores/workspaceStore'
import { useCorpusStatus } from '@/hooks/useCorpus'
import { cn } from '@/lib/utils'
import { Database, Check } from 'lucide-react'

/** Returns the active workspace name from the workspace store. */
export function useActiveWorkspaceName(): string | null {
  return useWorkspaceStore((s) => s.activeWorkspaceName)
}

interface WorkspaceSelectorProps {
  multiSelect?: boolean
  selectedWorkspaces?: string[]
  onToggleWorkspace?: (workspace: string) => void
  className?: string
}

export function WorkspaceDatasetSelector({
  multiSelect = false,
  selectedWorkspaces = [],
  onToggleWorkspace,
  className,
}: WorkspaceSelectorProps) {
  const workspaces = useWorkspaceStore((s) => s.workspaces)
  const activeWorkspaceName = useWorkspaceStore((s) => s.activeWorkspaceName)

  if (!workspaces.length) {
    return (
      <div className={cn('text-sm text-muted-foreground', className)}>
        No workspaces configured
      </div>
    )
  }

  if (!multiSelect) {
    return (
      <div className={cn('flex items-center gap-2 text-sm', className)}>
        <Database className="w-4 h-4 text-muted-foreground" />
        <span className="font-medium">{activeWorkspaceName ?? 'No active workspace'}</span>
        <WorkspaceCorpusBadge workspace={activeWorkspaceName} />
      </div>
    )
  }

  return (
    <div className={cn('flex flex-wrap gap-2', className)}>
      {workspaces.map((ws) => {
        const selected = selectedWorkspaces.includes(ws.name)
        return (
          <button
            key={ws.name}
            onClick={() => onToggleWorkspace?.(ws.name)}
            className={cn(
              'flex items-center gap-1.5 px-3 py-1.5 text-sm rounded-md border transition-colors',
              selected
                ? 'bg-primary text-primary-foreground border-primary'
                : 'bg-background text-foreground border-border hover:bg-muted'
            )}
          >
            {selected && <Check className="w-3 h-3" />}
            <Database className="w-3.5 h-3.5" />
            {ws.name}
          </button>
        )
      })}
    </div>
  )
}

function WorkspaceCorpusBadge({ workspace }: { workspace: string | null }) {
  const { data } = useCorpusStatus(workspace ?? undefined)
  if (!data) return null
  return (
    <span className="text-xs text-muted-foreground">
      ({data.file_count} files, {data.segment_count} segments)
    </span>
  )
}
