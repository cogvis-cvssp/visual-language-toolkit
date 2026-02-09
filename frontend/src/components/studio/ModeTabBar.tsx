import { Eye, Layers, PenLine } from 'lucide-react'
import { cn } from '@/lib/utils'
import type { StudioMode } from '@/hooks/useStudioMode'

interface ModeTabBarProps {
  mode: StudioMode
  onModeChange: (m: StudioMode) => void
}

export function ModeTabBar({ mode, onModeChange }: ModeTabBarProps) {
  return (
    <div className="flex items-center gap-0.5 bg-muted p-0.5">
      <button
        className={cn('px-4 py-1.5 text-sm font-medium transition-colors', mode === 'view' ? 'bg-background text-primary shadow-sm' : 'text-muted-foreground hover:text-foreground')}
        onClick={() => onModeChange('view')}
      >
        <Eye className="w-3.5 h-3.5 inline mr-1" />View
      </button>
      <button
        className={cn('px-4 py-1.5 text-sm font-medium transition-colors', mode === 'annotate' ? 'bg-background text-primary shadow-sm' : 'text-muted-foreground hover:text-foreground')}
        onClick={() => onModeChange('annotate')}
      >
        <PenLine className="w-3.5 h-3.5 inline mr-1" />Annotate
      </button>
      <button
        className={cn('px-4 py-1.5 text-sm font-medium transition-colors', mode === 'segment' ? 'bg-background text-primary shadow-sm' : 'text-muted-foreground hover:text-foreground')}
        onClick={() => onModeChange('segment')}
      >
        <Layers className="w-3.5 h-3.5 inline mr-1" />Segment
      </button>
    </div>
  )
}
