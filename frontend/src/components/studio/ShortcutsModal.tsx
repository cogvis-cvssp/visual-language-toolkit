import { Keyboard, X } from 'lucide-react'
import { Button } from '@/components/ui/Button'

const VIEWER_SHORTCUTS = [
  { key: 'Space', description: 'Play/Pause' },
  { key: '\u2190', description: 'Seek -5s' },
  { key: '\u2192', description: 'Seek +5s' },
  { key: 'J', description: 'Prev frame' },
  { key: 'K', description: 'Next frame' },
  { key: 'Home', description: 'Start' },
  { key: 'End', description: 'End' },
  { key: '[', description: 'Speed -' },
  { key: ']', description: 'Speed +' },
]

interface ShortcutsModalProps {
  onClose: () => void
}

export function ShortcutsModal({ onClose }: ShortcutsModalProps) {
  return (
    <div className="fixed inset-0 bg-black/50 flex items-center justify-center z-50" onClick={onClose}>
      <div className="technical-panel w-72" onClick={(e) => e.stopPropagation()}>
        <div className="flex items-center justify-between p-3 border-b">
          <div className="flex items-center gap-2">
            <Keyboard className="w-4 h-4" />
            <span className="text-sm font-medium">Keyboard Shortcuts</span>
          </div>
          <Button variant="ghost" size="icon" onClick={onClose}>
            <X className="w-4 h-4" />
          </Button>
        </div>
        <div className="p-3 space-y-1.5">
          {VIEWER_SHORTCUTS.map(({ key, description }) => (
            <div key={key} className="flex justify-between items-center text-xs">
              <span className="text-muted-foreground">{description}</span>
              <kbd className="px-1.5 py-0.5 bg-muted font-mono text-[10px]">{key}</kbd>
            </div>
          ))}
        </div>
      </div>
    </div>
  )
}
