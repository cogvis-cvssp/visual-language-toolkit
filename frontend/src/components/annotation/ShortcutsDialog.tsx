import { useEffect, useState } from 'react'
import {
  Dialog,
  DialogContent,
  DialogHeader,
  DialogTitle,
} from '@/components/ui/Dialog'

// ============================================================================
// Shortcut Data
// ============================================================================

interface ShortcutGroup {
  title: string
  shortcuts: { keys: string; description: string }[]
}

const SHORTCUT_GROUPS: ShortcutGroup[] = [
  {
    title: 'Navigation',
    shortcuts: [
      { keys: 'Space', description: 'Play / Pause' },
      { keys: ',', description: 'Previous frame' },
      { keys: '.', description: 'Next frame' },
      { keys: 'Left', description: 'Seek back 0.1s' },
      { keys: 'Right', description: 'Seek forward 0.1s' },
      { keys: 'Shift+Left', description: 'Seek back 5s' },
      { keys: 'Shift+Right', description: 'Seek forward 5s' },
      { keys: 'Home', description: 'Go to start' },
      { keys: 'End', description: 'Go to end' },
      { keys: 'Up', description: 'Select previous segment' },
      { keys: 'Down', description: 'Select next segment' },
    ],
  },
  {
    title: 'Selection',
    shortcuts: [
      { keys: 'Escape', description: 'Deselect all' },
      { keys: 'Ctrl+A', description: 'Select all on active tier' },
    ],
  },
  {
    title: 'Editing',
    shortcuts: [
      { keys: 'N', description: 'New segment at playhead' },
      { keys: 'Delete', description: 'Delete selected' },
      { keys: 'M', description: 'Merge selected' },
      { keys: 'S', description: 'Split at playhead' },
      { keys: 'Enter', description: 'Focus label input' },
      { keys: 'Ctrl+Z', description: 'Undo' },
      { keys: 'Ctrl+Shift+Z', description: 'Redo' },
      { keys: 'Ctrl+S', description: 'Save' },
    ],
  },
  {
    title: 'View',
    shortcuts: [
      { keys: 'Ctrl++', description: 'Zoom in' },
      { keys: 'Ctrl+-', description: 'Zoom out' },
      { keys: 'Ctrl+0', description: 'Reset zoom' },
      { keys: '?', description: 'Show shortcuts' },
    ],
  },
  {
    title: 'Tiers',
    shortcuts: [
      { keys: '1-9', description: 'Activate tier by number' },
    ],
  },
]

// ============================================================================
// Component
// ============================================================================

export function ShortcutsDialog() {
  const [open, setOpen] = useState(false)

  // Listen for custom event to open
  useEffect(() => {
    const handler = () => setOpen(true)
    window.addEventListener('annotation:show-shortcuts', handler)
    return () => window.removeEventListener('annotation:show-shortcuts', handler)
  }, [])

  return (
    <Dialog open={open} onOpenChange={setOpen}>
      <DialogContent className="max-w-2xl max-h-[80vh] overflow-y-auto">
        <DialogHeader>
          <DialogTitle>Keyboard Shortcuts</DialogTitle>
        </DialogHeader>
        <div className="grid grid-cols-2 gap-6 mt-2">
          {SHORTCUT_GROUPS.map((group) => (
            <div key={group.title}>
              <h3 className="text-sm font-medium text-foreground mb-2">
                {group.title}
              </h3>
              <div className="space-y-1">
                {group.shortcuts.map((shortcut) => (
                  <div
                    key={shortcut.keys}
                    className="flex items-center justify-between text-xs"
                  >
                    <span className="text-muted-foreground">
                      {shortcut.description}
                    </span>
                    <kbd className="inline-flex items-center rounded border border-border bg-muted px-1.5 py-0.5 font-mono text-[10px] text-muted-foreground">
                      {shortcut.keys}
                    </kbd>
                  </div>
                ))}
              </div>
            </div>
          ))}
        </div>
      </DialogContent>
    </Dialog>
  )
}

export default ShortcutsDialog
