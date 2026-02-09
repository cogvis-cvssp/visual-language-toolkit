import { useCallback, useState } from 'react'
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogFooter,
  DialogHeader,
  DialogTitle,
} from '@/components/ui/Dialog'
import { Button } from '@/components/ui/Button'
import { Save, FileDown } from 'lucide-react'

export interface SaveDialogProps {
  open: boolean
  onClose: () => void
  sourcePath: string | null
  isDirty: boolean
  isSaving: boolean
  onSave: () => void
  onSaveAs: (path: string) => void
}

export function SaveDialog({
  open,
  onClose,
  sourcePath,
  isDirty,
  isSaving,
  onSave,
  onSaveAs,
}: SaveDialogProps) {
  const [saveAsPath, setSaveAsPath] = useState('')
  const [showSaveAs, setShowSaveAs] = useState(false)

  const handleSave = useCallback(() => {
    onSave()
    onClose()
  }, [onSave, onClose])

  const handleSaveAs = useCallback(() => {
    if (!saveAsPath.trim()) return
    onSaveAs(saveAsPath.trim())
    setSaveAsPath('')
    setShowSaveAs(false)
    onClose()
  }, [saveAsPath, onSaveAs, onClose])

  const handleKeyDown = useCallback(
    (e: React.KeyboardEvent) => {
      if (e.key === 'Enter' && saveAsPath.trim()) {
        handleSaveAs()
      }
    },
    [handleSaveAs, saveAsPath],
  )

  return (
    <Dialog open={open} onOpenChange={onClose}>
      <DialogContent className="max-w-md">
        <DialogHeader>
          <DialogTitle>Save Annotations</DialogTitle>
          <DialogDescription>
            Save your annotation changes to file.
          </DialogDescription>
        </DialogHeader>

        <div className="space-y-3 text-sm">
          {sourcePath && (
            <div>
              <span className="text-muted-foreground">Current file: </span>
              <span className="font-mono text-xs break-all">{sourcePath}</span>
            </div>
          )}
          {isDirty && (
            <div className="flex items-center gap-2 text-xs text-amber-400">
              <div className="w-2 h-2 rounded-full bg-amber-400" />
              Unsaved changes
            </div>
          )}
        </div>

        {showSaveAs && (
          <div className="space-y-2">
            <label htmlFor="save-as-path" className="text-xs text-muted-foreground">
              New file path
            </label>
            <input
              id="save-as-path"
              type="text"
              value={saveAsPath}
              onChange={e => setSaveAsPath(e.target.value)}
              onKeyDown={handleKeyDown}
              placeholder="/path/to/annotations.eaf"
              className="w-full bg-muted border border-border rounded px-3 py-2 text-sm font-mono outline-none focus:ring-1 focus:ring-ring"
              autoFocus
            />
          </div>
        )}

        <DialogFooter className="gap-2 sm:gap-0">
          <Button variant="ghost" size="sm" onClick={onClose}>
            Cancel
          </Button>
          {showSaveAs ? (
            <Button
              size="sm"
              onClick={handleSaveAs}
              disabled={!saveAsPath.trim() || isSaving}
            >
              <FileDown className="w-3.5 h-3.5 mr-1.5" />
              {isSaving ? 'Saving...' : 'Save As'}
            </Button>
          ) : (
            <>
              <Button
                variant="outline"
                size="sm"
                onClick={() => setShowSaveAs(true)}
              >
                <FileDown className="w-3.5 h-3.5 mr-1.5" />
                Save As...
              </Button>
              <Button
                size="sm"
                onClick={handleSave}
                disabled={!isDirty || isSaving || !sourcePath}
              >
                <Save className="w-3.5 h-3.5 mr-1.5" />
                {isSaving ? 'Saving...' : 'Save'}
              </Button>
            </>
          )}
        </DialogFooter>
      </DialogContent>
    </Dialog>
  )
}
