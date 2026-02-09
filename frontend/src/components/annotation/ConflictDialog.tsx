import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogFooter,
  DialogHeader,
  DialogTitle,
} from '@/components/ui/Dialog'
import { Button } from '@/components/ui/Button'
import { AlertTriangle } from 'lucide-react'

export interface ConflictDialogProps {
  open: boolean
  onClose: () => void
  sourcePath: string | null
  serverMtime?: string
  localMtime?: string
  onOverwrite: () => void
  onReload: () => void
}

function formatMtime(iso: string | undefined): string {
  if (!iso) return 'unknown'
  try {
    return new Date(iso).toLocaleString()
  } catch {
    return iso
  }
}

export function ConflictDialog({
  open,
  onClose,
  sourcePath,
  serverMtime,
  localMtime,
  onOverwrite,
  onReload,
}: ConflictDialogProps) {
  return (
    <Dialog open={open} onOpenChange={onClose}>
      <DialogContent className="max-w-md">
        <DialogHeader>
          <DialogTitle className="flex items-center gap-2">
            <AlertTriangle className="w-5 h-5 text-amber-400" />
            File Conflict Detected
          </DialogTitle>
          <DialogDescription>
            The annotation file has been modified on disk while you were editing.
          </DialogDescription>
        </DialogHeader>

        <div className="space-y-3 text-sm">
          {sourcePath && (
            <div>
              <span className="text-muted-foreground">File: </span>
              <span className="font-mono text-xs break-all">{sourcePath}</span>
            </div>
          )}
          <div className="grid grid-cols-2 gap-2 bg-muted/50 rounded p-3 text-xs">
            <div>
              <div className="text-muted-foreground mb-1">Your session</div>
              <div>{formatMtime(localMtime)}</div>
            </div>
            <div>
              <div className="text-muted-foreground mb-1">Disk version</div>
              <div>{formatMtime(serverMtime)}</div>
            </div>
          </div>
        </div>

        <DialogFooter className="gap-2 sm:gap-0">
          <Button variant="ghost" size="sm" onClick={onClose}>
            Cancel
          </Button>
          <Button variant="outline" size="sm" onClick={onReload}>
            Reload from Disk
          </Button>
          <Button variant="destructive" size="sm" onClick={onOverwrite}>
            Overwrite with Local
          </Button>
        </DialogFooter>
      </DialogContent>
    </Dialog>
  )
}
