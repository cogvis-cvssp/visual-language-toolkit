import { PictureInPicture2 } from 'lucide-react'
import { Button } from '@/components/ui/Button'

interface PiPPlaceholderProps {
  onReturn: () => void
}

/**
 * Placeholder shown in the video panel when the video is floating
 * in Picture-in-Picture mode.
 */
export function PiPPlaceholder({ onReturn }: PiPPlaceholderProps) {
  return (
    <div className="h-full flex items-center justify-center bg-muted/20 border border-dashed border-border">
      <div className="text-center">
        <PictureInPicture2 className="w-8 h-8 mx-auto mb-3 text-muted-foreground" />
        <p className="text-sm text-muted-foreground mb-3">Video is floating</p>
        <Button variant="outline" size="sm" onClick={onReturn}>
          Return to panel
        </Button>
      </div>
    </div>
  )
}
