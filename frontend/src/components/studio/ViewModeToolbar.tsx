import {
  Eye, EyeOff, Layers, FileText,
  Grid3X3, Box,
} from 'lucide-react'
import { Button } from '@/components/ui/Button'
import { Tooltip } from '@/components/ui/Tooltip'
import { cn } from '@/lib/utils'

// Re-export for use in parent components
export type PoseViewMode = '2d' | '3d' | 'mesh'

interface ViewModeOption {
  id: PoseViewMode
  label: string
  icon: React.ComponentType<{ className?: string }>
  requiresFeatures: boolean
}

const VIEW_MODES: ViewModeOption[] = [
  { id: '2d', label: '2D', icon: Grid3X3, requiresFeatures: false },
  { id: '3d', label: '3D', icon: Box, requiresFeatures: true },
  { id: 'mesh', label: 'Mesh', icon: Layers, requiresFeatures: true },
]

interface ViewModeToolbarProps {
  // Feature toggles
  hasPoseFeatures: boolean
  hasSegmentFeatures: boolean
  hasAnnotations: boolean
  has3DFeatures: boolean
  showPoseOverlay: boolean
  showSegments: boolean
  showAnnotations: boolean
  onTogglePoseOverlay: () => void
  onToggleSegments: () => void
  onToggleAnnotations: () => void
  // View mode
  poseViewMode: PoseViewMode
  onPoseViewModeChange: (mode: PoseViewMode) => void
}

export function ViewModeToolbar({
  hasPoseFeatures, hasSegmentFeatures, hasAnnotations, has3DFeatures,
  showPoseOverlay, showSegments, showAnnotations,
  onTogglePoseOverlay, onToggleSegments, onToggleAnnotations,
  poseViewMode, onPoseViewModeChange,
}: ViewModeToolbarProps) {
  return (
    <>
      {/* Feature toggles */}
      <div className="flex items-center gap-1">
        <Tooltip content={hasPoseFeatures ? 'Toggle landmarks overlay' : 'Extract poses first'}>
          <Button variant={showPoseOverlay ? 'default' : 'outline'} size="sm" onClick={onTogglePoseOverlay} disabled={!hasPoseFeatures} className="text-sm">
            {showPoseOverlay ? <Eye className="w-4 h-4 mr-1" /> : <EyeOff className="w-4 h-4 mr-1" />}
            Landmarks
          </Button>
        </Tooltip>
        <Tooltip content={hasSegmentFeatures ? 'Toggle segments' : 'Extract segments first'}>
          <Button variant={showSegments ? 'default' : 'outline'} size="sm" onClick={onToggleSegments} disabled={!hasSegmentFeatures} className="text-sm">
            <Layers className="w-4 h-4 mr-1" />
            Segments
          </Button>
        </Tooltip>
        <Tooltip content={hasAnnotations ? 'Toggle ELAN annotations' : 'No annotation file paired'}>
          <Button variant={showAnnotations ? 'default' : 'outline'} size="sm" onClick={onToggleAnnotations} disabled={!hasAnnotations} className="text-sm">
            <FileText className="w-4 h-4 mr-1" />
            Annotations
          </Button>
        </Tooltip>
      </div>

      {/* View mode selector */}
      <div className="flex items-center gap-0.5 bg-muted p-0.5">
        {VIEW_MODES.map((vm) => {
          const Icon = vm.icon
          const disabled = vm.requiresFeatures && !has3DFeatures
          return (
            <Tooltip key={vm.id} content={disabled ? 'Extract WiLoR/NLF first' : `${vm.label} view`}>
              <button
                className={cn('px-2 py-1 text-xs font-mono transition-colors', poseViewMode === vm.id ? 'bg-background text-foreground' : 'text-muted-foreground hover:text-foreground', disabled && 'opacity-50 cursor-not-allowed')}
                onClick={() => !disabled && onPoseViewModeChange(vm.id)}
                disabled={disabled}
              >
                <Icon className="w-3 h-3 inline mr-1" />{vm.label}
              </button>
            </Tooltip>
          )
        })}
      </div>
    </>
  )
}
