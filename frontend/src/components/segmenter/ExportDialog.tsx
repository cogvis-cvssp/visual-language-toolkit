import * as React from 'react'
import { FileDown, FolderPlus, Layers, AlertCircle, CheckCircle2, Loader2 } from 'lucide-react'
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogFooter,
  DialogHeader,
  DialogTitle,
} from '@/components/ui/Dialog'
import { Button } from '@/components/ui/Button'
import { Input, InputWithLabel } from '@/components/ui/Input'
import {
  useElanExport,
  useElanFileInfo,
  generateTierName,
  generateOutputPath,
  type ElanExportOptions,
  type ElanExportResult,
} from '@/hooks/useElanExport'
import type { Segment } from '@/types'

/**
 * Export mode - create new file or add tier to existing
 */
type ExportMode = 'new_file' | 'add_tier'

/**
 * Props for the ExportDialog component
 */
export interface ExportDialogProps {
  /** Whether the dialog is open */
  open: boolean
  /** Callback when dialog open state changes */
  onOpenChange: (open: boolean) => void
  /** Segments to export */
  segments: Segment[]
  /** Path to source ELAN file (if available, enables "add tier" mode) */
  sourceElanPath?: string
  /** Path to linked video file */
  videoPath?: string
  /** Callback when export succeeds */
  onExportSuccess?: (result: ElanExportResult) => void
  /** Callback when export fails */
  onExportError?: (error: Error) => void
}

/**
 * Dialog for exporting AI segmentation results to ELAN format.
 *
 * Features:
 * - Option to create new ELAN file or add tier to existing
 * - Custom tier naming with timestamp support
 * - Output path selection with auto-generated safe names
 * - Preview of what will be created
 * - Never overwrites source file
 *
 * @example
 * ```tsx
 * <ExportDialog
 *   open={isExportOpen}
 *   onOpenChange={setIsExportOpen}
 *   segments={detectedSegments}
 *   sourceElanPath="/path/to/original.eaf"
 *   videoPath="/path/to/video.mp4"
 *   onExportSuccess={(result) => {
 *     toast.success(`Exported ${result.segmentsAdded} segments to ${result.path}`)
 *   }}
 * />
 * ```
 */
export function ExportDialog({
  open,
  onOpenChange,
  segments,
  sourceElanPath,
  videoPath,
  onExportSuccess,
  onExportError,
}: ExportDialogProps) {
  // Export mode state
  const [mode, setMode] = React.useState<ExportMode>(
    sourceElanPath ? 'add_tier' : 'new_file'
  )

  // Form state
  const [tierName, setTierName] = React.useState(() => generateTierName())
  const [outputPath, setOutputPath] = React.useState(() =>
    sourceElanPath ? generateOutputPath(sourceElanPath) : ''
  )
  const [customSourcePath, setCustomSourcePath] = React.useState(sourceElanPath ?? '')

  // Track if user has manually edited the output path
  const [outputPathManuallyEdited, setOutputPathManuallyEdited] = React.useState(false)

  // Query for existing ELAN file info (when in add_tier mode)
  const { data: elanInfo, isLoading: isLoadingElanInfo, error: elanInfoError } = useElanFileInfo(
    mode === 'add_tier' ? customSourcePath : undefined,
    mode === 'add_tier' && !!customSourcePath
  )

  // Export mutation
  const {
    mutate: exportToElan,
    isPending: isExporting,
    error: exportError,
    isSuccess,
    data: exportResult,
  } = useElanExport({
    onSuccess: (result) => {
      onExportSuccess?.(result)
    },
    onError: (error) => {
      onExportError?.(error)
    },
  })

  // Reset form when dialog opens
  React.useEffect(() => {
    if (open) {
      setMode(sourceElanPath ? 'add_tier' : 'new_file')
      setTierName(generateTierName())
      setCustomSourcePath(sourceElanPath ?? '')
      setOutputPathManuallyEdited(false)
      if (sourceElanPath) {
        setOutputPath(generateOutputPath(sourceElanPath))
      } else {
        setOutputPath('')
      }
    }
  }, [open, sourceElanPath])

  // Auto-update output path when source changes (unless manually edited)
  React.useEffect(() => {
    if (!outputPathManuallyEdited && customSourcePath && mode === 'add_tier') {
      setOutputPath(generateOutputPath(customSourcePath))
    }
  }, [customSourcePath, mode, outputPathManuallyEdited])

  // Handle output path change
  const handleOutputPathChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    setOutputPath(e.target.value)
    setOutputPathManuallyEdited(true)
  }

  // Validation
  const isValid = React.useMemo(() => {
    if (!outputPath.trim()) return false
    if (!tierName.trim()) return false
    if (mode === 'add_tier' && !customSourcePath.trim()) return false
    if (mode === 'add_tier' && customSourcePath === outputPath) return false
    return true
  }, [outputPath, tierName, mode, customSourcePath])

  // Handle export
  const handleExport = () => {
    if (!isValid) return

    const options: ElanExportOptions = {
      segments,
      outputPath: outputPath.trim(),
      tierName: tierName.trim(),
      videoPath,
    }

    if (mode === 'add_tier' && customSourcePath) {
      options.sourceElanPath = customSourcePath.trim()
    }

    exportToElan(options)
  }

  // Regenerate tier name
  const handleRegenerateTierName = () => {
    setTierName(generateTierName())
  }

  return (
    <Dialog open={open} onOpenChange={onOpenChange}>
      <DialogContent className="sm:max-w-[550px]">
        <DialogHeader>
          <DialogTitle className="flex items-center gap-2">
            <FileDown className="h-5 w-5" />
            Export to ELAN
          </DialogTitle>
          <DialogDescription>
            Export {segments.length} AI-detected segment{segments.length !== 1 ? 's' : ''} to ELAN format
          </DialogDescription>
        </DialogHeader>

        {/* Success state */}
        {isSuccess && exportResult && (
          <div className="flex flex-col gap-4 py-4">
            <div className="flex items-center gap-3 p-4 bg-green-500/10 border border-green-500/20 rounded-none">
              <CheckCircle2 className="h-5 w-5 text-green-500" />
              <div className="flex-1">
                <p className="text-sm font-medium text-green-500">Export successful</p>
                <p className="text-xs text-muted-foreground mt-1">
                  {exportResult.segmentsAdded} segments exported to tier "{exportResult.tierName}"
                </p>
              </div>
            </div>
            <div className="text-xs font-mono bg-muted p-2 rounded-none break-all">
              {exportResult.path}
            </div>
            <DialogFooter>
              <Button variant="outline" onClick={() => onOpenChange(false)}>
                Close
              </Button>
            </DialogFooter>
          </div>
        )}

        {/* Form state */}
        {!isSuccess && (
          <>
            <div className="flex flex-col gap-6 py-4">
              {/* Mode selection */}
              <div className="flex flex-col gap-2">
                <label className="text-xs font-medium text-muted-foreground uppercase tracking-wider">
                  Export Mode
                </label>
                <div className="grid grid-cols-2 gap-2">
                  <Button
                    variant={mode === 'new_file' ? 'default' : 'outline'}
                    className="justify-start gap-2"
                    onClick={() => setMode('new_file')}
                  >
                    <FolderPlus className="h-4 w-4" />
                    New ELAN File
                  </Button>
                  <Button
                    variant={mode === 'add_tier' ? 'default' : 'outline'}
                    className="justify-start gap-2"
                    onClick={() => setMode('add_tier')}
                    disabled={!sourceElanPath && !customSourcePath}
                    title={!sourceElanPath ? 'No source ELAN file available' : undefined}
                  >
                    <Layers className="h-4 w-4" />
                    Add to Existing
                  </Button>
                </div>
              </div>

              {/* Source ELAN path (for add_tier mode) */}
              {mode === 'add_tier' && (
                <div className="flex flex-col gap-2">
                  <InputWithLabel
                    label="Source File"
                    labelPosition="top"
                    value={customSourcePath}
                    onChange={(e) => setCustomSourcePath(e.target.value)}
                    placeholder="/path/to/existing.eaf"
                    mono
                    inputSize="sm"
                  />

                  {/* Existing tiers preview */}
                  {isLoadingElanInfo && (
                    <div className="flex items-center gap-2 text-xs text-muted-foreground">
                      <Loader2 className="h-3 w-3 animate-spin" />
                      Loading file info...
                    </div>
                  )}
                  {elanInfo && (
                    <div className="text-xs text-muted-foreground">
                      Existing tiers: {elanInfo.tiers.length > 0 ? elanInfo.tiers.join(', ') : 'none'}
                    </div>
                  )}
                  {elanInfoError && (
                    <div className="flex items-center gap-2 text-xs text-destructive">
                      <AlertCircle className="h-3 w-3" />
                      Could not read file: {(elanInfoError as Error).message}
                    </div>
                  )}
                </div>
              )}

              {/* Tier name */}
              <div className="flex flex-col gap-2">
                <div className="flex items-center justify-between">
                  <label className="text-xs font-medium text-muted-foreground uppercase tracking-wider">
                    Tier Name
                  </label>
                  <Button
                    variant="ghost"
                    size="xs"
                    onClick={handleRegenerateTierName}
                    className="text-xs"
                  >
                    Regenerate
                  </Button>
                </div>
                <Input
                  value={tierName}
                  onChange={(e) => setTierName(e.target.value)}
                  placeholder="AI_Segmentation"
                  mono
                  inputSize="sm"
                />
                {elanInfo?.tiers.includes(tierName) && (
                  <div className="flex items-center gap-2 text-xs text-yellow-500">
                    <AlertCircle className="h-3 w-3" />
                    This tier name already exists (will be auto-renamed)
                  </div>
                )}
              </div>

              {/* Output path */}
              <div className="flex flex-col gap-2">
                <InputWithLabel
                  label="Output Path"
                  labelPosition="top"
                  value={outputPath}
                  onChange={handleOutputPathChange}
                  placeholder="/path/to/output.eaf"
                  mono
                  inputSize="sm"
                />
                {mode === 'add_tier' && customSourcePath === outputPath && (
                  <div className="flex items-center gap-2 text-xs text-destructive">
                    <AlertCircle className="h-3 w-3" />
                    Output path must be different from source (original file is never modified)
                  </div>
                )}
              </div>

              {/* Preview */}
              <div className="flex flex-col gap-2 p-3 bg-muted/50 border border-border">
                <label className="text-xs font-medium text-muted-foreground uppercase tracking-wider">
                  Preview
                </label>
                <div className="text-xs space-y-1">
                  <p>
                    <span className="text-muted-foreground">Mode:</span>{' '}
                    {mode === 'new_file' ? 'Create new ELAN file' : 'Add tier to existing file'}
                  </p>
                  <p>
                    <span className="text-muted-foreground">Tier:</span>{' '}
                    <span className="font-mono">{tierName || '(not specified)'}</span>
                  </p>
                  <p>
                    <span className="text-muted-foreground">Segments:</span> {segments.length}
                  </p>
                  {videoPath && (
                    <p>
                      <span className="text-muted-foreground">Linked video:</span>{' '}
                      <span className="font-mono truncate">{videoPath.split('/').pop()}</span>
                    </p>
                  )}
                </div>
              </div>

              {/* Export error */}
              {exportError && (
                <div className="flex items-center gap-2 p-3 bg-destructive/10 border border-destructive/20 text-destructive text-sm">
                  <AlertCircle className="h-4 w-4 shrink-0" />
                  <span>{(exportError as Error).message}</span>
                </div>
              )}
            </div>

            <DialogFooter>
              <Button variant="outline" onClick={() => onOpenChange(false)} disabled={isExporting}>
                Cancel
              </Button>
              <Button onClick={handleExport} disabled={!isValid || isExporting}>
                {isExporting ? (
                  <>
                    <Loader2 className="h-4 w-4 animate-spin mr-2" />
                    Exporting...
                  </>
                ) : (
                  <>
                    <FileDown className="h-4 w-4 mr-2" />
                    Export
                  </>
                )}
              </Button>
            </DialogFooter>
          </>
        )}
      </DialogContent>
    </Dialog>
  )
}

export default ExportDialog
