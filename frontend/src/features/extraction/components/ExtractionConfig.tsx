import { useState } from 'react'
import { useQuery } from '@tanstack/react-query'
import {
  User,
  Hand,
  Box,
  Layers,
  HardDrive,
  Settings,
  ChevronDown,
  ChevronLeft,
  ChevronRight,
  CheckCircle,
} from 'lucide-react'
import { Button } from '@/components/ui/Button'
import { Input } from '@/components/ui/Input'
import { Card, CardContent, CardHeader, CardTitle } from '@/components/ui/Card'
import { formatFileSize, cn } from '@/lib/utils'
import * as api from '@/api'
import type { Step3Props } from '../types'

export function ExtractionConfigStep({
  config,
  setConfig,
  outputPath,
  setOutputPath,
  extractionPaths,
  setExtractionPaths,
  dataSourceName,
  selectedCount,
  totalSize,
  onNext,
  onBack,
}: Step3Props) {
  const [showAdvanced, setShowAdvanced] = useState(false)

  // Fetch bundled weights status
  const { data: weightsStatus } = useQuery({
    queryKey: ['weights-status'],
    queryFn: api.getWeightsStatus,
    staleTime: 60000, // Cache for 1 minute
  })

  // Check if bundled weights are available
  const wilorAvailable = !!(
    extractionPaths.wilorCheckpoint ||
    (weightsStatus?.wilor_checkpoint?.exists && weightsStatus?.wilor_detector?.exists)
  )
  const nlfAvailable = !!(
    extractionPaths.nlfCheckpoint ||
    (weightsStatus?.nlf_model?.exists && weightsStatus?.nlf_smplx?.exists)
  )

  return (
    <div className="max-w-4xl mx-auto space-y-6">
      <div>
        <h2 className="text-lg font-semibold mb-1">Configure Extraction</h2>
        <p className="text-sm text-muted-foreground">
          Set output location and choose which features to extract
        </p>
      </div>

      {/* Output Directory */}
      <Card>
        <CardHeader bordered compact>
          <CardTitle className="text-sm flex items-center gap-2">
            <HardDrive className="w-4 h-4" />
            Output Directory
          </CardTitle>
        </CardHeader>
        <CardContent className="p-4">
          <Input
            value={outputPath}
            onChange={(e) => setOutputPath(e.target.value)}
            placeholder={`~/vltk_output/${dataSourceName?.toLowerCase() || 'extraction'}/`}
            className="font-mono"
          />
          <p className="text-xs text-muted-foreground mt-2">
            Features will be saved in subdirectories: /mediapipe/, /wilor/, /nlf/
          </p>
        </CardContent>
      </Card>

      {/* Feature Extraction Options */}
      <Card>
        <CardHeader bordered compact>
          <CardTitle className="text-sm flex items-center gap-2">
            <Layers className="w-4 h-4" />
            Feature Extractors
          </CardTitle>
        </CardHeader>
        <CardContent className="p-4 space-y-4">
          {/* MediaPipe */}
          <ExtractorToggle
            name="MediaPipe"
            description="2D body, hands, and face landmarks"
            icon={<User className="w-5 h-5" />}
            enabled={config.enable_mediapipe || false}
            onToggle={(enabled) => setConfig({ ...config, enable_mediapipe: enabled })}
            available={true}
          >
            <div className="space-y-2 mt-3 ml-10">
              <label className="flex items-center gap-2 text-sm">
                <input
                  type="checkbox"
                  checked={config.mediapipe_hands}
                  onChange={(e) => setConfig({ ...config, mediapipe_hands: e.target.checked })}
                  className="w-4 h-4"
                />
                Hand landmarks (21 pts per hand)
              </label>
              <label className="flex items-center gap-2 text-sm">
                <input
                  type="checkbox"
                  checked={config.mediapipe_face}
                  onChange={(e) => setConfig({ ...config, mediapipe_face: e.target.checked })}
                  className="w-4 h-4"
                />
                Face landmarks (468 pts)
              </label>
            </div>
          </ExtractorToggle>

          {/* WiLoR */}
          <ExtractorToggle
            name="WiLoR"
            description="3D MANO hand mesh reconstruction"
            icon={<Hand className="w-5 h-5" />}
            enabled={config.enable_wilor || false}
            onToggle={(enabled) => setConfig({ ...config, enable_wilor: enabled })}
            available={wilorAvailable}
            unavailableReason="Checkpoint not found - configure in Settings"
          >
            <div className="space-y-2 mt-3 ml-10">
              {weightsStatus?.wilor_checkpoint?.exists && !extractionPaths.wilorCheckpoint && (
                <div className="flex items-center gap-1 text-xs text-green-500">
                  <CheckCircle className="w-3 h-3" />
                  Using bundled weights
                </div>
              )}
              <div>
                <label className="text-xs text-muted-foreground">Custom Checkpoint (optional)</label>
                <Input
                  value={extractionPaths.wilorCheckpoint || ''}
                  onChange={(e) => setExtractionPaths({ wilorCheckpoint: e.target.value })}
                  placeholder="Leave empty to use bundled weights"
                  className="h-8 text-xs font-mono mt-1"
                />
              </div>
            </div>
          </ExtractorToggle>

          {/* NLF */}
          <ExtractorToggle
            name="NLF"
            description="SMPL-X full body mesh estimation"
            icon={<Box className="w-5 h-5" />}
            enabled={config.enable_nlf || false}
            onToggle={(enabled) => setConfig({ ...config, enable_nlf: enabled })}
            available={nlfAvailable}
            unavailableReason="Checkpoint not found - configure in Settings"
          >
            <div className="space-y-2 mt-3 ml-10">
              {weightsStatus?.nlf_model?.exists && !extractionPaths.nlfCheckpoint && (
                <div className="flex items-center gap-1 text-xs text-green-500">
                  <CheckCircle className="w-3 h-3" />
                  Using bundled weights
                </div>
              )}
              <div>
                <label className="text-xs text-muted-foreground">Custom Checkpoint (optional)</label>
                <Input
                  value={extractionPaths.nlfCheckpoint || ''}
                  onChange={(e) => setExtractionPaths({ nlfCheckpoint: e.target.value })}
                  placeholder="Leave empty to use bundled weights"
                  className="h-8 text-xs font-mono mt-1"
                />
              </div>
            </div>
          </ExtractorToggle>

          {/* Segmentation */}
          <ExtractorToggle
            name="Auto-Segmentation"
            description="Detect sign boundaries automatically"
            icon={<Layers className="w-5 h-5" />}
            enabled={config.enable_segmentation || false}
            onToggle={(enabled) => setConfig({ ...config, enable_segmentation: enabled })}
            available={true}
          />
        </CardContent>
      </Card>

      {/* Advanced Options */}
      <Card>
        <CardHeader
          bordered
          compact
          className="cursor-pointer"
          onClick={() => setShowAdvanced(!showAdvanced)}
        >
          <CardTitle className="text-sm flex items-center gap-2">
            <Settings className="w-4 h-4" />
            Advanced Options
            <ChevronDown className={cn('w-4 h-4 ml-auto transition-transform', showAdvanced && 'rotate-180')} />
          </CardTitle>
        </CardHeader>
        {showAdvanced && (
          <CardContent className="p-4">
            <div className="grid grid-cols-2 gap-4">
              <div>
                <label className="text-xs text-muted-foreground uppercase tracking-wide">Device</label>
                <select
                  value={config.device}
                  onChange={(e) => setConfig({ ...config, device: e.target.value })}
                  className="w-full h-9 mt-1 px-3 border rounded bg-background text-sm"
                >
                  <option value="cuda:0">CUDA:0 (GPU)</option>
                  <option value="cuda:1">CUDA:1 (GPU)</option>
                  <option value="cpu">CPU</option>
                </select>
              </div>
              <div>
                <label className="text-xs text-muted-foreground uppercase tracking-wide">Output Format</label>
                <select
                  value={config.output_format}
                  onChange={(e) => setConfig({ ...config, output_format: e.target.value })}
                  className="w-full h-9 mt-1 px-3 border rounded bg-background text-sm"
                >
                  <option value="h5">HDF5 (.h5)</option>
                  <option value="npz">NumPy (.npz)</option>
                </select>
              </div>
              <div>
                <label className="text-xs text-muted-foreground uppercase tracking-wide">Batch Size</label>
                <Input
                  type="number"
                  min={1}
                  max={512}
                  value={config.batch_size}
                  onChange={(e) => {
                    const value = e.target.value
                    // Allow empty string while typing, only parse when there's a value
                    if (value === '') {
                      setConfig({ ...config, batch_size: 1 })
                    } else {
                      const parsed = parseInt(value, 10)
                      if (!isNaN(parsed) && parsed > 0) {
                        setConfig({ ...config, batch_size: Math.min(512, parsed) })
                      }
                    }
                  }}
                  className="mt-1"
                />
              </div>
              <div className="space-y-2 pt-6">
                <label className="flex items-center gap-2 text-sm">
                  <input
                    type="checkbox"
                    checked={config.skip_existing}
                    onChange={(e) => setConfig({ ...config, skip_existing: e.target.checked })}
                    className="w-4 h-4"
                  />
                  Skip existing files
                </label>
                <label className="flex items-center gap-2 text-sm">
                  <input
                    type="checkbox"
                    checked={config.compress}
                    onChange={(e) => setConfig({ ...config, compress: e.target.checked })}
                    className="w-4 h-4"
                  />
                  Enable compression
                </label>
              </div>
            </div>
          </CardContent>
        )}
      </Card>

      {/* Summary */}
      <div className="p-4 bg-muted/30 rounded border">
        <p className="text-sm">
          <span className="font-medium">{selectedCount} videos</span>
          <span className="text-muted-foreground"> ({formatFileSize(totalSize)}) will be processed with </span>
          <span className="font-medium">
            {[
              config.enable_mediapipe && 'MediaPipe',
              config.enable_wilor && 'WiLoR',
              config.enable_nlf && 'NLF',
              config.enable_segmentation && 'Segmentation',
            ].filter(Boolean).join(', ') || 'no extractors selected'}
          </span>
        </p>
      </div>

      {/* Navigation */}
      <div className="flex items-center justify-between pt-4 border-t">
        <Button variant="outline" onClick={onBack}>
          <ChevronLeft className="w-4 h-4 mr-2" />
          Back
        </Button>
        <Button onClick={onNext} disabled={!outputPath}>
          Review & Start
          <ChevronRight className="w-4 h-4 ml-2" />
        </Button>
      </div>
    </div>
  )
}

// Extractor Toggle Component
function ExtractorToggle({
  name,
  description,
  icon,
  enabled,
  onToggle,
  available,
  unavailableReason,
  children,
}: {
  name: string
  description: string
  icon: React.ReactNode
  enabled: boolean
  onToggle: (enabled: boolean) => void
  available: boolean
  unavailableReason?: string
  children?: React.ReactNode
}) {
  return (
    <div className={cn(
      'border rounded p-4 transition-colors',
      enabled ? 'border-primary bg-primary/5' : 'border-border',
      !available && 'opacity-60'
    )}>
      <div className="flex items-start gap-3">
        <div className={cn(
          'w-10 h-10 flex items-center justify-center rounded shrink-0',
          enabled ? 'bg-primary/10 text-primary' : 'bg-muted text-muted-foreground'
        )}>
          {icon}
        </div>
        <div className="flex-1 min-w-0">
          <div className="flex items-center gap-2">
            <span className="font-medium">{name}</span>
            {!available && (
              <span className="px-1.5 py-0.5 bg-yellow-500/10 text-yellow-600 text-xs rounded">
                {unavailableReason || 'Unavailable'}
              </span>
            )}
          </div>
          <p className="text-sm text-muted-foreground">{description}</p>
        </div>
        <input
          type="checkbox"
          checked={enabled}
          onChange={(e) => onToggle(e.target.checked)}
          disabled={!available}
          className="w-5 h-5 mt-1"
        />
      </div>
      {enabled && children}
    </div>
  )
}
