import {
  Keyboard, Upload, Brain, BarChart2, FileDown, Loader2, Wand2,
} from 'lucide-react'
import { Button } from '@/components/ui/Button'
import { Tooltip } from '@/components/ui/Tooltip'
import { TierSelector } from '@/components/segmenter'
import { cn } from '@/lib/utils'

interface SegmentModeToolbarProps {
  // Shortcuts
  showShortcutsHelp: boolean
  onToggleShortcuts: () => void
  // Ground truth
  segElanPath: string
  isLoadingGroundTruth: boolean
  onLoadGroundTruth: () => void
  // Tier selector
  availableTiers: Array<{ name: string; count: number }>
  selectedGTTiers: string[]
  onSelectedTiersChange: (tiers: string[]) => void
  // Prediction
  isPredicting: boolean
  segAnglesPath: string
  segHamerPath: string
  onRunPrediction: () => void
  // Evaluation
  isEvaluating: boolean
  groundTruthCount: number
  predictionCount: number
  onEvaluate: () => void
  // Extraction
  needsFeatures: boolean
  isStartingExtraction: boolean
  isExtracting: boolean
  extractionProgress: number
  onExtract: () => void
  // Export
  onExport: () => void
}

export function SegmentModeToolbar({
  showShortcutsHelp, onToggleShortcuts,
  segElanPath, isLoadingGroundTruth, onLoadGroundTruth,
  availableTiers, selectedGTTiers, onSelectedTiersChange,
  isPredicting, segAnglesPath, segHamerPath, onRunPrediction,
  isEvaluating, groundTruthCount, predictionCount, onEvaluate,
  needsFeatures, isStartingExtraction, isExtracting, extractionProgress, onExtract,
  onExport,
}: SegmentModeToolbarProps) {
  return (
    <div className="flex items-center gap-2">
      <Tooltip content="Keyboard shortcuts">
        <Button variant="ghost" size="icon" onClick={onToggleShortcuts} className={cn(showShortcutsHelp && 'bg-muted')}>
          <Keyboard className="w-4 h-4" />
        </Button>
      </Tooltip>

      <Tooltip content="Load ground truth from ELAN file">
        <Button variant="outline" size="sm" onClick={onLoadGroundTruth} disabled={!segElanPath || isLoadingGroundTruth}>
          {isLoadingGroundTruth ? <Loader2 className="w-4 h-4 mr-2 animate-spin" /> : <Upload className="w-4 h-4 mr-2" />}
          Load Ground Truth
        </Button>
      </Tooltip>

      {availableTiers.length > 0 && (
        <TierSelector availableTiers={availableTiers} selectedTiers={selectedGTTiers} onSelectedTiersChange={onSelectedTiersChange} />
      )}

      <Tooltip content="Run AI segmentation prediction">
        <Button variant="outline" size="sm" onClick={onRunPrediction} disabled={isPredicting || (!segAnglesPath && !segHamerPath)}>
          {isPredicting ? <Loader2 className="w-4 h-4 mr-2 animate-spin" /> : <Brain className="w-4 h-4 mr-2" />}
          Predict
        </Button>
      </Tooltip>

      <Tooltip content="Evaluate prediction quality">
        <Button variant="outline" size="sm" onClick={onEvaluate} disabled={isEvaluating || groundTruthCount === 0 || predictionCount === 0}>
          {isEvaluating ? <Loader2 className="w-4 h-4 mr-2 animate-spin" /> : <BarChart2 className="w-4 h-4 mr-2" />}
          Evaluate
        </Button>
      </Tooltip>

      {needsFeatures && (
        <Tooltip content="Extract pose features from video">
          <Button variant="outline" size="sm" onClick={onExtract} disabled={isStartingExtraction || isExtracting}>
            {isStartingExtraction || isExtracting ? <Loader2 className="w-4 h-4 mr-2 animate-spin" /> : <Wand2 className="w-4 h-4 mr-2" />}
            {isExtracting ? `Extracting ${Math.round(extractionProgress)}%` : 'Extract'}
          </Button>
        </Tooltip>
      )}

      <Tooltip content="Export predictions to ELAN">
        <Button variant="default" size="sm" onClick={onExport} disabled={predictionCount === 0} className="shadow-md">
          <FileDown className="w-4 h-4 mr-2" />Export
        </Button>
      </Tooltip>
    </div>
  )
}
