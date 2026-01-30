import { useState } from 'react'
import { useQuery, useMutation } from '@tanstack/react-query'
import {
  ArrowRight,
  Loader2,
  Play,
  AlertCircle,
  ChevronDown,
  ChevronUp,
  FolderOpen,
} from 'lucide-react'
import { Button } from '@/components/ui/Button'
import { Input } from '@/components/ui/Input'
import { Card, CardContent, CardHeader, CardTitle } from '@/components/ui/Card'
import { useAppStore } from '@/stores/appStore'
import * as api from '@/api'
import { cn } from '@/lib/utils'
import type { ExtractionPlan, ExtractionStep } from '@/types'

interface ExtractionPlanPreviewProps {
  datasetName: string
  targetFeatures: string[]
  onClose: () => void
  onJobStarted?: (jobId: string) => void
}

// Feature colors for visualization
const FEATURE_COLORS: Record<string, string> = {
  mediapipe: 'bg-blue-500',
  wilor: 'bg-purple-500',
  smpl: 'bg-pink-500',
  angles: 'bg-orange-500',
  hamer: 'bg-cyan-500',
  segments: 'bg-green-500',
}

export function ExtractionPlanPreview({
  datasetName,
  targetFeatures,
  onClose,
  onJobStarted,
}: ExtractionPlanPreviewProps) {
  const { addNotification } = useAppStore()
  const [outputPath, setOutputPath] = useState('')
  const [showSampleIds, setShowSampleIds] = useState<Record<number, boolean>>({})

  // Fetch extraction plan
  const planQuery = useQuery({
    queryKey: ['extractionPlan', datasetName, targetFeatures],
    queryFn: () => api.getExtractionPlan(datasetName, targetFeatures),
  })

  // Start extraction mutation
  const startMutation = useMutation({
    mutationFn: () =>
      api.startFeatureExtraction(datasetName, {
        target_features: targetFeatures,
        output_path: outputPath,
        mode: 'fill_missing',
      }),
    onSuccess: (result) => {
      addNotification('success', `Started extraction job ${result.job_id}`)
      onJobStarted?.(result.job_id)
      onClose()
    },
    onError: (error: Error) => {
      addNotification('error', error.message, { title: 'Extraction Failed' })
    },
  })

  const toggleShowSamples = (stepOrder: number) => {
    setShowSampleIds((prev) => ({
      ...prev,
      [stepOrder]: !prev[stepOrder],
    }))
  }

  const renderDependencyGraph = (plan: ExtractionPlan) => {
    // Simple visualization of the dependency chain
    return (
      <div className="flex items-center gap-2 flex-wrap mb-4 p-3 bg-muted/50">
        {plan.steps.map((step, i) => (
          <div key={step.order} className="flex items-center gap-2">
            <div
              className={cn(
                'px-2 py-1 text-[10px] font-mono text-white',
                FEATURE_COLORS[step.feature_type] || 'bg-gray-500'
              )}
            >
              {step.feature_type}
            </div>
            {i < plan.steps.length - 1 && (
              <ArrowRight className="w-3 h-3 text-muted-foreground" />
            )}
          </div>
        ))}
      </div>
    )
  }

  const renderStep = (step: ExtractionStep) => {
    const isExpanded = showSampleIds[step.order] || false

    return (
      <div key={step.order} className="border">
        <div
          className="flex items-center justify-between p-3 cursor-pointer hover:bg-muted/50"
          onClick={() => toggleShowSamples(step.order)}
        >
          <div className="flex items-center gap-3">
            <div
              className={cn(
                'w-6 h-6 flex items-center justify-center text-white text-xs font-mono',
                FEATURE_COLORS[step.feature_type] || 'bg-gray-500'
              )}
            >
              {step.order}
            </div>
            <div>
              <p className="font-mono text-xs font-medium">{step.feature_type}</p>
              <p className="text-[10px] text-muted-foreground">
                {step.is_extraction ? 'Extract from video' : 'Compute from features'}
              </p>
            </div>
          </div>

          <div className="flex items-center gap-3">
            <span className="text-xs font-mono text-muted-foreground">
              {step.sample_count} samples
            </span>
            {isExpanded ? (
              <ChevronUp className="w-4 h-4 text-muted-foreground" />
            ) : (
              <ChevronDown className="w-4 h-4 text-muted-foreground" />
            )}
          </div>
        </div>

        {step.depends_on.length > 0 && (
          <div className="px-3 pb-2 text-[10px] text-muted-foreground">
            Depends on: {step.depends_on.join(', ')}
          </div>
        )}

        {isExpanded && (
          <div className="border-t p-3 bg-muted/30 max-h-40 overflow-y-auto">
            <div className="flex flex-wrap gap-1">
              {step.sample_ids.map((id) => (
                <span
                  key={id}
                  className="px-1.5 py-0.5 bg-muted text-[10px] font-mono"
                >
                  {id}
                </span>
              ))}
              {step.sample_count > step.sample_ids.length && (
                <span className="px-1.5 py-0.5 text-[10px] text-muted-foreground">
                  +{step.sample_count - step.sample_ids.length} more
                </span>
              )}
            </div>
          </div>
        )}
      </div>
    )
  }

  if (planQuery.isLoading) {
    return (
      <Card variant="technical">
        <CardContent className="p-8 text-center">
          <Loader2 className="w-6 h-6 mx-auto animate-spin text-primary" />
          <p className="text-xs text-muted-foreground mt-2">Calculating extraction plan...</p>
        </CardContent>
      </Card>
    )
  }

  if (planQuery.error) {
    return (
      <Card variant="technical">
        <CardContent className="p-8 text-center">
          <AlertCircle className="w-6 h-6 mx-auto text-red-500" />
          <p className="text-xs text-red-400 mt-2">
            {(planQuery.error as Error).message}
          </p>
          <Button variant="outline" size="sm" onClick={onClose} className="mt-4">
            Close
          </Button>
        </CardContent>
      </Card>
    )
  }

  const plan = planQuery.data

  if (!plan || plan.steps.length === 0) {
    return (
      <Card variant="technical">
        <CardContent className="p-8 text-center">
          <AlertCircle className="w-6 h-6 mx-auto text-green-500" />
          <p className="text-xs text-muted-foreground mt-2">
            All requested features are already available!
          </p>
          <Button variant="outline" size="sm" onClick={onClose} className="mt-4">
            Close
          </Button>
        </CardContent>
      </Card>
    )
  }

  return (
    <Card variant="technical" className="max-w-2xl">
      <CardHeader className="py-3 px-4 border-b">
        <CardTitle className="text-sm font-mono">EXTRACTION PLAN</CardTitle>
      </CardHeader>

      <CardContent className="p-4 space-y-4">
        {/* Summary */}
        <div className="flex items-center justify-between p-3 bg-muted/50">
          <div>
            <p className="text-xs font-medium">Target Features</p>
            <p className="text-[10px] text-muted-foreground">
              {plan.target_features.join(', ')}
            </p>
          </div>
          <div className="text-right">
            <p className="text-xs font-mono text-primary">{plan.total_extractions}</p>
            <p className="text-[10px] text-muted-foreground">total operations</p>
          </div>
        </div>

        {/* Dependency graph */}
        <div>
          <p className="text-[10px] font-mono text-muted-foreground mb-2">DEPENDENCY CHAIN</p>
          {renderDependencyGraph(plan)}
        </div>

        {/* Steps */}
        <div>
          <p className="text-[10px] font-mono text-muted-foreground mb-2">EXTRACTION STEPS</p>
          <div className="space-y-2">
            {plan.steps.map(renderStep)}
          </div>
        </div>

        {/* Output path */}
        <div>
          <label className="text-[10px] font-mono text-muted-foreground block mb-1">
            OUTPUT_PATH <span className="text-primary">*</span>
          </label>
          <div className="flex gap-2">
            <Input
              value={outputPath}
              onChange={(e) => setOutputPath(e.target.value)}
              placeholder="/path/to/output/features"
              className="font-mono text-xs flex-1"
            />
            <Button variant="tool" size="sm" disabled>
              <FolderOpen className="w-3 h-3" />
            </Button>
          </div>
          <p className="text-[10px] text-muted-foreground mt-1">
            Directory where extracted features will be saved
          </p>
        </div>

        {/* Actions */}
        <div className="flex justify-between pt-4 border-t">
          <Button variant="outline" size="sm" onClick={onClose}>
            Cancel
          </Button>
          <Button
            size="sm"
            onClick={() => startMutation.mutate()}
            disabled={!outputPath.trim() || startMutation.isPending}
          >
            {startMutation.isPending ? (
              <Loader2 className="w-3 h-3 animate-spin" />
            ) : (
              <>
                <Play className="w-3 h-3 mr-1" />
                Start Extraction
              </>
            )}
          </Button>
        </div>
      </CardContent>
    </Card>
  )
}
