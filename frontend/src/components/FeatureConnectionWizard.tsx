import { useState, useEffect } from 'react'
import { useMutation, useQuery } from '@tanstack/react-query'
import {
  FolderOpen,
  ChevronRight,
  ChevronLeft,
  Check,
  Loader2,
  Database,
  AlertCircle,
  Layers,
  Scan,
} from 'lucide-react'
import { Button } from '@/components/ui/Button'
import { Input } from '@/components/ui/Input'
import { Card, CardContent, CardHeader, CardTitle } from '@/components/ui/Card'
import { useAppStore } from '@/stores/appStore'
import * as api from '@/api'
import { cn } from '@/lib/utils'
import type { FeatureSource, FeatureConnectionConfig, NamingPatternDetection } from '@/types'

interface FeatureConnectionWizardProps {
  datasetName: string
  onComplete: (config: FeatureConnectionConfig) => void
  onCancel: () => void
}

type WizardStep = 'path' | 'pattern' | 'scan' | 'review' | 'connecting'

// Common feature types
const FEATURE_TYPES = [
  { id: 'wilor', name: 'WiLoR', description: 'MANO hand parameters' },
  { id: 'smpl', name: 'SMPL-X', description: 'Full body mesh' },
  { id: 'mediapipe', name: 'MediaPipe', description: '2D body/hand keypoints' },
  { id: 'angles', name: 'Angles', description: 'Joint angle features' },
  { id: 'hamer', name: 'HaMeR', description: 'Hand features from MANO' },
  { id: 'segments', name: 'Segments', description: 'Sign boundaries' },
]

export function FeatureConnectionWizard({
  datasetName,
  onComplete,
  onCancel,
}: FeatureConnectionWizardProps) {
  const { addNotification } = useAppStore()

  // Form state
  const [step, setStep] = useState<WizardStep>('path')
  const [sourcePath, setSourcePath] = useState('')
  const [selectedFeatureTypes, setSelectedFeatureTypes] = useState<string[]>([])
  const [namingPattern, setNamingPattern] = useState('{sample_id}_{feature_type}.h5')
  const [detectedPatterns, setDetectedPatterns] = useState<NamingPatternDetection[]>([])
  const [scanJobId, setScanJobId] = useState<string | null>(null)
  const [scanProgress, setScanProgress] = useState(0)

  // Validation errors
  const [errors, setErrors] = useState<Record<string, string>>({})

  // Detect patterns query
  const detectPatternsQuery = useQuery({
    queryKey: ['detectPatterns', sourcePath],
    queryFn: () => api.detectNamingPatterns(sourcePath),
    enabled: false, // Manual trigger
  })

  // Connect mutation
  const connectMutation = useMutation({
    mutationFn: (sources: FeatureSource[]) =>
      api.connectFeatures(datasetName, { sources }),
    onSuccess: (config) => {
      addNotification('success', `Connected features for "${datasetName}"`)
      onComplete(config)
    },
    onError: (error: Error) => {
      addNotification('error', error.message, { title: 'Connection Failed' })
      setStep('path')
    },
  })

  // Start scan mutation
  const startScanMutation = useMutation({
    mutationFn: () => api.startFeatureScan(datasetName, {
      feature_types: selectedFeatureTypes.length > 0 ? selectedFeatureTypes : null,
    }),
    onSuccess: (job) => {
      setScanJobId(job.job_id)
      setScanProgress(0)
    },
    onError: (error: Error) => {
      addNotification('error', error.message, { title: 'Scan Failed' })
    },
  })

  // Poll scan status
  const scanStatusQuery = useQuery({
    queryKey: ['scanStatus', datasetName, scanJobId],
    queryFn: () => api.getFeatureScanStatus(datasetName, scanJobId!),
    enabled: !!scanJobId && step === 'scan',
    refetchInterval: (query) => {
      const data = query.state.data
      if (data?.status === 'completed' || data?.status === 'failed') {
        return false
      }
      return 1000 // Poll every second
    },
  })

  // Update progress and handle completion
  useEffect(() => {
    if (scanStatusQuery.data) {
      setScanProgress(scanStatusQuery.data.progress)
      if (scanStatusQuery.data.status === 'completed') {
        setStep('review')
      } else if (scanStatusQuery.data.status === 'failed') {
        addNotification('error', scanStatusQuery.data.error || 'Scan failed')
        setStep('pattern')
      }
    }
  }, [scanStatusQuery.data, addNotification])

  const validatePath = (): boolean => {
    const newErrors: Record<string, string> = {}

    if (!sourcePath.trim()) {
      newErrors.sourcePath = 'Feature directory path is required'
    } else if (!sourcePath.startsWith('/')) {
      newErrors.sourcePath = 'Must be an absolute path'
    }

    setErrors(newErrors)
    return Object.keys(newErrors).length === 0
  }

  const handleDetectPatterns = async () => {
    if (!validatePath()) return

    try {
      const patterns = await detectPatternsQuery.refetch()
      if (patterns.data && patterns.data.length > 0) {
        setDetectedPatterns(patterns.data)
        // Auto-select the most common pattern
        setNamingPattern(patterns.data[0].pattern)
      }
    } catch {
      // Error handled by query
    }
  }

  const handleNext = () => {
    if (step === 'path') {
      if (validatePath()) {
        handleDetectPatterns()
        setStep('pattern')
      }
    } else if (step === 'pattern') {
      // First connect the features
      setStep('connecting')
      const source: FeatureSource = {
        path: sourcePath,
        feature_types: selectedFeatureTypes.length > 0 ? selectedFeatureTypes : FEATURE_TYPES.map(f => f.id),
        naming_pattern: namingPattern,
      }
      connectMutation.mutate([source])
    } else if (step === 'connecting') {
      // After connecting, start scan
      setStep('scan')
      startScanMutation.mutate()
    }
  }

  const handleBack = () => {
    if (step === 'pattern') setStep('path')
    else if (step === 'scan') setStep('pattern')
    else if (step === 'review') setStep('scan')
  }

  const toggleFeatureType = (featureType: string) => {
    setSelectedFeatureTypes(prev =>
      prev.includes(featureType)
        ? prev.filter(f => f !== featureType)
        : [...prev, featureType]
    )
  }

  const renderStepIndicator = () => {
    const steps: { key: WizardStep; label: string }[] = [
      { key: 'path', label: 'Path' },
      { key: 'pattern', label: 'Pattern' },
      { key: 'scan', label: 'Scan' },
      { key: 'review', label: 'Review' },
    ]

    return (
      <div className="flex items-center justify-center gap-2 mb-6">
        {steps.map((s, i) => {
          const currentIndex = steps.findIndex(x => x.key === step)
          const connectingIndex = step === 'connecting' ? 1 : -1 // After pattern step
          const isActive = step === s.key || (step === 'connecting' && i === 1)
          const isPast = currentIndex > i || connectingIndex > i

          return (
            <div key={s.key} className="flex items-center">
              <div
                className={cn(
                  'w-6 h-6 flex items-center justify-center text-xs font-mono',
                  isActive
                    ? 'bg-primary text-primary-foreground'
                    : isPast
                      ? 'bg-green-500 text-white'
                      : 'bg-muted text-muted-foreground'
                )}
              >
                {isPast && !isActive ? <Check className="w-3 h-3" /> : i + 1}
              </div>
              <span
                className={cn(
                  'ml-2 text-xs font-mono',
                  isActive ? 'text-foreground' : 'text-muted-foreground'
                )}
              >
                {s.label}
              </span>
              {i < steps.length - 1 && (
                <ChevronRight className="w-4 h-4 mx-2 text-muted-foreground" />
              )}
            </div>
          )
        })}
      </div>
    )
  }

  const renderPathStep = () => (
    <div className="space-y-4">
      <div>
        <label className="text-[10px] font-mono text-muted-foreground block mb-1">
          FEATURE_SOURCE_PATH <span className="text-primary">*</span>
        </label>
        <div className="flex gap-2">
          <Input
            value={sourcePath}
            onChange={(e) => setSourcePath(e.target.value)}
            placeholder="/vol/research/SignFeaturePool/features2/BSLCP2"
            className={cn('font-mono text-xs flex-1', errors.sourcePath && 'border-red-500')}
            autoFocus
          />
          <Button variant="tool" size="sm" disabled>
            <FolderOpen className="w-3 h-3" />
          </Button>
        </div>
        {errors.sourcePath && (
          <p className="text-[10px] text-red-500 mt-1 flex items-center gap-1">
            <AlertCircle className="w-3 h-3" />
            {errors.sourcePath}
          </p>
        )}
        <p className="text-[10px] text-muted-foreground mt-1">
          Directory containing pre-extracted feature files (.h5, .pt)
        </p>
      </div>

      <div>
        <label className="text-[10px] font-mono text-muted-foreground block mb-2">
          FEATURE_TYPES <span className="text-muted-foreground">(optional filter)</span>
        </label>
        <div className="grid grid-cols-2 gap-2">
          {FEATURE_TYPES.map((ft) => (
            <button
              key={ft.id}
              onClick={() => toggleFeatureType(ft.id)}
              className={cn(
                'p-2 text-left border transition-colors',
                selectedFeatureTypes.includes(ft.id)
                  ? 'border-primary bg-primary/10'
                  : 'border-border hover:border-primary/50'
              )}
            >
              <p className="font-mono text-xs">{ft.name}</p>
              <p className="text-[10px] text-muted-foreground">{ft.description}</p>
            </button>
          ))}
        </div>
        <p className="text-[10px] text-muted-foreground mt-2">
          Leave empty to scan for all feature types
        </p>
      </div>
    </div>
  )

  const renderPatternStep = () => (
    <div className="space-y-4">
      <div>
        <label className="text-[10px] font-mono text-muted-foreground block mb-1">
          NAMING_PATTERN
        </label>
        <Input
          value={namingPattern}
          onChange={(e) => setNamingPattern(e.target.value)}
          placeholder="{sample_id}_{feature_type}.h5"
          className="font-mono text-xs"
        />
        <p className="text-[10px] text-muted-foreground mt-1">
          Pattern for matching sample IDs to files
        </p>
      </div>

      {detectPatternsQuery.isPending && (
        <div className="flex items-center gap-2 text-xs text-muted-foreground">
          <Loader2 className="w-3 h-3 animate-spin" />
          Detecting patterns...
        </div>
      )}

      {detectedPatterns.length > 0 && (
        <div>
          <label className="text-[10px] font-mono text-muted-foreground block mb-2">
            DETECTED_PATTERNS
          </label>
          <div className="space-y-2">
            {detectedPatterns.map((pattern, i) => (
              <button
                key={i}
                onClick={() => setNamingPattern(pattern.pattern)}
                className={cn(
                  'w-full p-2 text-left border transition-colors',
                  namingPattern === pattern.pattern
                    ? 'border-primary bg-primary/10'
                    : 'border-border hover:border-primary/50'
                )}
              >
                <div className="flex justify-between items-center">
                  <code className="font-mono text-xs">{pattern.pattern}</code>
                  <span className="text-[10px] text-muted-foreground">
                    {pattern.count} files
                  </span>
                </div>
                <p className="text-[10px] text-muted-foreground mt-1">
                  Example: {pattern.example}
                </p>
              </button>
            ))}
          </div>
        </div>
      )}
    </div>
  )

  const renderScanStep = () => (
    <div className="py-8 text-center">
      <Scan className="w-8 h-8 mx-auto mb-4 text-primary animate-pulse" />
      <p className="font-mono text-sm">Scanning for features...</p>
      <div className="mt-4 mx-auto max-w-xs">
        <div className="h-2 bg-muted overflow-hidden">
          <div
            className="h-full bg-primary transition-all duration-300"
            style={{ width: `${scanProgress}%` }}
          />
        </div>
        <p className="text-[10px] text-muted-foreground mt-2">
          {scanProgress}% complete
        </p>
      </div>
      {scanStatusQuery.data && (
        <p className="text-xs text-muted-foreground mt-4">
          Scanned {scanStatusQuery.data.scanned_samples} / {scanStatusQuery.data.total_samples} samples
        </p>
      )}
    </div>
  )

  const renderReviewStep = () => (
    <div className="space-y-4">
      <div className="technical-panel p-4">
        <h4 className="font-mono text-xs font-medium mb-3">SCAN COMPLETE</h4>

        <div className="space-y-3">
          <div className="flex items-center gap-3">
            <Database className="w-4 h-4 text-primary" />
            <div>
              <p className="font-mono text-xs">{datasetName}</p>
              <p className="text-[10px] text-muted-foreground">Dataset</p>
            </div>
          </div>

          <div className="flex items-start gap-3">
            <Layers className="w-4 h-4 text-green-500 mt-0.5" />
            <div>
              <p className="font-mono text-xs break-all">{sourcePath}</p>
              <p className="text-[10px] text-muted-foreground">Feature source</p>
            </div>
          </div>

          {scanStatusQuery.data && (
            <div className="mt-4 pt-3 border-t">
              <p className="text-xs">
                <span className="text-green-500 font-mono">
                  {scanStatusQuery.data.scanned_samples}
                </span>
                {' '}samples scanned
              </p>
            </div>
          )}
        </div>
      </div>

      <p className="text-xs text-muted-foreground">
        Feature connection complete. You can now view features in the Datasets page.
      </p>
    </div>
  )

  const renderConnectingStep = () => (
    <div className="py-8 text-center">
      <Loader2 className="w-8 h-8 mx-auto mb-4 animate-spin text-primary" />
      <p className="font-mono text-sm">Connecting features...</p>
      <p className="text-xs text-muted-foreground mt-1">
        Saving configuration
      </p>
    </div>
  )

  return (
    <Card variant="technical" className="max-w-lg mx-auto">
      <CardHeader className="py-3 px-4 border-b">
        <CardTitle className="text-sm font-mono flex items-center gap-2">
          <Layers className="w-4 h-4 text-primary" />
          CONNECT FEATURES - {datasetName}
        </CardTitle>
      </CardHeader>

      <CardContent className="p-4">
        {renderStepIndicator()}

        {step === 'path' && renderPathStep()}
        {step === 'pattern' && renderPatternStep()}
        {step === 'scan' && renderScanStep()}
        {step === 'review' && renderReviewStep()}
        {step === 'connecting' && renderConnectingStep()}

        {/* Navigation buttons */}
        {step !== 'scan' && step !== 'connecting' && (
          <div className="flex justify-between mt-6 pt-4 border-t">
            <Button variant="outline" size="sm" onClick={step === 'path' ? onCancel : handleBack}>
              <ChevronLeft className="w-3 h-3 mr-1" />
              {step === 'path' ? 'Cancel' : 'Back'}
            </Button>

            {step === 'review' ? (
              <Button size="sm" onClick={() => onComplete(connectMutation.data!)}>
                Done
                <Check className="w-3 h-3 ml-1" />
              </Button>
            ) : (
              <Button size="sm" onClick={handleNext} disabled={detectPatternsQuery.isPending}>
                {detectPatternsQuery.isPending ? (
                  <Loader2 className="w-3 h-3 animate-spin" />
                ) : (
                  <>
                    Next
                    <ChevronRight className="w-3 h-3 ml-1" />
                  </>
                )}
              </Button>
            )}
          </div>
        )}
      </CardContent>
    </Card>
  )
}
