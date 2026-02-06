import { useState } from 'react'
import { useMutation } from '@tanstack/react-query'
import {
  FolderOpen,
  ChevronRight,
  ChevronLeft,
  Check,
  Loader2,
  Video,
  FileText,
  Database,
  Globe,
  AlertCircle,
} from 'lucide-react'
import { Button } from '@/components/ui/Button'
import { Input } from '@/components/ui/Input'
import { Card, CardContent, CardHeader, CardTitle } from '@/components/ui/Card'
import { useAppStore } from '@/stores/appStore'
import * as api from '@/api'
import { cn } from '@/lib/utils'

interface DatasetConnectionWizardProps {
  onComplete: (connection: api.DatasetConnection) => void
  onCancel: () => void
  initialName?: string
}

type WizardStep = 'name' | 'paths' | 'preview' | 'connecting'

const LANGUAGES = [
  { code: 'asl', name: 'American Sign Language' },
  { code: 'bsl', name: 'British Sign Language' },
  { code: 'csl', name: 'Chinese Sign Language' },
  { code: 'dgs', name: 'Deutsche Gebardensprache' },
  { code: 'ngt', name: 'Nederlandse Gebarentaal' },
  { code: 'lsf', name: 'Langue des Signes Francaise' },
  { code: 'other', name: 'Other' },
]

// Known dataset paths on the research network
// Note: These must match the paths in vltk/config.py and dataset loaders
const DATASET_PATHS: Record<string, { video?: string; annotation?: string; feature?: string; language?: string }> = {
  wlasl: {
    video: '/vol/research/datasets/singlevideo/wlasl2',
    language: 'asl',
  },
  how2sign: {
    video: '/vol/research/datasets/multiview/how2sign',
    language: 'asl',
  },
  phoenix: {
    video: '/vol/research/datasets/singlevideo/phoenix',
    language: 'dgs',
  },
  bobsl: {
    video: '/vol/research/datasets/mixedmode/BOBSL',
    language: 'bsl',
  },
  bslcp: {
    // BSLCP uses uppercase folder name on research network
    video: '/vol/research/datasets/multiview/BSLCP',
    language: 'bsl',
  },
  'csl-daily': {
    video: '/vol/research/datasets/singlevideo/csl-daily',
    language: 'csl',
  },
  'asl-citizen': {
    video: '/vol/research/datasets/singlevideo/ASL_Citizen',
    language: 'asl',
  },
}

export function DatasetConnectionWizard({
  onComplete,
  onCancel,
  initialName,
}: DatasetConnectionWizardProps) {
  const { addNotification } = useAppStore()

  // Check for known dataset paths
  const knownPaths = initialName ? DATASET_PATHS[initialName.toLowerCase()] : undefined

  // Form state - start at paths step if we have an initial name
  const [step, setStep] = useState<WizardStep>(initialName ? 'paths' : 'name')
  const [name, setName] = useState(initialName || '')
  const [language, setLanguage] = useState(knownPaths?.language || 'other')
  const [videoRoot, setVideoRoot] = useState(knownPaths?.video || '')
  const [annotationRoot, setAnnotationRoot] = useState(knownPaths?.annotation || '')
  const [featureRoot, setFeatureRoot] = useState(knownPaths?.feature || '')

  // Validation errors
  const [errors, setErrors] = useState<Record<string, string>>({})

  // Connect mutation
  const connectMutation = useMutation({
    mutationFn: (request: api.ConnectDatasetRequest) => api.connectDataset(request),
    onSuccess: async (response) => {
      addNotification('success', `Connected "${name}" with ${response.video_count} videos`)

      // Fetch the full connection details
      const connections = await api.listDatasetConnections()
      const connection = connections[name]
      if (connection) {
        onComplete(connection)
      }
    },
    onError: (error: Error) => {
      addNotification('error', error.message, { title: 'Connection Failed' })
      setStep('paths')
    },
  })

  const validateName = (): boolean => {
    const newErrors: Record<string, string> = {}

    if (!name.trim()) {
      newErrors.name = 'Dataset name is required'
    } else if (!/^[a-zA-Z0-9_-]+$/.test(name)) {
      newErrors.name = 'Name can only contain letters, numbers, hyphens, and underscores'
    }

    setErrors(newErrors)
    return Object.keys(newErrors).length === 0
  }

  const validatePaths = (): boolean => {
    const newErrors: Record<string, string> = {}

    if (!videoRoot.trim()) {
      newErrors.videoRoot = 'Video directory is required'
    } else if (!videoRoot.startsWith('/')) {
      newErrors.videoRoot = 'Must be an absolute path'
    }

    if (annotationRoot && !annotationRoot.startsWith('/')) {
      newErrors.annotationRoot = 'Must be an absolute path'
    }

    if (featureRoot && !featureRoot.startsWith('/')) {
      newErrors.featureRoot = 'Must be an absolute path'
    }

    setErrors(newErrors)
    return Object.keys(newErrors).length === 0
  }

  const handleNext = () => {
    if (step === 'name' && validateName()) {
      setStep('paths')
    } else if (step === 'paths' && validatePaths()) {
      setStep('preview')
    } else if (step === 'preview') {
      setStep('connecting')
      connectMutation.mutate({
        name,
        language,
        video_root: videoRoot,
        annotation_root: annotationRoot || null,
        feature_root: featureRoot || null,
      })
    }
  }

  const handleBack = () => {
    if (step === 'paths') setStep('name')
    else if (step === 'preview') setStep('paths')
  }

  const renderStepIndicator = () => {
    const steps: { key: WizardStep; label: string }[] = [
      { key: 'name', label: 'Name' },
      { key: 'paths', label: 'Paths' },
      { key: 'preview', label: 'Preview' },
    ]

    return (
      <div className="flex items-center justify-center gap-2 mb-6">
        {steps.map((s, i) => {
          const isActive = step === s.key || (step === 'connecting' && s.key === 'preview')
          const isPast =
            steps.findIndex((x) => x.key === step) > i ||
            (step === 'connecting' && i < steps.length)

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

  const renderNameStep = () => (
    <div className="space-y-4">
      <div>
        <label className="text-[10px] font-mono text-muted-foreground block mb-1">
          DATASET_NAME
        </label>
        <Input
          value={name}
          onChange={(e) => setName(e.target.value)}
          placeholder="my_dataset"
          className={cn('font-mono text-xs', errors.name && 'border-red-500')}
          autoFocus
        />
        {errors.name && (
          <p className="text-[10px] text-red-500 mt-1 flex items-center gap-1">
            <AlertCircle className="w-3 h-3" />
            {errors.name}
          </p>
        )}
        <p className="text-[10px] text-muted-foreground mt-1">
          A unique identifier for this dataset
        </p>
      </div>

      <div>
        <label className="text-[10px] font-mono text-muted-foreground block mb-1">
          LANGUAGE
        </label>
        <select
          value={language}
          onChange={(e) => setLanguage(e.target.value)}
          className="w-full h-8 bg-muted border-0 px-2 font-mono text-xs focus:outline-none focus:ring-1 focus:ring-primary"
        >
          {LANGUAGES.map((lang) => (
            <option key={lang.code} value={lang.code}>
              {lang.name} ({lang.code.toUpperCase()})
            </option>
          ))}
        </select>
      </div>
    </div>
  )

  const renderPathsStep = () => (
    <div className="space-y-4">
      <div>
        <label className="text-[10px] font-mono text-muted-foreground block mb-1">
          VIDEO_ROOT <span className="text-primary">*</span>
        </label>
        <div className="flex gap-2">
          <Input
            value={videoRoot}
            onChange={(e) => setVideoRoot(e.target.value)}
            placeholder="/path/to/videos"
            className={cn('font-mono text-xs flex-1', errors.videoRoot && 'border-red-500')}
          />
          <Button variant="tool" size="sm" disabled>
            <FolderOpen className="w-3 h-3" />
          </Button>
        </div>
        {errors.videoRoot && (
          <p className="text-[10px] text-red-500 mt-1 flex items-center gap-1">
            <AlertCircle className="w-3 h-3" />
            {errors.videoRoot}
          </p>
        )}
        <p className="text-[10px] text-muted-foreground mt-1">
          Directory containing video files (.mp4, .mov, etc.)
        </p>
      </div>

      <div>
        <label className="text-[10px] font-mono text-muted-foreground block mb-1">
          ANNOTATION_ROOT <span className="text-muted-foreground">(optional)</span>
        </label>
        <Input
          value={annotationRoot}
          onChange={(e) => setAnnotationRoot(e.target.value)}
          placeholder="/path/to/annotations"
          className={cn('font-mono text-xs', errors.annotationRoot && 'border-red-500')}
        />
        {errors.annotationRoot && (
          <p className="text-[10px] text-red-500 mt-1">{errors.annotationRoot}</p>
        )}
        <p className="text-[10px] text-muted-foreground mt-1">
          Directory with ELAN, JSON, or CSV annotations
        </p>
      </div>

      <div>
        <label className="text-[10px] font-mono text-muted-foreground block mb-1">
          FEATURE_ROOT <span className="text-muted-foreground">(optional)</span>
        </label>
        <Input
          value={featureRoot}
          onChange={(e) => setFeatureRoot(e.target.value)}
          placeholder="/path/to/features"
          className={cn('font-mono text-xs', errors.featureRoot && 'border-red-500')}
        />
        {errors.featureRoot && (
          <p className="text-[10px] text-red-500 mt-1">{errors.featureRoot}</p>
        )}
        <p className="text-[10px] text-muted-foreground mt-1">
          Directory with pre-extracted features (H5, PT files)
        </p>
      </div>
    </div>
  )

  const renderPreviewStep = () => (
    <div className="space-y-4">
      <div className="technical-panel p-4">
        <h4 className="font-mono text-xs font-medium mb-3">CONFIGURATION PREVIEW</h4>

        <div className="space-y-3">
          <div className="flex items-center gap-3">
            <Database className="w-4 h-4 text-primary" />
            <div>
              <p className="font-mono text-xs">{name}</p>
              <p className="text-[10px] text-muted-foreground">
                {LANGUAGES.find((l) => l.code === language)?.name || language}
              </p>
            </div>
          </div>

          <div className="flex items-start gap-3">
            <Video className="w-4 h-4 text-green-500 mt-0.5" />
            <div>
              <p className="font-mono text-xs break-all">{videoRoot}</p>
              <p className="text-[10px] text-muted-foreground">Video directory</p>
            </div>
          </div>

          {annotationRoot && (
            <div className="flex items-start gap-3">
              <FileText className="w-4 h-4 text-blue-500 mt-0.5" />
              <div>
                <p className="font-mono text-xs break-all">{annotationRoot}</p>
                <p className="text-[10px] text-muted-foreground">Annotation directory</p>
              </div>
            </div>
          )}

          {featureRoot && (
            <div className="flex items-start gap-3">
              <Globe className="w-4 h-4 text-purple-500 mt-0.5" />
              <div>
                <p className="font-mono text-xs break-all">{featureRoot}</p>
                <p className="text-[10px] text-muted-foreground">Feature directory</p>
              </div>
            </div>
          )}
        </div>
      </div>

      <p className="text-xs text-muted-foreground">
        Click Connect to scan directories and register this dataset.
      </p>
    </div>
  )

  const renderConnectingStep = () => (
    <div className="py-8 text-center">
      <Loader2 className="w-8 h-8 mx-auto mb-4 animate-spin text-primary" />
      <p className="font-mono text-sm">Scanning directories...</p>
      <p className="text-xs text-muted-foreground mt-1">
        This may take a moment for large directories
      </p>
    </div>
  )

  return (
    <Card variant="technical" className="max-w-lg mx-auto">
      <CardHeader className="py-3 px-4 border-b">
        <CardTitle className="text-sm font-mono flex items-center gap-2">
          <Database className="w-4 h-4 text-primary" />
          CONNECT DATASET
        </CardTitle>
      </CardHeader>

      <CardContent className="p-4">
        {renderStepIndicator()}

        {step === 'name' && renderNameStep()}
        {step === 'paths' && renderPathsStep()}
        {step === 'preview' && renderPreviewStep()}
        {step === 'connecting' && renderConnectingStep()}

        {/* Navigation buttons */}
        {step !== 'connecting' && (
          <div className="flex justify-between mt-6 pt-4 border-t">
            <Button variant="outline" size="sm" onClick={step === 'name' ? onCancel : handleBack}>
              <ChevronLeft className="w-3 h-3 mr-1" />
              {step === 'name' ? 'Cancel' : 'Back'}
            </Button>

            <Button size="sm" onClick={handleNext}>
              {step === 'preview' ? (
                <>
                  Connect
                  <Check className="w-3 h-3 ml-1" />
                </>
              ) : (
                <>
                  Next
                  <ChevronRight className="w-3 h-3 ml-1" />
                </>
              )}
            </Button>
          </div>
        )}
      </CardContent>
    </Card>
  )
}
