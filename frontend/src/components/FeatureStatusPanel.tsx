import { useQuery } from '@tanstack/react-query'
import {
  Check,
  X,
  AlertTriangle,
  Loader2,
  Eye,
  Download,
} from 'lucide-react'
import { Button } from '@/components/ui/Button'
import { Card, CardContent, CardHeader, CardTitle } from '@/components/ui/Card'
import * as api from '@/api'
import { cn } from '@/lib/utils'

interface FeatureStatusPanelProps {
  datasetName: string
  sampleId: string
  onViewFeature?: (featureType: string, path: string) => void
  onExtractClick?: (featureTypes: string[]) => void
}

// Feature info with dependencies
const FEATURES = [
  {
    id: 'mediapipe',
    name: 'MediaPipe',
    description: '2D body and hand keypoints',
    deps: [],
    color: 'blue',
  },
  {
    id: 'wilor',
    name: 'WiLoR',
    description: 'MANO hand mesh parameters',
    deps: [],
    color: 'purple',
  },
  {
    id: 'smpl',
    name: 'SMPL-X',
    description: 'Full body mesh (NLF)',
    deps: [],
    color: 'pink',
  },
  {
    id: 'angles',
    name: 'Angles',
    description: 'Joint angle features (104 dims)',
    deps: ['mediapipe'],
    color: 'orange',
  },
  {
    id: 'hamer',
    name: 'HaMeR',
    description: 'Hand features (288 dims)',
    deps: ['wilor'],
    color: 'cyan',
  },
  {
    id: 'segments',
    name: 'Segments',
    description: 'Sign boundary detection',
    deps: ['angles', 'hamer'],
    color: 'green',
  },
]

export function FeatureStatusPanel({
  datasetName,
  sampleId,
  onViewFeature,
  onExtractClick,
}: FeatureStatusPanelProps) {
  // Fetch features for this sample
  const featuresQuery = useQuery({
    queryKey: ['sampleFeatures', datasetName, sampleId],
    queryFn: () => api.getSampleFeatures(datasetName, sampleId),
  })

  const availableFeatures = featuresQuery.data || {}

  const getFeatureStatus = (featureId: string) => {
    if (featureId in availableFeatures) {
      return 'available'
    }

    // Check if dependencies are met
    const feature = FEATURES.find((f) => f.id === featureId)
    if (!feature) return 'missing'

    const depsMet = feature.deps.every((dep) => dep in availableFeatures)
    return depsMet ? 'extractable' : 'blocked'
  }

  const getMissingFeatures = () => {
    return FEATURES.filter((f) => !(f.id in availableFeatures)).map((f) => f.id)
  }

  const renderFeatureStatus = (featureId: string) => {
    const status = getFeatureStatus(featureId)
    const feature = FEATURES.find((f) => f.id === featureId)
    const path = availableFeatures[featureId]

    return (
      <div
        key={featureId}
        className={cn(
          'p-3 border transition-colors',
          status === 'available' && 'border-green-500/30 bg-green-500/5',
          status === 'extractable' && 'border-yellow-500/30 bg-yellow-500/5',
          status === 'blocked' && 'border-red-500/30 bg-red-500/5',
          status === 'missing' && 'border-muted'
        )}
      >
        <div className="flex items-start justify-between">
          <div className="flex items-center gap-2">
            {status === 'available' && <Check className="w-4 h-4 text-green-500" />}
            {status === 'extractable' && <AlertTriangle className="w-4 h-4 text-yellow-500" />}
            {status === 'blocked' && <X className="w-4 h-4 text-red-500" />}
            {status === 'missing' && <X className="w-4 h-4 text-muted-foreground" />}
            <div>
              <p className="font-mono text-xs font-medium">{feature?.name}</p>
              <p className="text-[10px] text-muted-foreground">{feature?.description}</p>
            </div>
          </div>

          {status === 'available' && path && onViewFeature && (
            <Button
              variant="tool"
              size="sm"
              onClick={() => onViewFeature(featureId, path)}
            >
              <Eye className="w-3 h-3" />
            </Button>
          )}
        </div>

        {status === 'available' && path && (
          <div className="mt-2 pt-2 border-t border-border/50">
            <p className="font-mono text-[10px] text-muted-foreground truncate" title={path}>
              {path}
            </p>
          </div>
        )}

        {status === 'blocked' && feature?.deps && feature.deps.length > 0 && (
          <div className="mt-2 pt-2 border-t border-border/50">
            <p className="text-[10px] text-red-400">
              Missing: {feature.deps.filter((d) => !(d in availableFeatures)).join(', ')}
            </p>
          </div>
        )}

        {status === 'extractable' && (
          <div className="mt-2 pt-2 border-t border-border/50">
            <p className="text-[10px] text-yellow-400">
              Dependencies met - can be extracted
            </p>
          </div>
        )}
      </div>
    )
  }

  if (featuresQuery.isLoading) {
    return (
      <Card variant="technical">
        <CardContent className="p-4 text-center">
          <Loader2 className="w-4 h-4 mx-auto animate-spin text-primary" />
          <p className="text-xs text-muted-foreground mt-2">Loading features...</p>
        </CardContent>
      </Card>
    )
  }

  const missingFeatures = getMissingFeatures()
  const extractableFeatures = missingFeatures.filter((f) => getFeatureStatus(f) === 'extractable')

  return (
    <Card variant="technical">
      <CardHeader className="py-2 px-4 border-b">
        <div className="flex items-center justify-between">
          <CardTitle className="text-sm font-mono">FEATURES</CardTitle>
          <span className="text-[10px] text-muted-foreground font-mono">
            {Object.keys(availableFeatures).length}/{FEATURES.length}
          </span>
        </div>
      </CardHeader>

      <CardContent className="p-4 space-y-2">
        {FEATURES.map((feature) => renderFeatureStatus(feature.id))}

        {extractableFeatures.length > 0 && onExtractClick && (
          <div className="pt-4 border-t">
            <Button
              size="sm"
              className="w-full"
              onClick={() => onExtractClick(extractableFeatures)}
            >
              <Download className="w-3 h-3 mr-2" />
              Extract {extractableFeatures.length} Missing Feature{extractableFeatures.length > 1 ? 's' : ''}
            </Button>
          </div>
        )}
      </CardContent>
    </Card>
  )
}
