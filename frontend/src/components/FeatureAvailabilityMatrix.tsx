import { useState, useMemo } from 'react'
import { useQuery } from '@tanstack/react-query'
import {
  Check,
  X,
  AlertTriangle,
  ChevronLeft,
  ChevronRight,
  Loader2,
  Download,
} from 'lucide-react'
import { Button } from '@/components/ui/Button'
import { Card, CardContent, CardHeader, CardTitle } from '@/components/ui/Card'
import * as api from '@/api'
import { cn } from '@/lib/utils'
import type { FeatureAvailability } from '@/types'

interface FeatureAvailabilityMatrixProps {
  datasetName: string
  onSelectSamples?: (sampleIds: string[]) => void
  onExtractClick?: (sampleIds: string[], featureTypes: string[]) => void
}

// Feature types in dependency order
const FEATURE_COLUMNS = [
  { id: 'mediapipe', name: 'MP', fullName: 'MediaPipe', color: 'text-blue-500' },
  { id: 'wilor', name: 'WiL', fullName: 'WiLoR', color: 'text-purple-500' },
  { id: 'smpl', name: 'SMPL', fullName: 'SMPL-X', color: 'text-pink-500' },
  { id: 'angles', name: 'Ang', fullName: 'Angles', color: 'text-orange-500' },
  { id: 'hamer', name: 'Ham', fullName: 'HaMeR', color: 'text-cyan-500' },
  { id: 'segments', name: 'Seg', fullName: 'Segments', color: 'text-green-500' },
]

type FilterMode = 'all' | 'complete' | 'partial' | 'missing'

export function FeatureAvailabilityMatrix({
  datasetName,
  onSelectSamples,
  onExtractClick,
}: FeatureAvailabilityMatrixProps) {
  const [page, setPage] = useState(0)
  const [pageSize] = useState(50)
  const [selectedSamples, setSelectedSamples] = useState<Set<string>>(new Set())
  const [filterMode, setFilterMode] = useState<FilterMode>('all')

  // Fetch availability data
  const availabilityQuery = useQuery({
    queryKey: ['featureAvailability', datasetName, page, pageSize],
    queryFn: () => api.getFeatureAvailability(datasetName, page * pageSize, pageSize),
  })

  // Fetch summary for stats
  const summaryQuery = useQuery({
    queryKey: ['featureSummary', datasetName],
    queryFn: () => api.getFeatureSummary(datasetName),
  })

  // Filter samples based on mode
  const filteredSamples = useMemo(() => {
    if (!availabilityQuery.data?.samples) return []

    return availabilityQuery.data.samples.filter((sample) => {
      const availableCount = Object.keys(sample.available).length
      const totalFeatures = FEATURE_COLUMNS.length

      switch (filterMode) {
        case 'complete':
          return availableCount === totalFeatures
        case 'partial':
          return availableCount > 0 && availableCount < totalFeatures
        case 'missing':
          return availableCount === 0
        default:
          return true
      }
    })
  }, [availabilityQuery.data?.samples, filterMode])

  const toggleSampleSelection = (sampleId: string) => {
    const newSelection = new Set(selectedSamples)
    if (newSelection.has(sampleId)) {
      newSelection.delete(sampleId)
    } else {
      newSelection.add(sampleId)
    }
    setSelectedSamples(newSelection)
    onSelectSamples?.(Array.from(newSelection))
  }

  const selectAll = () => {
    const allIds = new Set(filteredSamples.map((s) => s.sample_id))
    setSelectedSamples(allIds)
    onSelectSamples?.(Array.from(allIds))
  }

  const clearSelection = () => {
    setSelectedSamples(new Set())
    onSelectSamples?.([])
  }

  const getMissingFeatures = (): string[] => {
    const missing = new Set<string>()
    selectedSamples.forEach((sampleId) => {
      const sample = availabilityQuery.data?.samples.find((s) => s.sample_id === sampleId)
      if (sample) {
        sample.missing.forEach((f) => missing.add(f))
      }
    })
    return Array.from(missing)
  }

  const renderFeatureCell = (sample: FeatureAvailability, featureId: string) => {
    const isAvailable = featureId in sample.available
    const isMissing = sample.missing.includes(featureId)

    if (isAvailable) {
      return (
        <div className="w-6 h-6 flex items-center justify-center bg-green-500/20">
          <Check className="w-3 h-3 text-green-500" />
        </div>
      )
    }

    if (isMissing) {
      // Check if it can be extracted (has dependencies met)
      const canExtract = canExtractFeature(sample, featureId)
      if (canExtract) {
        return (
          <div className="w-6 h-6 flex items-center justify-center bg-yellow-500/20">
            <AlertTriangle className="w-3 h-3 text-yellow-500" />
          </div>
        )
      }
      return (
        <div className="w-6 h-6 flex items-center justify-center bg-red-500/20">
          <X className="w-3 h-3 text-red-500" />
        </div>
      )
    }

    return (
      <div className="w-6 h-6 flex items-center justify-center bg-muted">
        <span className="text-[8px] text-muted-foreground">-</span>
      </div>
    )
  }

  // Check if a feature can be extracted based on dependencies
  const canExtractFeature = (sample: FeatureAvailability, featureId: string): boolean => {
    const dependencies: Record<string, string[]> = {
      angles: ['mediapipe'],
      hamer: ['wilor'],
      segments: ['angles', 'hamer'],
    }

    const deps = dependencies[featureId]
    if (!deps) return true // No dependencies, can always extract

    return deps.every((dep) => dep in sample.available)
  }

  const renderStats = () => {
    if (!summaryQuery.data) return null

    const { total_samples, feature_counts } = summaryQuery.data

    return (
      <div className="flex flex-wrap gap-4 mb-4">
        <div className="text-xs">
          <span className="text-muted-foreground">Total:</span>{' '}
          <span className="font-mono">{total_samples}</span>
        </div>
        {FEATURE_COLUMNS.map((col) => {
          const count = feature_counts[col.id] || 0
          const pct = total_samples > 0 ? Math.round((count / total_samples) * 100) : 0
          return (
            <div key={col.id} className="text-xs">
              <span className={col.color}>{col.name}:</span>{' '}
              <span className="font-mono">
                {count} ({pct}%)
              </span>
            </div>
          )
        })}
      </div>
    )
  }

  if (availabilityQuery.isLoading) {
    return (
      <Card variant="technical">
        <CardContent className="p-8 text-center">
          <Loader2 className="w-6 h-6 mx-auto animate-spin text-primary" />
          <p className="text-xs text-muted-foreground mt-2">Loading feature data...</p>
        </CardContent>
      </Card>
    )
  }

  if (availabilityQuery.data?.error) {
    return (
      <Card variant="technical">
        <CardContent className="p-8 text-center">
          <AlertTriangle className="w-6 h-6 mx-auto text-yellow-500" />
          <p className="text-xs text-muted-foreground mt-2">{availabilityQuery.data.error}</p>
        </CardContent>
      </Card>
    )
  }

  return (
    <Card variant="technical">
      <CardHeader className="py-2 px-4 border-b">
        <div className="flex items-center justify-between">
          <CardTitle className="text-sm font-mono">FEATURE AVAILABILITY</CardTitle>

          <div className="flex items-center gap-2">
            {/* Filter buttons */}
            <div className="flex border">
              {(['all', 'complete', 'partial', 'missing'] as FilterMode[]).map((mode) => (
                <button
                  key={mode}
                  onClick={() => setFilterMode(mode)}
                  className={cn(
                    'px-2 py-1 text-[10px] font-mono transition-colors',
                    filterMode === mode
                      ? 'bg-primary text-primary-foreground'
                      : 'hover:bg-muted'
                  )}
                >
                  {mode}
                </button>
              ))}
            </div>

            <Button
              variant="tool"
              size="sm"
              onClick={selectedSamples.size > 0 ? clearSelection : selectAll}
            >
              {selectedSamples.size > 0 ? 'Clear' : 'Select All'}
            </Button>
          </div>
        </div>
      </CardHeader>

      <CardContent className="p-4">
        {renderStats()}

        {/* Legend */}
        <div className="flex items-center gap-4 mb-4 text-[10px]">
          <div className="flex items-center gap-1">
            <div className="w-4 h-4 bg-green-500/20 flex items-center justify-center">
              <Check className="w-2 h-2 text-green-500" />
            </div>
            <span>Available</span>
          </div>
          <div className="flex items-center gap-1">
            <div className="w-4 h-4 bg-yellow-500/20 flex items-center justify-center">
              <AlertTriangle className="w-2 h-2 text-yellow-500" />
            </div>
            <span>Extractable</span>
          </div>
          <div className="flex items-center gap-1">
            <div className="w-4 h-4 bg-red-500/20 flex items-center justify-center">
              <X className="w-2 h-2 text-red-500" />
            </div>
            <span>Missing deps</span>
          </div>
        </div>

        {/* Matrix table */}
        <div className="overflow-x-auto">
          <table className="w-full text-xs">
            <thead>
              <tr className="border-b">
                <th className="text-left py-2 px-2 font-mono text-[10px] w-8">
                  <input
                    type="checkbox"
                    checked={selectedSamples.size > 0 && selectedSamples.size === filteredSamples.length}
                    onChange={() => (selectedSamples.size > 0 ? clearSelection() : selectAll())}
                    className="accent-primary"
                  />
                </th>
                <th className="text-left py-2 px-2 font-mono text-[10px]">SAMPLE_ID</th>
                {FEATURE_COLUMNS.map((col) => (
                  <th
                    key={col.id}
                    className={cn('text-center py-2 px-1 font-mono text-[10px]', col.color)}
                    title={col.fullName}
                  >
                    {col.name}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {filteredSamples.map((sample) => (
                <tr
                  key={sample.sample_id}
                  className={cn(
                    'border-b border-border/50 hover:bg-muted/50 cursor-pointer',
                    selectedSamples.has(sample.sample_id) && 'bg-primary/10'
                  )}
                  onClick={() => toggleSampleSelection(sample.sample_id)}
                >
                  <td className="py-1 px-2">
                    <input
                      type="checkbox"
                      checked={selectedSamples.has(sample.sample_id)}
                      onChange={() => toggleSampleSelection(sample.sample_id)}
                      onClick={(e) => e.stopPropagation()}
                      className="accent-primary"
                    />
                  </td>
                  <td className="py-1 px-2 font-mono text-[10px] truncate max-w-[200px]">
                    {sample.sample_id}
                  </td>
                  {FEATURE_COLUMNS.map((col) => (
                    <td key={col.id} className="py-1 px-1 text-center">
                      {renderFeatureCell(sample, col.id)}
                    </td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        </div>

        {/* Pagination */}
        <div className="flex items-center justify-between mt-4 pt-4 border-t">
          <div className="text-[10px] text-muted-foreground">
            Showing {page * pageSize + 1}-{Math.min((page + 1) * pageSize, availabilityQuery.data?.total || 0)} of{' '}
            {availabilityQuery.data?.total || 0}
          </div>

          <div className="flex items-center gap-2">
            <Button
              variant="outline"
              size="sm"
              onClick={() => setPage((p) => Math.max(0, p - 1))}
              disabled={page === 0}
            >
              <ChevronLeft className="w-3 h-3" />
            </Button>
            <span className="text-xs font-mono">
              Page {page + 1} / {Math.ceil((availabilityQuery.data?.total || 0) / pageSize)}
            </span>
            <Button
              variant="outline"
              size="sm"
              onClick={() => setPage((p) => p + 1)}
              disabled={(page + 1) * pageSize >= (availabilityQuery.data?.total || 0)}
            >
              <ChevronRight className="w-3 h-3" />
            </Button>
          </div>
        </div>

        {/* Action buttons */}
        {selectedSamples.size > 0 && onExtractClick && (
          <div className="flex items-center justify-between mt-4 pt-4 border-t">
            <span className="text-xs text-muted-foreground">
              {selectedSamples.size} samples selected
            </span>
            <Button
              size="sm"
              onClick={() => {
                const missing = getMissingFeatures()
                onExtractClick(Array.from(selectedSamples), missing)
              }}
            >
              <Download className="w-3 h-3 mr-1" />
              Extract Missing Features
            </Button>
          </div>
        )}
      </CardContent>
    </Card>
  )
}
