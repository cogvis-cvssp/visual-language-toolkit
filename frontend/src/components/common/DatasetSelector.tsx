import { useState } from 'react'
import { useQuery } from '@tanstack/react-query'
import { Database, ChevronDown, Check, AlertCircle } from 'lucide-react'
import { Button } from '@/components/ui/Button'
import { Card, CardContent } from '@/components/ui/Card'
import { Spinner } from './LoadingState'
import { cn } from '@/lib/utils'
import * as api from '@/api'
import type { DatasetInfo } from '@/types'

interface DatasetSelectorProps {
  value?: string
  onChange: (datasetId: string, dataset: DatasetInfo) => void
  placeholder?: string
  className?: string
  disabled?: boolean
  showSampleCount?: boolean
}

export function DatasetSelector({
  value,
  onChange,
  placeholder = 'Select a dataset',
  className,
  disabled = false,
  showSampleCount = true,
}: DatasetSelectorProps) {
  const [isOpen, setIsOpen] = useState(false)

  const {
    data: datasets,
    isLoading,
    isError,
    refetch,
  } = useQuery({
    queryKey: ['datasets'],
    queryFn: api.listDatasets,
    staleTime: 5 * 60 * 1000, // Cache for 5 minutes
  })

  const selectedDataset = datasets?.find((d) => d.name === value)

  const handleSelect = (dataset: DatasetInfo) => {
    onChange(dataset.name, dataset)
    setIsOpen(false)
  }

  if (isLoading) {
    return (
      <div className={cn('flex items-center gap-2 p-3 border rounded-md bg-muted/50', className)}>
        <Spinner size="sm" />
        <span className="text-sm text-muted-foreground">Loading datasets...</span>
      </div>
    )
  }

  if (isError) {
    return (
      <div className={cn('p-3 border rounded-md border-destructive/50', className)}>
        <div className="flex items-center gap-2 text-destructive">
          <AlertCircle className="w-4 h-4" />
          <span className="text-sm">Failed to load datasets</span>
        </div>
        <Button
          variant="ghost"
          size="sm"
          onClick={() => refetch()}
          className="mt-2"
        >
          Retry
        </Button>
      </div>
    )
  }

  if (!datasets || datasets.length === 0) {
    return (
      <div className={cn('p-3 border rounded-md bg-muted/50', className)}>
        <div className="flex items-center gap-2 text-muted-foreground">
          <Database className="w-4 h-4" />
          <span className="text-sm">No datasets available</span>
        </div>
      </div>
    )
  }

  return (
    <div className={cn('relative', className)}>
      <Button
        variant="outline"
        role="combobox"
        aria-expanded={isOpen}
        onClick={() => setIsOpen(!isOpen)}
        disabled={disabled}
        className="w-full justify-between"
      >
        {selectedDataset ? (
          <div className="flex items-center gap-2">
            <Database className="w-4 h-4" />
            <span>{selectedDataset.name}</span>
            {showSampleCount && (
              <span className="text-muted-foreground text-xs">
                ({selectedDataset.total_samples} samples)
              </span>
            )}
          </div>
        ) : (
          <span className="text-muted-foreground">{placeholder}</span>
        )}
        <ChevronDown
          className={cn(
            'w-4 h-4 transition-transform',
            isOpen && 'rotate-180'
          )}
        />
      </Button>

      {isOpen && (
        <>
          {/* Backdrop */}
          <div
            className="fixed inset-0 z-40"
            onClick={() => setIsOpen(false)}
          />

          {/* Dropdown */}
          <Card className="absolute z-50 w-full mt-1 shadow-lg">
            <CardContent className="p-1">
              <div className="max-h-64 overflow-auto">
                {datasets.map((dataset) => (
                  <button
                    key={dataset.name}
                    onClick={() => handleSelect(dataset)}
                    className={cn(
                      'w-full flex items-center gap-3 p-3 rounded-md text-left transition-colors',
                      'hover:bg-muted',
                      value === dataset.name && 'bg-primary/10'
                    )}
                  >
                    <Database className="w-5 h-5 text-muted-foreground flex-shrink-0" />
                    <div className="flex-1 min-w-0">
                      <div className="flex items-center gap-2">
                        <span className="font-medium">{dataset.name}</span>
                        {value === dataset.name && (
                          <Check className="w-4 h-4 text-primary" />
                        )}
                      </div>
                      <div className="flex items-center gap-2 text-sm text-muted-foreground">
                        {showSampleCount && (
                          <span>{dataset.total_samples} samples</span>
                        )}
                        {dataset.languages.length > 0 && (
                          <>
                            <span>-</span>
                            <span>{dataset.languages.join(', ')}</span>
                          </>
                        )}
                      </div>
                    </div>
                  </button>
                ))}
              </div>
            </CardContent>
          </Card>
        </>
      )}
    </div>
  )
}

// Compact version for toolbars
interface DatasetSelectorCompactProps {
  value?: string
  onChange: (datasetId: string) => void
  className?: string
}

export function DatasetSelectorCompact({
  value,
  onChange,
  className,
}: DatasetSelectorCompactProps) {
  const { data: datasets, isLoading } = useQuery({
    queryKey: ['datasets'],
    queryFn: api.listDatasets,
    staleTime: 5 * 60 * 1000,
  })

  if (isLoading) {
    return (
      <div className={cn('flex items-center gap-1', className)}>
        <Spinner size="sm" />
      </div>
    )
  }

  return (
    <select
      value={value || ''}
      onChange={(e) => onChange(e.target.value)}
      className={cn(
        'h-9 px-3 rounded-md border bg-background text-sm',
        'focus:outline-none focus:ring-2 focus:ring-ring focus:ring-offset-2',
        className
      )}
    >
      <option value="">Select dataset</option>
      {datasets?.map((dataset) => (
        <option key={dataset.name} value={dataset.name}>
          {dataset.name} ({dataset.total_samples})
        </option>
      ))}
    </select>
  )
}

export default DatasetSelector
