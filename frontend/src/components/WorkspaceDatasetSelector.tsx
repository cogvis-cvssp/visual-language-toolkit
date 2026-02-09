import { useMemo, useCallback } from 'react'
import { useQuery } from '@tanstack/react-query'
import { useNavigate } from 'react-router-dom'
import { Database, Loader2, Briefcase, Link } from 'lucide-react'
import { Button } from '@/components/ui/Button'
import { useAppStore } from '@/stores/appStore'
import * as api from '@/api'

interface WorkspaceDatasetSelectorProps {
  selectedDataset: string | null
  onSelectDataset: (dataset: string) => void
  showWorkspaceOption?: boolean
  className?: string
}

/**
 * Shared component for selecting datasets in analysis tools.
 *
 * Features:
 * - Shows workspace banner when active workspace has a different dataset
 * - Filters to show only connected datasets (with fallback to all)
 * - Shows connection status badges
 * - Provides "Connect More" link to datasets page
 */
export function WorkspaceDatasetSelector({
  selectedDataset,
  onSelectDataset,
  showWorkspaceOption = true,
  className = '',
}: WorkspaceDatasetSelectorProps) {
  const navigate = useNavigate()
  const { dataSource, setSelectedAnalysisDataset } = useAppStore()

  // Fetch datasets
  const { data: datasets, isLoading: isLoadingDatasets } = useQuery({
    queryKey: ['datasets-list'],
    queryFn: api.listDatasets,
  })

  // Validate dataset accessibility (this actually checks if paths exist)
  const { data: validationResult } = useQuery({
    queryKey: ['dataset-validation'],
    queryFn: ({ signal }) => {
      const timeout = setTimeout(() => signal?.addEventListener?.('abort', () => {}), 10000)
      return api.validateDatasetConnections().finally(() => clearTimeout(timeout))
    },
    staleTime: 5 * 60 * 1000, // Cache for 5 minutes
    retry: 0,
  })

  // Check if a dataset is actually accessible (path exists and is readable)
  const isDatasetAccessible = useCallback((datasetId: string): boolean => {
    if (!validationResult) return false
    const id = datasetId.toLowerCase()
    const builtinStatus = validationResult.builtin?.[id]
    const userStatus = validationResult.user?.[id]
    return builtinStatus?.accessible === true || userStatus?.accessible === true
  }, [validationResult])

  // Filter to show only connected (accessible) datasets
  const availableDatasets = useMemo(() => {
    if (!datasets) return []
    // Only show datasets that are actually accessible (no fallback to all)
    if (!validationResult) return [] // Still validating
    return datasets.filter(d => isDatasetAccessible(d.name))
  }, [datasets, validationResult, isDatasetAccessible])

  // Check if a dataset is connected (use validation result)
  const isDatasetConnected = useCallback((name: string) => {
    return isDatasetAccessible(name)
  }, [isDatasetAccessible])

  // Check if workspace has a dataset
  const hasWorkspaceDataset = dataSource.type !== 'none' && dataSource.datasetName
  const workspaceMatchesCurrent = dataSource.datasetName === selectedDataset

  // Use workspace dataset
  const handleUseWorkspace = useCallback(() => {
    if (dataSource.datasetName) {
      onSelectDataset(dataSource.datasetName)
      setSelectedAnalysisDataset(dataSource.datasetName)
    }
  }, [dataSource.datasetName, onSelectDataset, setSelectedAnalysisDataset])

  // Handle dataset change
  const handleDatasetChange = useCallback((dataset: string) => {
    onSelectDataset(dataset)
    setSelectedAnalysisDataset(dataset)
  }, [onSelectDataset, setSelectedAnalysisDataset])

  return (
    <div className={className}>
      {/* Workspace Banner - show if workspace has a different dataset than selected */}
      {showWorkspaceOption && hasWorkspaceDataset && !workspaceMatchesCurrent && (
        <div className="border-b px-4 py-2 bg-primary/5">
          <div className="flex items-center justify-between">
            <div className="flex items-center gap-2">
              <Briefcase className="w-4 h-4 text-primary" />
              <span className="text-sm font-medium">
                Workspace: <span className="font-mono">{dataSource.datasetName?.toUpperCase()}</span>
              </span>
              <span className="text-xs text-muted-foreground">
                ({dataSource.videos.length} videos)
              </span>
            </div>
            <Button
              variant="outline"
              size="sm"
              onClick={handleUseWorkspace}
              className="h-7 text-xs"
            >
              Use Workspace Dataset
            </Button>
          </div>
        </div>
      )}

      {/* Dataset Selector */}
      <div className="border-b px-4 py-2 bg-muted/30">
        <div className="flex items-center gap-3">
          <Database className="w-4 h-4 text-muted-foreground" />
          <span className="text-sm font-medium text-muted-foreground">Dataset:</span>
          {isLoadingDatasets ? (
            <Loader2 className="w-4 h-4 animate-spin" />
          ) : availableDatasets && availableDatasets.length > 0 ? (
            <div className="flex gap-1 flex-wrap items-center">
              {availableDatasets.map((ds) => {
                const isConnected = isDatasetConnected(ds.name)
                const isSelected = selectedDataset === ds.name
                return (
                  <button
                    key={ds.name}
                    onClick={() => handleDatasetChange(ds.name)}
                    className={`px-2 py-1 text-xs font-mono border transition-colors flex items-center gap-1 ${
                      isSelected
                        ? 'bg-primary text-primary-foreground border-primary'
                        : 'bg-background hover:bg-muted border-border'
                    }`}
                    title={isConnected ? 'Connected' : 'Not connected - may have limited functionality'}
                  >
                    {isConnected && <Link className="w-2.5 h-2.5" />}
                    {ds.name.toUpperCase()}
                  </button>
                )
              })}
              <button
                onClick={() => navigate('/')}
                className="px-2 py-1 text-xs font-mono border border-dashed text-muted-foreground hover:text-foreground hover:border-foreground transition-colors"
              >
                + Connect More
              </button>
            </div>
          ) : (
            <span className="text-sm text-muted-foreground">No datasets available</span>
          )}
        </div>
      </div>
    </div>
  )
}

/**
 * Hook for getting the initial dataset with workspace awareness.
 * Priority: URL param > workspace dataset > global store selection
 */
export function useWorkspaceAwareDataset(urlDataset: string | null): string | null {
  const { dataSource, selectedAnalysisDataset } = useAppStore()

  return useMemo(() => {
    // URL param has highest priority
    if (urlDataset) return urlDataset

    // Workspace dataset has second priority
    if (dataSource.type !== 'none' && dataSource.datasetName) {
      return dataSource.datasetName
    }

    // Fall back to stored selection
    return selectedAnalysisDataset
  }, [urlDataset, dataSource.type, dataSource.datasetName, selectedAnalysisDataset])
}
