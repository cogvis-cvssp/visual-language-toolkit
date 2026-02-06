import { useQuery, useQueryClient } from '@tanstack/react-query'
import { useEffect, useCallback } from 'react'
import * as api from '@/api'
import { useAppStore } from '@/stores/appStore'

/**
 * Hook to validate and manage dataset connections.
 *
 * This hook:
 * 1. Validates all dataset connections on mount
 * 2. Checks if the current dataSource is still accessible
 * 3. Provides methods to reconnect or clear stale connections
 */
export function useDatasetConnection() {
  const { dataSource, setDataSource, clearDataSource, addNotification } = useAppStore()

  // Validate all connections
  const {
    data: validationResult,
    isLoading,
    error,
    refetch: revalidate,
  } = useQuery({
    queryKey: ['dataset-validation'],
    queryFn: api.validateDatasetConnections,
    staleTime: 5 * 60 * 1000, // 5 minutes
    retry: 2,
    refetchOnWindowFocus: false,
  })

  // Check if current data source is still valid
  useEffect(() => {
    if (!validationResult || dataSource.type === 'none') return

    // Check if we have a dataset selected
    if (dataSource.type === 'dataset' && dataSource.datasetId) {
      const datasetId = dataSource.datasetId.toLowerCase()

      // Check in builtin datasets
      const builtinStatus = validationResult.builtin[datasetId]
      if (builtinStatus && !builtinStatus.accessible) {
        addNotification('warning', `Dataset "${dataSource.datasetName}" is not accessible. The path may have changed or be unavailable.`, {
          title: 'Dataset Connection Issue',
          action: {
            label: 'Go to Datasets',
            path: '/datasets',
          },
        })
      }

      // Check in user connections
      const userStatus = validationResult.user[datasetId]
      if (userStatus && !userStatus.accessible) {
        addNotification('warning', `Connected dataset "${dataSource.datasetName}" is not accessible. Please reconnect or choose a different dataset.`, {
          title: 'Dataset Connection Issue',
          action: {
            label: 'Go to Datasets',
            path: '/datasets',
          },
        })
      }
    }
  }, [validationResult, dataSource, addNotification])

  // Get connection status for a specific dataset
  const getDatasetStatus = useCallback((datasetId: string) => {
    if (!validationResult) return null

    const id = datasetId.toLowerCase()
    return validationResult.builtin[id] || validationResult.user[id] || null
  }, [validationResult])

  // Check if a dataset is accessible
  const isDatasetAccessible = useCallback((datasetId: string) => {
    const status = getDatasetStatus(datasetId)
    return status?.accessible ?? false
  }, [getDatasetStatus])

  // Get all accessible datasets
  const accessibleDatasets = useCallback(() => {
    if (!validationResult) return []

    const accessible: string[] = []

    for (const [name, status] of Object.entries(validationResult.builtin)) {
      if (status.accessible) accessible.push(name)
    }

    for (const [name, status] of Object.entries(validationResult.user)) {
      if (status.accessible) accessible.push(`user:${name}`)
    }

    return accessible
  }, [validationResult])

  // Reconnect to a dataset (refresh videos)
  const reconnectDataset = useCallback(async (datasetId: string, datasetName: string) => {
    try {
      addNotification('info', `Reconnecting to ${datasetName}...`)

      const response = await api.loadDatasetForExtraction(datasetId)

      setDataSource({
        type: 'dataset',
        datasetId,
        datasetName,
        videos: response.videos.map(v => ({
          path: v.path,
          name: v.name,
          size_mb: v.size_mb || 0,
        })),
      })

      addNotification('success', `Connected to ${datasetName} with ${response.videos.length} videos`)

      // Revalidate connections
      await revalidate()

      return true
    } catch (error) {
      addNotification('error', `Failed to connect to ${datasetName}: ${error instanceof Error ? error.message : 'Unknown error'}`)
      return false
    }
  }, [setDataSource, addNotification, revalidate])

  // Clear current connection
  const disconnectDataset = useCallback(() => {
    clearDataSource()
    addNotification('info', 'Disconnected from dataset')
  }, [clearDataSource, addNotification])

  return {
    validationResult,
    isLoading,
    error,
    revalidate,
    getDatasetStatus,
    isDatasetAccessible,
    accessibleDatasets,
    reconnectDataset,
    disconnectDataset,
    currentDataSource: dataSource,
  }
}

/**
 * Hook to run initial dataset validation on app startup.
 * Should be called once in App.tsx or a top-level component.
 */
export function useDatasetConnectionInit() {
  const { dataSource, addNotification } = useAppStore()
  const queryClient = useQueryClient()

  useEffect(() => {
    // Run validation on mount
    const validateOnStartup = async () => {
      try {
        const result = await api.validateDatasetConnections()

        // Cache the result
        queryClient.setQueryData(['dataset-validation'], result)

        // Check if persisted dataSource is still valid
        if (dataSource.type === 'dataset' && dataSource.datasetId) {
          const datasetId = dataSource.datasetId.toLowerCase()
          const status = result.builtin[datasetId] || result.user[datasetId]

          if (status && !status.accessible) {
            addNotification('warning', `Previously connected dataset "${dataSource.datasetName}" is not accessible.`, {
              title: 'Connection Check',
              action: {
                label: 'Reconnect',
                path: '/datasets',
              },
            })
          }
        }

        // Count accessible datasets for info
        const builtinAccessible = Object.values(result.builtin).filter(s => s.accessible).length
        const userAccessible = Object.values(result.user).filter(s => s.accessible).length

        if (builtinAccessible === 0 && userAccessible === 0) {
          addNotification('info', 'No datasets currently accessible. Connect a dataset to get started.', {
            action: {
              label: 'Browse Datasets',
              path: '/datasets',
            },
          })
        }
      } catch (error) {
        // Don't show error notification for validation failures - just log
        console.warn('Dataset validation failed on startup:', error)
      }
    }

    validateOnStartup()
  }, []) // Only run once on mount

  return null
}
