import { useMemo } from 'react'
import { useNavigate } from 'react-router-dom'
import {
  Database,
  CheckCircle,
  XCircle,
  AlertCircle,
  Loader2,
  RefreshCw,
  ChevronRight,
  Plug,
} from 'lucide-react'
import { Button } from '@/components/ui/Button'
import { Card, CardContent, CardHeader, CardTitle } from '@/components/ui/Card'
import { Tooltip } from '@/components/ui/Tooltip'
import { useDatasetConnection } from '@/hooks/useDatasetConnection'
import { cn } from '@/lib/utils'

interface DatasetConnectionStatusProps {
  compact?: boolean
  showDetails?: boolean
}

/**
 * Component that displays the connection status of datasets.
 * Shows which datasets are accessible and allows quick reconnection.
 */
export function DatasetConnectionStatus({ compact = false, showDetails = true }: DatasetConnectionStatusProps) {
  const navigate = useNavigate()
  const {
    validationResult,
    isLoading,
    error,
    revalidate,
    currentDataSource,
  } = useDatasetConnection()

  // Calculate summary stats
  const stats = useMemo(() => {
    if (!validationResult) {
      return { builtinConnected: 0, builtinTotal: 0, userConnected: 0, userTotal: 0 }
    }

    const builtinEntries = Object.values(validationResult.builtin)
    const userEntries = Object.values(validationResult.user)

    return {
      builtinConnected: builtinEntries.filter(s => s.accessible).length,
      builtinTotal: builtinEntries.length,
      userConnected: userEntries.filter(s => s.accessible).length,
      userTotal: userEntries.length,
    }
  }, [validationResult])

  // Get current connection status
  const currentStatus = useMemo(() => {
    if (currentDataSource.type !== 'dataset' || !currentDataSource.datasetId || !validationResult) {
      return null
    }

    const id = currentDataSource.datasetId.toLowerCase()
    return validationResult.builtin[id] || validationResult.user[id] || null
  }, [currentDataSource, validationResult])

  if (compact) {
    // Compact mode: just show a status indicator
    return (
      <Tooltip content={
        isLoading ? 'Checking connections...' :
        error ? 'Connection check failed' :
        `${stats.builtinConnected + stats.userConnected} datasets accessible`
      }>
        <div className="flex items-center gap-1.5 text-xs">
          {isLoading ? (
            <Loader2 className="w-3.5 h-3.5 animate-spin text-muted-foreground" />
          ) : error ? (
            <AlertCircle className="w-3.5 h-3.5 text-yellow-500" />
          ) : stats.builtinConnected + stats.userConnected > 0 ? (
            <CheckCircle className="w-3.5 h-3.5 text-green-500" />
          ) : (
            <XCircle className="w-3.5 h-3.5 text-red-500" />
          )}
          <span className="text-muted-foreground font-mono">
            {stats.builtinConnected + stats.userConnected}
          </span>
        </div>
      </Tooltip>
    )
  }

  return (
    <Card className="rounded-none">
      <CardHeader className="py-3 px-4 border-b flex flex-row items-center justify-between">
        <CardTitle className="text-sm font-semibold flex items-center gap-2">
          <Plug className="w-4 h-4" />
          Dataset Connections
        </CardTitle>
        <div className="flex items-center gap-2">
          <Button
            variant="ghost"
            size="sm"
            onClick={() => revalidate()}
            disabled={isLoading}
            className="h-6 px-2"
          >
            <RefreshCw className={cn('w-3 h-3', isLoading && 'animate-spin')} />
          </Button>
          <Button
            variant="ghost"
            size="sm"
            onClick={() => navigate('/datasets')}
            className="h-6 px-2"
          >
            <ChevronRight className="w-3 h-3" />
          </Button>
        </div>
      </CardHeader>

      <CardContent className="p-0">
        {isLoading ? (
          <div className="p-4 text-center text-muted-foreground">
            <Loader2 className="w-5 h-5 mx-auto mb-2 animate-spin" />
            <span className="text-xs">Checking connections...</span>
          </div>
        ) : error ? (
          <div className="p-4 text-center text-muted-foreground">
            <AlertCircle className="w-5 h-5 mx-auto mb-2 text-yellow-500" />
            <span className="text-xs">Could not verify connections</span>
          </div>
        ) : (
          <div className="divide-y">
            {/* Current workspace */}
            {currentDataSource.type === 'dataset' && (
              <div className="px-4 py-3 bg-primary/5">
                <div className="flex items-center justify-between">
                  <div className="flex items-center gap-2">
                    <Database className="w-4 h-4 text-primary" />
                    <span className="text-sm font-medium">{currentDataSource.datasetName}</span>
                  </div>
                  {currentStatus ? (
                    currentStatus.accessible ? (
                      <CheckCircle className="w-4 h-4 text-green-500" />
                    ) : (
                      <Tooltip content="Dataset not accessible">
                        <XCircle className="w-4 h-4 text-red-500" />
                      </Tooltip>
                    )
                  ) : null}
                </div>
                <p className="text-xs text-muted-foreground mt-1">
                  Active workspace · {currentDataSource.videos.length} videos
                </p>
              </div>
            )}

            {/* Summary stats */}
            <div className="px-4 py-3 flex items-center justify-between">
              <span className="text-sm text-muted-foreground">Built-in Datasets</span>
              <span className="text-sm font-mono">
                <span className={stats.builtinConnected > 0 ? 'text-green-500' : 'text-muted-foreground'}>
                  {stats.builtinConnected}
                </span>
                <span className="text-muted-foreground">/{stats.builtinTotal}</span>
              </span>
            </div>

            <div className="px-4 py-3 flex items-center justify-between">
              <span className="text-sm text-muted-foreground">User Connections</span>
              <span className="text-sm font-mono">
                <span className={stats.userConnected > 0 ? 'text-green-500' : 'text-muted-foreground'}>
                  {stats.userConnected}
                </span>
                <span className="text-muted-foreground">/{stats.userTotal}</span>
              </span>
            </div>

            {/* Show details of accessible datasets */}
            {showDetails && validationResult && (
              <div className="px-4 py-3 border-t">
                <p className="text-xs font-medium text-muted-foreground mb-2">Accessible Datasets</p>
                <div className="flex flex-wrap gap-1.5">
                  {Object.entries(validationResult.builtin)
                    .filter(([, status]) => status.accessible)
                    .slice(0, 6)
                    .map(([name]) => (
                      <span
                        key={name}
                        className="px-2 py-0.5 text-xs font-mono bg-green-500/10 text-green-600 border border-green-500/20 cursor-pointer hover:bg-green-500/20"
                        onClick={() => navigate(`/datasets/${name}`)}
                      >
                        {name}
                      </span>
                    ))}
                  {Object.entries(validationResult.user)
                    .filter(([, status]) => status.accessible)
                    .slice(0, 3)
                    .map(([name]) => (
                      <span
                        key={name}
                        className="px-2 py-0.5 text-xs font-mono bg-blue-500/10 text-blue-600 border border-blue-500/20 cursor-pointer hover:bg-blue-500/20"
                        onClick={() => navigate(`/datasets/user:${name}`)}
                      >
                        {name}
                      </span>
                    ))}
                </div>
              </div>
            )}

            {/* No connections warning */}
            {stats.builtinConnected === 0 && stats.userConnected === 0 && (
              <div className="px-4 py-3 bg-yellow-500/5">
                <div className="flex items-start gap-2">
                  <AlertCircle className="w-4 h-4 text-yellow-500 mt-0.5 flex-shrink-0" />
                  <div>
                    <p className="text-xs text-yellow-600">No datasets accessible</p>
                    <p className="text-xs text-muted-foreground mt-0.5">
                      Connect to a dataset to get started with analysis.
                    </p>
                  </div>
                </div>
                <Button
                  variant="outline"
                  size="sm"
                  onClick={() => navigate('/datasets')}
                  className="mt-2 w-full h-7 text-xs"
                >
                  Connect Dataset
                </Button>
              </div>
            )}
          </div>
        )}
      </CardContent>
    </Card>
  )
}
