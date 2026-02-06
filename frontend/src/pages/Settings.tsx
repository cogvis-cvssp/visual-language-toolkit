import { useState } from 'react'
import { useQuery, useMutation, useQueryClient } from '@tanstack/react-query'
import {
  Cpu,
  HardDrive,
  Palette,
  Info,
  Globe,
  CheckCircle,
  XCircle,
  Loader2,
  FolderOpen,
  Save,
  RotateCcw,
  Moon,
  Sun,
  ExternalLink,
  Settings2,
  Zap,
  Database,
  ChevronRight,
  Monitor,
  Server,
  Terminal,
  Package,
  Trash2,
  RefreshCw,
} from 'lucide-react'
import { Card, CardContent, CardHeader, CardTitle } from '@/components/ui/Card'
import { Button } from '@/components/ui/Button'
import { Input } from '@/components/ui/Input'
import { Tooltip } from '@/components/ui/Tooltip'
import { useAppStore } from '@/stores/appStore'
import { cn } from '@/lib/utils'
import * as api from '@/api'

// Version info
const APP_VERSION = '0.1.0'
const GITHUB_URL = 'https://github.com/your-org/vltk'
const DOCS_URL = 'https://vltk.readthedocs.io'

// Settings sections
type SettingsSection = 'api' | 'weights' | 'paths' | 'datasets' | 'compute' | 'appearance' | 'storage' | 'about'

interface SectionConfig {
  id: SettingsSection
  label: string
  icon: React.ComponentType<{ className?: string }>
  description: string
}

const SECTIONS: SectionConfig[] = [
  { id: 'api', label: 'API', icon: Globe, description: 'Backend connection settings' },
  { id: 'weights', label: 'WEIGHTS', icon: Package, description: 'Model checkpoint status' },
  { id: 'paths', label: 'PATHS', icon: FolderOpen, description: 'Output directories' },
  { id: 'datasets', label: 'DATASETS', icon: Database, description: 'Connected datasets' },
  { id: 'compute', label: 'COMPUTE', icon: Cpu, description: 'GPU and processing options' },
  { id: 'appearance', label: 'UI', icon: Palette, description: 'Theme and display preferences' },
  { id: 'storage', label: 'STORAGE', icon: HardDrive, description: 'Cache and data management' },
  { id: 'about', label: 'ABOUT', icon: Info, description: 'Version and documentation' },
]

export function Settings() {
  const {
    theme,
    setTheme,
    extractionPaths,
    setExtractionPaths,
    outputPath,
    setOutputPath,
    addNotification,
    clearDataSource,
    clearRecentItems,
    dataSource,
  } = useAppStore()

  const queryClient = useQueryClient()

  // Active section
  const [activeSection, setActiveSection] = useState<SettingsSection>('api')

  // Local state for form inputs
  const [apiUrl, setApiUrl] = useState('/api')
  const [localWilorPath, setLocalWilorPath] = useState(extractionPaths.wilorCheckpoint || '')
  const [localWilorDetector, setLocalWilorDetector] = useState(extractionPaths.wilorDetector || '')
  const [localNlfPath, setLocalNlfPath] = useState(extractionPaths.nlfCheckpoint || '')
  const [localOutputPath, setLocalOutputPath] = useState(outputPath || '')
  const [batchSize, setBatchSize] = useState(32)
  const [defaultDevice, setDefaultDevice] = useState('cuda:0')
  const [compressOutput, setCompressOutput] = useState(true)
  const [autoDetectFeatures, setAutoDetectFeatures] = useState(true)
  const [cacheDir, setCacheDir] = useState('~/.cache/vltk')
  const [maxCacheSize, setMaxCacheSize] = useState(10)

  // API health check
  const {
    data: apiHealth,
    isLoading: healthLoading,
    isError: hasHealthError,
    refetch: testConnection,
  } = useQuery({
    queryKey: ['api-health-settings'],
    queryFn: api.healthCheck,
    retry: false,
    enabled: false, // Only run manually
  })

  // API info
  const { data: apiInfo } = useQuery({
    queryKey: ['api-info'],
    queryFn: api.getApiInfo,
    retry: 1,
  })

  // Weights status
  const { data: weightsStatus, refetch: refetchWeights } = useQuery({
    queryKey: ['weights-status'],
    queryFn: api.getWeightsStatus,
    staleTime: 60000, // 1 minute
  })

  // Connected datasets
  const { data: connectedDatasets, refetch: refetchConnections } = useQuery({
    queryKey: ['dataset-connections'],
    queryFn: api.listDatasetConnections,
  })

  // Delete connection mutation
  const deleteConnectionMutation = useMutation({
    mutationFn: api.deleteDatasetConnection,
    onSuccess: () => {
      refetchConnections()
      addNotification('success', 'Dataset connection removed')
    },
    onError: (error: Error) => {
      addNotification('error', error.message)
    },
  })

  // Clear all connections mutation
  const clearConnectionsMutation = useMutation({
    mutationFn: api.clearAllConnections,
    onSuccess: (data) => {
      refetchConnections()
      queryClient.invalidateQueries({ queryKey: ['dataset-connections'] })
      queryClient.invalidateQueries({ queryKey: ['dataset-validation'] })
      addNotification('success', `Cleared ${data.deleted_count} dataset connections`)
    },
    onError: (error: Error) => {
      addNotification('error', `Failed to clear connections: ${error.message}`)
    },
  })

  // Clear workspace handler
  const handleClearWorkspace = () => {
    clearDataSource()
    clearRecentItems()
    queryClient.invalidateQueries({ queryKey: ['dataset-validation'] })
    addNotification('success', 'Workspace cleared')
  }

  const [testingConnection, setTestingConnection] = useState(false)

  const handleTestConnection = async () => {
    setTestingConnection(true)
    try {
      await testConnection()
      addNotification('success', 'API connection successful!')
    } catch {
      addNotification('error', 'Failed to connect to API')
    } finally {
      setTestingConnection(false)
    }
  }

  const handleSaveExtractionPaths = () => {
    setExtractionPaths({
      wilorCheckpoint: localWilorPath || undefined,
      wilorDetector: localWilorDetector || undefined,
      nlfCheckpoint: localNlfPath || undefined,
    })
    if (localOutputPath) {
      setOutputPath(localOutputPath)
    }
    addNotification('success', 'Settings saved successfully')
  }

  const handleResetPaths = () => {
    setLocalWilorPath('')
    setLocalWilorDetector('')
    setLocalNlfPath('')
    setLocalOutputPath('')
    setExtractionPaths({})
    setOutputPath('')
    addNotification('info', 'Paths reset to defaults')
  }

  // Toggle switch component
  const Toggle = ({
    checked,
    onChange,
    label,
    description,
  }: {
    checked: boolean
    onChange: (checked: boolean) => void
    label: string
    description: string
  }) => (
    <div className="flex items-center justify-between py-3 border-b border-border/50 last:border-0">
      <div>
        <p className="font-mono text-xs">{label}</p>
        <p className="text-[10px] text-muted-foreground">{description}</p>
      </div>
      <button
        onClick={() => onChange(!checked)}
        className={cn(
          'w-10 h-5 relative transition-colors',
          checked ? 'bg-primary' : 'bg-muted'
        )}
      >
        <span
          className={cn(
            'absolute top-0.5 w-4 h-4 bg-background transition-transform',
            checked ? 'translate-x-5' : 'translate-x-0.5'
          )}
        />
      </button>
    </div>
  )

  // Connection status indicator
  const connectionStatus = hasHealthError ? 'error' : apiHealth ? 'connected' : 'unknown'
  const backendVersion = (apiInfo as { version?: string } | undefined)?.version || 'unknown'

  // Render section content
  const renderSection = () => {
    switch (activeSection) {
      case 'api':
        return (
          <div className="space-y-4">
            {/* API URL */}
            <div>
              <label className="text-[10px] font-mono text-muted-foreground block mb-1">
                API_URL
              </label>
              <div className="flex gap-2">
                <Input
                  value={apiUrl}
                  onChange={(e) => setApiUrl(e.target.value)}
                  placeholder="http://localhost:8000/api"
                  className="flex-1 font-mono text-xs"
                />
                <Tooltip content="Test API connection">
                  <Button
                    variant="tool"
                    size="sm"
                    onClick={handleTestConnection}
                    disabled={testingConnection || healthLoading}
                  >
                    {testingConnection || healthLoading ? (
                      <Loader2 className="w-3 h-3 animate-spin" />
                    ) : (
                      <>
                        <Zap className="w-3 h-3 mr-1" />
                        TEST
                      </>
                    )}
                  </Button>
                </Tooltip>
              </div>
            </div>

            {/* Connection Status */}
            <div className="technical-panel p-3">
              <div className="flex items-center gap-3">
                {connectionStatus === 'error' && (
                  <div className="w-8 h-8 bg-red-500/10 flex items-center justify-center">
                    <XCircle className="w-4 h-4 text-red-500" />
                  </div>
                )}
                {connectionStatus === 'connected' && (
                  <div className="w-8 h-8 bg-green-500/10 flex items-center justify-center">
                    <CheckCircle className="w-4 h-4 text-green-500" />
                  </div>
                )}
                {connectionStatus === 'unknown' && (
                  <div className="w-8 h-8 bg-muted flex items-center justify-center">
                    <Server className="w-4 h-4 text-muted-foreground" />
                  </div>
                )}
                <div>
                  {connectionStatus === 'error' && (
                    <>
                      <p className="font-mono text-xs text-red-500">CONNECTION_FAILED</p>
                      <p className="text-[10px] text-muted-foreground">
                        Backend unreachable at {apiUrl}
                      </p>
                    </>
                  )}
                  {connectionStatus === 'connected' && apiHealth && (
                    <>
                      <p className="font-mono text-xs text-green-500">CONNECTED</p>
                      <p className="text-[10px] text-muted-foreground">
                        Last: {new Date(apiHealth.timestamp).toLocaleTimeString()}
                      </p>
                    </>
                  )}
                  {connectionStatus === 'unknown' && (
                    <>
                      <p className="font-mono text-xs">NOT_TESTED</p>
                      <p className="text-[10px] text-muted-foreground">
                        Click TEST to verify connection
                      </p>
                    </>
                  )}
                </div>
              </div>
            </div>

            {/* API Info */}
            {backendVersion !== 'unknown' && (
              <div className="space-y-1">
                <div className="flex justify-between items-center py-2 border-b border-border/50">
                  <span className="text-[10px] font-mono text-muted-foreground">BACKEND_VERSION</span>
                  <span className="font-mono text-xs">{backendVersion}</span>
                </div>
              </div>
            )}
          </div>
        )

      case 'weights':
        return (
          <div className="space-y-4">
            <div className="flex items-center justify-between mb-2">
              <p className="text-[10px] text-muted-foreground">
                Bundled model weights used for extraction
              </p>
              <Button variant="ghost" size="sm" onClick={() => refetchWeights()}>
                <RefreshCw className="w-3 h-3" />
              </Button>
            </div>

            <div className="space-y-2">
              {weightsStatus ? (
                Object.entries(weightsStatus).map(([name, status]) => (
                  <div
                    key={name}
                    className="flex items-center justify-between p-2 bg-muted/50"
                  >
                    <div className="flex items-center gap-2">
                      {status.exists ? (
                        <CheckCircle className="w-3 h-3 text-green-500" />
                      ) : (
                        <XCircle className="w-3 h-3 text-red-500" />
                      )}
                      <div>
                        <p className="font-mono text-xs">{name}</p>
                        <p className="text-[10px] text-muted-foreground">
                          {status.description}
                        </p>
                      </div>
                    </div>
                    <div className="text-right">
                      {status.exists ? (
                        <>
                          <span className="text-[10px] text-green-500 font-mono">
                            {status.source.toUpperCase()}
                          </span>
                          <p className="text-[10px] text-muted-foreground">
                            {status.size_mb.toFixed(1)} MB
                          </p>
                        </>
                      ) : (
                        <span className="text-[10px] text-red-500 font-mono">
                          MISSING
                        </span>
                      )}
                    </div>
                  </div>
                ))
              ) : (
                <div className="py-4 text-center text-muted-foreground">
                  <Loader2 className="w-4 h-4 mx-auto mb-2 animate-spin" />
                  <p className="text-xs">Loading weight status...</p>
                </div>
              )}
            </div>

            <div className="technical-panel p-3 mt-4">
              <p className="text-[10px] text-muted-foreground">
                Weights are loaded from <code className="bg-muted px-1">vltk/weights/</code> or
                overridden via environment variables (VLTK_WILOR_CHECKPOINT, etc.)
              </p>
            </div>
          </div>
        )

      case 'paths':
        return (
          <div className="space-y-4">
            <div>
              <label className="text-[10px] font-mono text-muted-foreground block mb-1">
                OUTPUT_DIR
              </label>
              <Input
                value={localOutputPath}
                onChange={(e) => setLocalOutputPath(e.target.value)}
                placeholder="/path/to/output/features"
                className="font-mono text-xs"
              />
              <p className="text-[10px] text-muted-foreground mt-1">
                Where extracted features will be saved
              </p>
            </div>

            <div className="flex gap-2 pt-2">
              <Button variant="tool" size="sm" onClick={handleSaveExtractionPaths}>
                <Save className="w-3 h-3 mr-1" />
                SAVE
              </Button>
              <Button variant="outline" size="sm" onClick={handleResetPaths}>
                <RotateCcw className="w-3 h-3 mr-1" />
                RESET
              </Button>
            </div>
          </div>
        )

      case 'datasets':
        const datasets = Object.values(connectedDatasets || {})
        return (
          <div className="space-y-4">
            <p className="text-[10px] text-muted-foreground">
              Manage your connected datasets
            </p>

            {datasets.length === 0 ? (
              <div className="py-6 text-center technical-panel">
                <Database className="w-8 h-8 mx-auto mb-2 text-muted-foreground/50" />
                <p className="text-xs text-muted-foreground">
                  No datasets connected yet
                </p>
                <p className="text-[10px] text-muted-foreground mt-1">
                  Use the Data page to connect datasets
                </p>
              </div>
            ) : (
              <div className="space-y-2">
                {datasets.map((conn) => (
                  <div
                    key={conn.name}
                    className="flex items-center justify-between p-3 bg-muted/50"
                  >
                    <div>
                      <div className="flex items-center gap-2">
                        <Database className="w-3 h-3 text-primary" />
                        <span className="font-mono text-xs font-medium">{conn.name}</span>
                        <span className="text-[10px] bg-muted px-1.5 py-0.5">
                          {conn.language.toUpperCase()}
                        </span>
                      </div>
                      <p className="text-[10px] text-muted-foreground mt-1 truncate max-w-xs">
                        {conn.video_root}
                      </p>
                      <p className="text-[10px] text-muted-foreground">
                        {conn.video_count} videos
                        {conn.annotation_count > 0 && ` • ${conn.annotation_count} annotations`}
                        {conn.feature_count > 0 && ` • ${conn.feature_count} features`}
                      </p>
                    </div>
                    <Button
                      variant="ghost"
                      size="icon"
                      className="h-6 w-6 text-muted-foreground hover:text-red-500"
                      onClick={() => {
                        if (confirm(`Remove connection to "${conn.name}"?`)) {
                          deleteConnectionMutation.mutate(conn.name)
                        }
                      }}
                    >
                      <Trash2 className="w-3 h-3" />
                    </Button>
                  </div>
                ))}
              </div>
            )}
          </div>
        )

      case 'compute':
        return (
          <div className="space-y-4">
            <div>
              <label className="text-[10px] font-mono text-muted-foreground block mb-1">
                DEFAULT_DEVICE
              </label>
              <select
                className="w-full h-8 bg-muted border-0 px-2 font-mono text-xs focus:outline-none focus:ring-1 focus:ring-primary"
                value={defaultDevice}
                onChange={(e) => setDefaultDevice(e.target.value)}
              >
                <option value="cuda:0">cuda:0</option>
                <option value="cuda:1">cuda:1</option>
                <option value="cpu">cpu</option>
                <option value="auto">auto</option>
              </select>
            </div>

            <div>
              <label className="text-[10px] font-mono text-muted-foreground block mb-1">
                BATCH_SIZE
              </label>
              <Input
                type="number"
                value={batchSize}
                onChange={(e) => setBatchSize(Number(e.target.value))}
                min={1}
                max={256}
                className="font-mono text-xs"
              />
              <p className="text-[10px] text-muted-foreground mt-1">
                Larger values = faster processing, more VRAM
              </p>
            </div>

            <Toggle
              checked={compressOutput}
              onChange={setCompressOutput}
              label="COMPRESS_OUTPUT"
              description="Use LZ4 compression for H5 files"
            />

            <Toggle
              checked={autoDetectFeatures}
              onChange={setAutoDetectFeatures}
              label="AUTO_DETECT"
              description="Scan for existing features on load"
            />
          </div>
        )

      case 'appearance':
        return (
          <div className="space-y-4">
            <div>
              <label className="text-[10px] font-mono text-muted-foreground block mb-2">
                THEME
              </label>
              <div className="flex gap-1">
                <button
                  onClick={() => setTheme('light')}
                  className={cn(
                    'flex-1 py-2 font-mono text-xs transition-colors flex items-center justify-center gap-2',
                    theme === 'light'
                      ? 'bg-primary text-primary-foreground'
                      : 'bg-muted hover:bg-muted/80'
                  )}
                >
                  <Sun className="w-3 h-3" />
                  LIGHT
                </button>
                <button
                  onClick={() => setTheme('dark')}
                  className={cn(
                    'flex-1 py-2 font-mono text-xs transition-colors flex items-center justify-center gap-2',
                    theme === 'dark'
                      ? 'bg-primary text-primary-foreground'
                      : 'bg-muted hover:bg-muted/80'
                  )}
                >
                  <Moon className="w-3 h-3" />
                  DARK
                </button>
              </div>
            </div>

            <div className="technical-panel p-3">
              <div className="flex items-center gap-2 mb-2">
                <Monitor className="w-3 h-3" />
                <span className="font-mono text-xs">DISPLAY_INFO</span>
              </div>
              <div className="space-y-1 text-[10px] font-mono text-muted-foreground">
                <p>Resolution: {window.innerWidth}x{window.innerHeight}</p>
                <p>Pixel Ratio: {window.devicePixelRatio}x</p>
                <p>Color Scheme: {theme}</p>
              </div>
            </div>
          </div>
        )

      case 'storage':
        return (
          <div className="space-y-4">
            <div>
              <label className="text-[10px] font-mono text-muted-foreground block mb-1">
                CACHE_DIR
              </label>
              <Input
                value={cacheDir}
                onChange={(e) => setCacheDir(e.target.value)}
                placeholder="~/.cache/vltk"
                className="font-mono text-xs"
              />
            </div>

            <div>
              <label className="text-[10px] font-mono text-muted-foreground block mb-1">
                MAX_CACHE_SIZE_GB
              </label>
              <Input
                type="number"
                value={maxCacheSize}
                onChange={(e) => setMaxCacheSize(Number(e.target.value))}
                className="font-mono text-xs"
              />
              <p className="text-[10px] text-muted-foreground mt-1">0 = unlimited</p>
            </div>

            <div className="technical-panel p-3">
              <div className="flex items-center gap-2 mb-2">
                <Database className="w-3 h-3" />
                <span className="font-mono text-xs">STORAGE_STATUS</span>
              </div>
              <div className="space-y-1 text-[10px] font-mono text-muted-foreground">
                <p>LocalStorage: {(localStorage.length * 2 / 1024).toFixed(1)}KB used</p>
                <p>IndexedDB: checking...</p>
              </div>
            </div>

            <div className="space-y-2 pt-2 border-t border-border/50">
              <p className="text-[10px] font-mono text-muted-foreground mb-2">CLEAR_OPTIONS</p>

              {/* Clear Browser Cache */}
              <Button
                variant="outline"
                size="sm"
                className="font-mono text-xs w-full justify-start"
                onClick={() => {
                  localStorage.clear()
                  sessionStorage.clear()
                  window.location.reload()
                }}
              >
                <RotateCcw className="w-3 h-3 mr-2" />
                CLEAR_BROWSER_CACHE
              </Button>

              {/* Clear Workspace */}
              <Button
                variant="outline"
                size="sm"
                className="font-mono text-xs w-full justify-start"
                onClick={handleClearWorkspace}
                disabled={dataSource.type === 'none'}
              >
                <Trash2 className="w-3 h-3 mr-2" />
                CLEAR_WORKSPACE
                {dataSource.type !== 'none' && (
                  <span className="ml-auto text-muted-foreground">
                    ({dataSource.videos.length} videos)
                  </span>
                )}
              </Button>

              {/* Clear All Connections */}
              <Button
                variant="outline"
                size="sm"
                className="font-mono text-xs w-full justify-start text-orange-600 hover:text-orange-700 hover:border-orange-500"
                onClick={() => {
                  if (window.confirm('Remove all dataset connections? You will need to reconnect them.')) {
                    clearConnectionsMutation.mutate()
                  }
                }}
                disabled={clearConnectionsMutation.isPending || !connectedDatasets || Object.keys(connectedDatasets).length === 0}
              >
                {clearConnectionsMutation.isPending ? (
                  <Loader2 className="w-3 h-3 mr-2 animate-spin" />
                ) : (
                  <Trash2 className="w-3 h-3 mr-2" />
                )}
                CLEAR_ALL_CONNECTIONS
                {connectedDatasets && Object.keys(connectedDatasets).length > 0 && (
                  <span className="ml-auto">
                    ({Object.keys(connectedDatasets).length})
                  </span>
                )}
              </Button>

              {/* Full Reset */}
              <Button
                variant="outline"
                size="sm"
                className="font-mono text-xs w-full justify-start text-red-600 hover:text-red-700 hover:border-red-500"
                onClick={() => {
                  if (window.confirm('Clear ALL data? This will remove workspace, connections, and browser cache.')) {
                    clearDataSource()
                    clearRecentItems()
                    clearConnectionsMutation.mutate()
                    localStorage.clear()
                    sessionStorage.clear()
                    setTimeout(() => window.location.reload(), 500)
                  }
                }}
              >
                <Trash2 className="w-3 h-3 mr-2" />
                FULL_RESET
              </Button>
            </div>
          </div>
        )

      case 'about':
        return (
          <div className="space-y-4">
            {/* Version info table */}
            <div className="data-table">
              <table className="w-full">
                <tbody>
                  <tr>
                    <td className="text-muted-foreground">FRONTEND</td>
                    <td className="text-right">{APP_VERSION}</td>
                  </tr>
                  <tr>
                    <td className="text-muted-foreground">BACKEND</td>
                    <td className="text-right">
                      {backendVersion}
                    </td>
                  </tr>
                  <tr>
                    <td className="text-muted-foreground">STATUS</td>
                    <td className="text-right">
                      {hasHealthError ? (
                        <span className="text-red-500">OFFLINE</span>
                      ) : apiHealth ? (
                        <span className="text-green-500">ONLINE</span>
                      ) : (
                        <span>UNKNOWN</span>
                      )}
                    </td>
                  </tr>
                </tbody>
              </table>
            </div>

            {/* Description */}
            <div className="technical-panel p-3">
              <p className="text-[10px] text-muted-foreground leading-relaxed">
                Visual Language Toolkit (VLTK) - Tools for sign language video processing
                and analysis. Built for researchers and linguists working with sign language
                corpora.
              </p>
            </div>

            {/* Links */}
            <div className="space-y-2">
              <a
                href={GITHUB_URL}
                target="_blank"
                rel="noopener noreferrer"
                className="flex items-center justify-between p-2 bg-muted hover:bg-muted/80 transition-colors"
              >
                <div className="flex items-center gap-2">
                  <Terminal className="w-4 h-4" />
                  <span className="font-mono text-xs">GITHUB</span>
                </div>
                <ExternalLink className="w-3 h-3 text-muted-foreground" />
              </a>
              <a
                href={DOCS_URL}
                target="_blank"
                rel="noopener noreferrer"
                className="flex items-center justify-between p-2 bg-muted hover:bg-muted/80 transition-colors"
              >
                <div className="flex items-center gap-2">
                  <Info className="w-4 h-4" />
                  <span className="font-mono text-xs">DOCUMENTATION</span>
                </div>
                <ExternalLink className="w-3 h-3 text-muted-foreground" />
              </a>
            </div>

            {/* License */}
            <div className="text-[10px] font-mono text-muted-foreground p-2 bg-muted">
              MIT License - Free for academic and commercial use
            </div>
          </div>
        )

      default:
        return null
    }
  }

  return (
    <div className="h-full flex bg-background">
      {/* Left sidebar - Section navigation */}
      <div className="w-56 border-r bg-card/50 flex flex-col">
        <div className="p-4 border-b">
          <div className="flex items-center gap-2">
            <Settings2 className="w-4 h-4 text-primary" />
            <span className="font-mono text-sm font-medium">SETTINGS</span>
          </div>
        </div>

        <nav className="flex-1 p-2 space-y-0.5">
          {SECTIONS.map((section) => {
            const Icon = section.icon
            const isActive = activeSection === section.id
            return (
              <button
                key={section.id}
                onClick={() => setActiveSection(section.id)}
                className={cn(
                  'w-full flex items-center gap-2 px-3 py-2 text-left transition-colors',
                  isActive ? 'bg-muted text-foreground' : 'text-muted-foreground hover:bg-muted/50'
                )}
              >
                <Icon className="w-4 h-4" />
                <div className="flex-1 min-w-0">
                  <p className="font-mono text-xs">{section.label}</p>
                  <p className="text-[10px] text-muted-foreground truncate">
                    {section.description}
                  </p>
                </div>
                {isActive && <ChevronRight className="w-3 h-3" />}
              </button>
            )
          })}
        </nav>

        {/* Bottom status */}
        <div className="p-3 border-t text-[10px] font-mono text-muted-foreground">
          <p>v{APP_VERSION}</p>
          <p className={cn(hasHealthError ? 'text-red-500' : apiHealth ? 'text-green-500' : '')}>
            API: {hasHealthError ? 'OFFLINE' : apiHealth ? 'ONLINE' : 'UNKNOWN'}
          </p>
        </div>
      </div>

      {/* Main content area */}
      <div className="flex-1 flex flex-col">
        {/* Section header */}
        <div className="p-4 border-b bg-card/30">
          <div className="flex items-center gap-2">
            {(() => {
              const section = SECTIONS.find((s) => s.id === activeSection)
              if (!section) return null
              const Icon = section.icon
              return (
                <>
                  <Icon className="w-4 h-4 text-primary" />
                  <h2 className="font-mono text-sm font-medium">{section.label}</h2>
                  <span className="text-xs text-muted-foreground">— {section.description}</span>
                </>
              )
            })()}
          </div>
        </div>

        {/* Section content */}
        <div className="flex-1 overflow-auto p-6">
          <Card variant="technical" className="max-w-xl">
            <CardHeader className="py-3 px-4">
              <CardTitle className="text-xs font-mono">CONFIGURATION</CardTitle>
            </CardHeader>
            <CardContent className="p-4">{renderSection()}</CardContent>
          </Card>
        </div>
      </div>
    </div>
  )
}
