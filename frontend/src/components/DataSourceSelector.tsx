import { useState, useCallback, useRef } from 'react'
import { useQuery } from '@tanstack/react-query'
import {
  Database,
  FolderOpen,
  Upload,
  Search,
  Video,
  Check,
  ChevronRight,
  X,
  Loader2,
  FileVideo,
  Plus,
  User,
} from 'lucide-react'
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/Card'
import { Button } from '@/components/ui/Button'
import { Input } from '@/components/ui/Input'
import { useAppStore, DataSource } from '@/stores/appStore'
import * as api from '@/api'
import type { VideoInfo } from '@/types'
import { formatFileSize } from '@/lib/utils'
import { DatasetConnectionWizard } from './DatasetConnectionWizard'

const AVAILABLE_DATASETS = [
  { id: 'bslcp', name: 'BSLCP', description: 'British Sign Language Corpus Project', languages: ['BSL'] },
  { id: 'bobsl', name: 'BOBSL', description: 'BBC-Oxford BSL Dataset', languages: ['BSL'] },
  { id: 'asldict', name: 'ASL Dictionary', description: 'ASL Dictionary Dataset', languages: ['ASL'] },
]

type SelectionMode = 'choose' | 'dataset' | 'local' | 'upload' | 'connect'

export function DataSourceSelector({ onComplete }: { onComplete?: () => void }) {
  const [mode, setMode] = useState<SelectionMode>('choose')
  const { setDataSource, dataSource, addNotification } = useAppStore()

  const handleDataSourceSelected = useCallback((source: DataSource) => {
    setDataSource(source)
    addNotification('success', `Loaded ${source.videos.length} videos from ${source.datasetName || source.rootPath || 'uploaded files'}`)
    onComplete?.()
  }, [setDataSource, addNotification, onComplete])

  // Query for user-connected datasets
  const { data: connectedDatasets, refetch: refetchConnections } = useQuery({
    queryKey: ['dataset-connections'],
    queryFn: api.listDatasetConnections,
  })

  const handleConnectionComplete = useCallback(async (connection: api.DatasetConnection) => {
    // Load videos from the newly connected dataset
    try {
      const result = await api.getConnectedDatasetVideos(connection.name)
      const videos: VideoInfo[] = result.videos.map(v => ({
        path: v.path,
        name: v.name,
        size_mb: v.size_mb || 0,
      }))

      setDataSource({
        type: 'local',
        datasetName: connection.name,
        rootPath: connection.video_root,
        videos,
      })
      onComplete?.()
    } catch {
      addNotification('error', 'Failed to load videos from connected dataset')
    }
    refetchConnections()
    setMode('choose')
  }, [setDataSource, addNotification, onComplete, refetchConnections])

  if (mode === 'connect') {
    return (
      <DatasetConnectionWizard
        onComplete={handleConnectionComplete}
        onCancel={() => setMode('choose')}
      />
    )
  }

  if (mode === 'choose') {
    const userDatasets = Object.values(connectedDatasets || {})

    return (
      <div className="space-y-6">
        <div className="text-center mb-8">
          <h2 className="text-2xl font-bold mb-2">Select Data Source</h2>
          <p className="text-muted-foreground">
            Choose how you want to load your sign language videos
          </p>
        </div>

        {/* Connect New Dataset button */}
        <div className="flex justify-center">
          <Button
            variant="outline"
            onClick={() => setMode('connect')}
            className="gap-2"
          >
            <Plus className="w-4 h-4" />
            Connect New Dataset
          </Button>
        </div>

        {/* User-connected datasets */}
        {userDatasets.length > 0 && (
          <div className="space-y-3">
            <h3 className="text-sm font-medium flex items-center gap-2">
              <User className="w-4 h-4" />
              Your Datasets
            </h3>
            <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-3">
              {userDatasets.map((conn) => (
                <Card
                  key={conn.name}
                  className="cursor-pointer hover:border-primary transition-colors group"
                  onClick={async () => {
                    try {
                      const result = await api.getConnectedDatasetVideos(conn.name)
                      const videos: VideoInfo[] = result.videos.map(v => ({
                        path: v.path,
                        name: v.name,
                        size_mb: v.size_mb || 0,
                      }))
                      handleDataSourceSelected({
                        type: 'local',
                        datasetName: conn.name,
                        rootPath: conn.video_root,
                        videos,
                      })
                    } catch (error) {
                      addNotification('error', `Failed to load dataset: ${conn.name}`)
                    }
                  }}
                >
                  <CardContent className="py-3">
                    <div className="flex items-center justify-between">
                      <div className="flex items-center gap-2">
                        <Database className="w-4 h-4 text-primary" />
                        <span className="font-mono text-sm">{conn.name}</span>
                      </div>
                      <span className="text-xs text-muted-foreground bg-muted px-2 py-0.5">
                        {conn.language.toUpperCase()}
                      </span>
                    </div>
                    <p className="text-xs text-muted-foreground mt-1 truncate">
                      {conn.video_count} videos
                      {conn.annotation_count > 0 && ` • ${conn.annotation_count} annotations`}
                    </p>
                  </CardContent>
                </Card>
              ))}
            </div>
          </div>
        )}

        {/* Standard options */}
        <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
          <SourceOption
            icon={Database}
            title="Use Dataset"
            description="Select from available sign language datasets (BSLCP, BOBSL, etc.)"
            onClick={() => setMode('dataset')}
            color="blue"
          />
          <SourceOption
            icon={FolderOpen}
            title="Browse Local Files"
            description="Scan a directory on your computer for video files"
            onClick={() => setMode('local')}
            color="green"
          />
          <SourceOption
            icon={Upload}
            title="Upload Videos"
            description="Drag and drop or select video files to upload"
            onClick={() => setMode('upload')}
            color="purple"
          />
        </div>

        {dataSource.type !== 'none' && (
          <div className="mt-6 p-4 bg-muted rounded-lg">
            <div className="flex items-center justify-between">
              <div>
                <p className="text-sm font-medium">Current data source:</p>
                <p className="text-sm text-muted-foreground">
                  {dataSource.datasetName || dataSource.rootPath || 'Uploaded files'} ({dataSource.videos.length} videos)
                </p>
              </div>
              <Button variant="outline" size="sm" onClick={onComplete}>
                Continue with current
              </Button>
            </div>
          </div>
        )}
      </div>
    )
  }

  if (mode === 'dataset') {
    return (
      <DatasetSelector
        onSelect={handleDataSourceSelected}
        onBack={() => setMode('choose')}
      />
    )
  }

  if (mode === 'local') {
    return (
      <LocalFileSelector
        onSelect={handleDataSourceSelected}
        onBack={() => setMode('choose')}
      />
    )
  }

  if (mode === 'upload') {
    return (
      <UploadSelector
        onSelect={handleDataSourceSelected}
        onBack={() => setMode('choose')}
      />
    )
  }

  return null
}

function SourceOption({
  icon: Icon,
  title,
  description,
  onClick,
  color,
}: {
  icon: React.ComponentType<{ className?: string }>
  title: string
  description: string
  onClick: () => void
  color: 'blue' | 'green' | 'purple'
}) {
  const colorClasses = {
    blue: 'bg-blue-500/10 text-blue-500 group-hover:bg-blue-500/20',
    green: 'bg-green-500/10 text-green-500 group-hover:bg-green-500/20',
    purple: 'bg-purple-500/10 text-purple-500 group-hover:bg-purple-500/20',
  }

  return (
    <Card
      className="cursor-pointer group hover:border-primary transition-colors"
      onClick={onClick}
    >
      <CardContent className="pt-6">
        <div className="flex flex-col items-center text-center">
          <div className={`p-4 rounded-full mb-4 transition-colors ${colorClasses[color]}`}>
            <Icon className="w-8 h-8" />
          </div>
          <h3 className="font-semibold mb-2">{title}</h3>
          <p className="text-sm text-muted-foreground">{description}</p>
        </div>
      </CardContent>
    </Card>
  )
}

function DatasetSelector({
  onSelect,
  onBack,
}: {
  onSelect: (source: DataSource) => void
  onBack: () => void
}) {
  const [selectedDataset, setSelectedDataset] = useState<string | null>(null)
  const [isLoading, setIsLoading] = useState(false)

  const { data: samplesData } = useQuery({
    queryKey: ['dataset-samples', selectedDataset],
    queryFn: () => api.getDatasetSamples(selectedDataset!, 'all', 100, 0),
    enabled: !!selectedDataset,
  })

  const handleConfirm = async () => {
    if (!selectedDataset || !samplesData) return

    setIsLoading(true)
    try {
      const dataset = AVAILABLE_DATASETS.find(d => d.id === selectedDataset)

      // Convert samples to VideoInfo format
      const videos: VideoInfo[] = samplesData.samples
        .filter(s => s.has_video && s.video_path)
        .map(s => ({
          path: s.video_path!,
          name: s.id,
          size_mb: 0,
        }))

      onSelect({
        type: 'dataset',
        datasetId: selectedDataset,
        datasetName: dataset?.name || selectedDataset,
        videos,
        samples: samplesData.samples,
      })
    } finally {
      setIsLoading(false)
    }
  }

  return (
    <div className="space-y-6">
      <div className="flex items-center gap-4 mb-6">
        <Button variant="ghost" size="sm" onClick={onBack}>
          <ChevronRight className="w-4 h-4 rotate-180 mr-1" />
          Back
        </Button>
        <h2 className="text-xl font-bold">Select Dataset</h2>
      </div>

      <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
        {AVAILABLE_DATASETS.map((dataset) => (
          <Card
            key={dataset.id}
            className={`cursor-pointer transition-colors ${
              selectedDataset === dataset.id
                ? 'border-primary bg-primary/5'
                : 'hover:border-muted-foreground/50'
            }`}
            onClick={() => setSelectedDataset(dataset.id)}
          >
            <CardHeader className="pb-2">
              <div className="flex items-center justify-between">
                <CardTitle className="text-base flex items-center gap-2">
                  <Database className="w-4 h-4" />
                  {dataset.name}
                </CardTitle>
                {selectedDataset === dataset.id && (
                  <Check className="w-5 h-5 text-primary" />
                )}
              </div>
              <CardDescription className="text-xs">{dataset.description}</CardDescription>
            </CardHeader>
            <CardContent>
              <div className="flex gap-1">
                {dataset.languages.map((lang) => (
                  <span
                    key={lang}
                    className="px-2 py-0.5 bg-primary/10 text-primary text-xs rounded"
                  >
                    {lang}
                  </span>
                ))}
              </div>
            </CardContent>
          </Card>
        ))}
      </div>

      {selectedDataset && samplesData && (
        <Card>
          <CardContent className="py-4">
            <div className="flex items-center justify-between">
              <div>
                <p className="font-medium">{samplesData.total} samples available</p>
                <p className="text-sm text-muted-foreground">
                  {samplesData.samples.filter(s => s.has_video).length} with video files
                </p>
              </div>
              <Button onClick={handleConfirm} disabled={isLoading}>
                {isLoading ? (
                  <>
                    <Loader2 className="w-4 h-4 mr-2 animate-spin" />
                    Loading...
                  </>
                ) : (
                  <>
                    Use This Dataset
                    <ChevronRight className="w-4 h-4 ml-1" />
                  </>
                )}
              </Button>
            </div>
          </CardContent>
        </Card>
      )}
    </div>
  )
}

function LocalFileSelector({
  onSelect,
  onBack,
}: {
  onSelect: (source: DataSource) => void
  onBack: () => void
}) {
  const [rootPath, setRootPath] = useState('')
  const [isScanning, setIsScanning] = useState(false)
  const [discoveredVideos, setDiscoveredVideos] = useState<VideoInfo[]>([])

  const handleScan = async () => {
    if (!rootPath) return

    setIsScanning(true)
    try {
      const result = await api.discoverVideos(rootPath, true)
      setDiscoveredVideos(result.videos)
    } catch (error) {
      console.error('Failed to scan directory:', error)
    } finally {
      setIsScanning(false)
    }
  }

  const handleConfirm = () => {
    if (discoveredVideos.length === 0) return

    onSelect({
      type: 'local',
      rootPath,
      videos: discoveredVideos,
    })
  }

  return (
    <div className="space-y-6">
      <div className="flex items-center gap-4 mb-6">
        <Button variant="ghost" size="sm" onClick={onBack}>
          <ChevronRight className="w-4 h-4 rotate-180 mr-1" />
          Back
        </Button>
        <h2 className="text-xl font-bold">Browse Local Files</h2>
      </div>

      <Card>
        <CardHeader>
          <CardTitle className="text-base flex items-center gap-2">
            <FolderOpen className="w-5 h-5" />
            Enter Directory Path
          </CardTitle>
          <CardDescription>
            Enter the path to a directory containing video files
          </CardDescription>
        </CardHeader>
        <CardContent className="space-y-4">
          <div className="flex gap-2">
            <Input
              value={rootPath}
              onChange={(e) => setRootPath(e.target.value)}
              placeholder="/path/to/videos"
              className="flex-1"
            />
            <Button onClick={handleScan} disabled={!rootPath || isScanning}>
              {isScanning ? (
                <Loader2 className="w-4 h-4 animate-spin" />
              ) : (
                <>
                  <Search className="w-4 h-4 mr-2" />
                  Scan
                </>
              )}
            </Button>
          </div>

          {discoveredVideos.length > 0 && (
            <div className="mt-4">
              <div className="flex items-center justify-between mb-2">
                <p className="text-sm font-medium">
                  Found {discoveredVideos.length} videos
                </p>
                <p className="text-sm text-muted-foreground">
                  Total: {formatFileSize(discoveredVideos.reduce((acc, v) => acc + v.size_mb * 1024 * 1024, 0))}
                </p>
              </div>
              <div className="max-h-48 overflow-auto space-y-1">
                {discoveredVideos.slice(0, 20).map((video) => (
                  <div
                    key={video.path}
                    className="flex items-center gap-2 p-2 bg-muted/50 rounded text-sm"
                  >
                    <Video className="w-4 h-4 text-muted-foreground" />
                    <span className="truncate flex-1">{video.name}</span>
                    <span className="text-muted-foreground">{formatFileSize(video.size_mb * 1024 * 1024)}</span>
                  </div>
                ))}
                {discoveredVideos.length > 20 && (
                  <p className="text-xs text-muted-foreground text-center py-2">
                    +{discoveredVideos.length - 20} more videos
                  </p>
                )}
              </div>
            </div>
          )}
        </CardContent>
      </Card>

      {discoveredVideos.length > 0 && (
        <div className="flex justify-end">
          <Button onClick={handleConfirm}>
            Use These Videos
            <ChevronRight className="w-4 h-4 ml-1" />
          </Button>
        </div>
      )}
    </div>
  )
}

function UploadSelector({
  onSelect,
  onBack,
}: {
  onSelect: (source: DataSource) => void
  onBack: () => void
}) {
  const [uploadedFiles, setUploadedFiles] = useState<File[]>([])
  const [isDragging, setIsDragging] = useState(false)
  const fileInputRef = useRef<HTMLInputElement>(null)

  const handleFiles = (files: FileList | null) => {
    if (!files) return

    const videoFiles = Array.from(files).filter(f =>
      /\.(mp4|mov|avi|mkv|webm)$/i.test(f.name)
    )

    setUploadedFiles(prev => [...prev, ...videoFiles])
  }

  const handleDrop = (e: React.DragEvent) => {
    e.preventDefault()
    setIsDragging(false)
    handleFiles(e.dataTransfer.files)
  }

  const handleDragOver = (e: React.DragEvent) => {
    e.preventDefault()
    setIsDragging(true)
  }

  const handleDragLeave = () => {
    setIsDragging(false)
  }

  const removeFile = (index: number) => {
    setUploadedFiles(prev => prev.filter((_, i) => i !== index))
  }

  const handleConfirm = () => {
    if (uploadedFiles.length === 0) return

    // Create VideoInfo from uploaded files
    // Note: In a real app, you'd upload these to the server first
    const videos: VideoInfo[] = uploadedFiles.map(f => ({
      path: URL.createObjectURL(f), // Temporary URL for preview
      name: f.name,
      size_mb: f.size / (1024 * 1024),
    }))

    onSelect({
      type: 'uploaded',
      videos,
    })
  }

  return (
    <div className="space-y-6">
      <div className="flex items-center gap-4 mb-6">
        <Button variant="ghost" size="sm" onClick={onBack}>
          <ChevronRight className="w-4 h-4 rotate-180 mr-1" />
          Back
        </Button>
        <h2 className="text-xl font-bold">Upload Videos</h2>
      </div>

      <Card>
        <CardContent className="pt-6">
          <div
            className={`border-2 border-dashed rounded-lg p-8 text-center transition-colors ${
              isDragging
                ? 'border-primary bg-primary/5'
                : 'border-muted-foreground/25 hover:border-muted-foreground/50'
            }`}
            onDrop={handleDrop}
            onDragOver={handleDragOver}
            onDragLeave={handleDragLeave}
          >
            <input
              ref={fileInputRef}
              type="file"
              accept="video/*"
              multiple
              className="hidden"
              onChange={(e) => handleFiles(e.target.files)}
            />

            <Upload className="w-12 h-12 mx-auto mb-4 text-muted-foreground" />
            <p className="text-lg font-medium mb-2">
              Drag and drop video files here
            </p>
            <p className="text-sm text-muted-foreground mb-4">
              or click to browse your computer
            </p>
            <Button variant="outline" onClick={() => fileInputRef.current?.click()}>
              Select Files
            </Button>
          </div>

          {uploadedFiles.length > 0 && (
            <div className="mt-6">
              <p className="text-sm font-medium mb-2">
                {uploadedFiles.length} file{uploadedFiles.length !== 1 ? 's' : ''} selected
              </p>
              <div className="space-y-2 max-h-48 overflow-auto">
                {uploadedFiles.map((file, index) => (
                  <div
                    key={index}
                    className="flex items-center gap-2 p-2 bg-muted/50 rounded"
                  >
                    <FileVideo className="w-4 h-4 text-muted-foreground" />
                    <span className="flex-1 truncate text-sm">{file.name}</span>
                    <span className="text-xs text-muted-foreground">
                      {formatFileSize(file.size)}
                    </span>
                    <Button
                      variant="ghost"
                      size="icon"
                      className="h-6 w-6"
                      onClick={() => removeFile(index)}
                    >
                      <X className="w-3 h-3" />
                    </Button>
                  </div>
                ))}
              </div>
            </div>
          )}
        </CardContent>
      </Card>

      {uploadedFiles.length > 0 && (
        <div className="flex justify-end">
          <Button onClick={handleConfirm}>
            Use These Videos
            <ChevronRight className="w-4 h-4 ml-1" />
          </Button>
        </div>
      )}
    </div>
  )
}
