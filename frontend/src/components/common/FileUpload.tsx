import { useState, useCallback, useRef, useEffect } from 'react'
import { useMutation } from '@tanstack/react-query'
import {
  Upload,
  FileVideo,
  FileText,
  X,
  CheckCircle,
  AlertCircle,
  Loader2,
  Trash2,
  UploadCloud,
} from 'lucide-react'
import { Button } from '@/components/ui/Button'
import { Progress } from '@/components/ui/Progress'
import { cn, formatFileSize } from '@/lib/utils'
import * as api from '@/api'
import type { VideoInfo } from '@/types'

interface UploadedFile {
  id: string
  file: File
  type: 'video' | 'elan'
  status: 'pending' | 'uploading' | 'completed' | 'error'
  progress: number
  error?: string
  serverPath?: string
  uploadSpeed?: number // bytes per second
  startTime?: number
}

interface FileUploadProps {
  onFilesUploaded?: (videos: VideoInfo[]) => void
  accept?: 'video' | 'elan' | 'all'
  className?: string
}

const VIDEO_EXTENSIONS = ['.mp4', '.mov', '.avi', '.mkv', '.webm']
const ELAN_EXTENSIONS = ['.eaf', '.pfsx']

function formatSpeed(bytesPerSecond: number): string {
  if (bytesPerSecond < 1024) return `${bytesPerSecond.toFixed(0)} B/s`
  if (bytesPerSecond < 1024 * 1024) return `${(bytesPerSecond / 1024).toFixed(1)} KB/s`
  return `${(bytesPerSecond / (1024 * 1024)).toFixed(1)} MB/s`
}

function formatTimeRemaining(seconds: number): string {
  if (seconds < 60) return `${Math.ceil(seconds)}s remaining`
  if (seconds < 3600) return `${Math.ceil(seconds / 60)}m remaining`
  return `${Math.floor(seconds / 3600)}h ${Math.ceil((seconds % 3600) / 60)}m remaining`
}

export function FileUpload({ onFilesUploaded, accept = 'all', className }: FileUploadProps) {
  const [files, setFiles] = useState<UploadedFile[]>([])
  const [isDragOver, setIsDragOver] = useState(false)
  const [isUploading, setIsUploading] = useState(false)
  const [overallProgress, setOverallProgress] = useState(0)
  const fileInputRef = useRef<HTMLInputElement>(null)

  // Calculate overall progress
  useEffect(() => {
    if (files.length === 0) {
      setOverallProgress(0)
      return
    }

    const totalSize = files.reduce((sum, f) => sum + f.file.size, 0)
    const uploadedSize = files.reduce((sum, f) => {
      if (f.status === 'completed') return sum + f.file.size
      if (f.status === 'uploading') return sum + (f.file.size * f.progress / 100)
      return sum
    }, 0)

    setOverallProgress(totalSize > 0 ? (uploadedSize / totalSize) * 100 : 0)
  }, [files])

  // Upload mutation with speed tracking
  const uploadMutation = useMutation({
    mutationFn: async (file: UploadedFile) => {
      const startTime = Date.now()
      let lastBytes = 0
      let lastTime = startTime

      const result = await api.uploadFile(file.file, (progress) => {
        const now = Date.now()
        const currentBytes = (file.file.size * progress) / 100
        const timeDelta = (now - lastTime) / 1000 // seconds

        let speed = 0
        if (timeDelta > 0.1) { // Update speed every 100ms
          speed = (currentBytes - lastBytes) / timeDelta
          lastBytes = currentBytes
          lastTime = now
        }

        setFiles(prev =>
          prev.map(f =>
            f.id === file.id
              ? { ...f, progress, status: 'uploading', uploadSpeed: speed || f.uploadSpeed, startTime }
              : f
          )
        )
      })
      return { fileId: file.id, result }
    },
    onSuccess: ({ fileId, result }) => {
      setFiles(prev =>
        prev.map(f =>
          f.id === fileId
            ? { ...f, status: 'completed', serverPath: result.path, progress: 100 }
            : f
        )
      )
    },
    onError: (error, file) => {
      setFiles(prev =>
        prev.map(f =>
          f.id === file.id
            ? { ...f, status: 'error', error: String(error) }
            : f
        )
      )
    },
  })

  const getAcceptString = useCallback(() => {
    if (accept === 'video') return VIDEO_EXTENSIONS.join(',')
    if (accept === 'elan') return ELAN_EXTENSIONS.join(',')
    return [...VIDEO_EXTENSIONS, ...ELAN_EXTENSIONS].join(',')
  }, [accept])

  const getFileType = (file: File): 'video' | 'elan' => {
    const ext = '.' + file.name.split('.').pop()?.toLowerCase()
    if (ELAN_EXTENSIONS.includes(ext)) return 'elan'
    return 'video'
  }

  const addFiles = useCallback((newFiles: FileList | File[]) => {
    const fileArray = Array.from(newFiles)
    const uploadFiles: UploadedFile[] = fileArray.map(file => ({
      id: `${file.name}-${Date.now()}-${Math.random().toString(36).substr(2, 9)}`,
      file,
      type: getFileType(file),
      status: 'pending',
      progress: 0,
    }))

    setFiles(prev => [...prev, ...uploadFiles])
  }, [])

  const handleDrop = useCallback((e: React.DragEvent) => {
    e.preventDefault()
    setIsDragOver(false)
    if (e.dataTransfer.files) {
      addFiles(e.dataTransfer.files)
    }
  }, [addFiles])

  const handleDragOver = useCallback((e: React.DragEvent) => {
    e.preventDefault()
    setIsDragOver(true)
  }, [])

  const handleDragLeave = useCallback((e: React.DragEvent) => {
    e.preventDefault()
    setIsDragOver(false)
  }, [])

  const handleFileSelect = useCallback((e: React.ChangeEvent<HTMLInputElement>) => {
    if (e.target.files) {
      addFiles(e.target.files)
    }
    e.target.value = ''
  }, [addFiles])

  const removeFile = useCallback((id: string) => {
    setFiles(prev => prev.filter(f => f.id !== id))
  }, [])

  const uploadAll = useCallback(async () => {
    const pendingFiles = files.filter(f => f.status === 'pending')
    if (pendingFiles.length === 0) return

    setIsUploading(true)
    const uploadedResults: Array<{ path: string; name: string; size_mb: number }> = []

    for (const file of pendingFiles) {
      try {
        const { result } = await uploadMutation.mutateAsync(file)
        if (file.type === 'video') {
          uploadedResults.push({
            path: result.path,
            name: file.file.name,
            size_mb: file.file.size / (1024 * 1024),
          })
        }
      } catch (error) {
        console.error('Upload failed for', file.file.name, error)
      }
    }

    setIsUploading(false)

    if (uploadedResults.length > 0 && onFilesUploaded) {
      onFilesUploaded(uploadedResults)
    }
  }, [files, uploadMutation, onFilesUploaded])

  const clearCompleted = useCallback(() => {
    setFiles(prev => prev.filter(f => f.status !== 'completed'))
  }, [])

  const clearAll = useCallback(() => {
    setFiles([])
  }, [])

  const pendingCount = files.filter(f => f.status === 'pending').length
  const completedCount = files.filter(f => f.status === 'completed').length
  const uploadingCount = files.filter(f => f.status === 'uploading').length
  const errorCount = files.filter(f => f.status === 'error').length

  const totalSize = files.reduce((sum, f) => sum + f.file.size, 0)
  const currentUploadingFile = files.find(f => f.status === 'uploading')

  return (
    <div className={cn('space-y-4', className)}>
      {/* Upload Progress Overlay */}
      {isUploading && (
        <div className="border-2 border-primary bg-primary/5 p-6">
          <div className="flex items-center gap-4 mb-4">
            <div className="relative">
              <div className="w-16 h-16 rounded-full border-4 border-primary/20 flex items-center justify-center">
                <UploadCloud className="w-8 h-8 text-primary animate-pulse" />
              </div>
              <svg className="absolute inset-0 w-16 h-16 -rotate-90">
                <circle
                  cx="32"
                  cy="32"
                  r="28"
                  fill="none"
                  stroke="currentColor"
                  strokeWidth="4"
                  className="text-primary"
                  strokeDasharray={`${overallProgress * 1.76} 176`}
                  strokeLinecap="round"
                />
              </svg>
            </div>
            <div className="flex-1">
              <div className="flex items-center justify-between mb-1">
                <span className="font-semibold">Uploading Videos</span>
                <span className="text-sm font-mono">{overallProgress.toFixed(0)}%</span>
              </div>
              <Progress value={overallProgress} className="h-2 mb-2" />
              <div className="flex items-center justify-between text-xs text-muted-foreground">
                <span>
                  {completedCount} of {files.length} files completed
                </span>
                {currentUploadingFile?.uploadSpeed && (
                  <span className="font-mono">
                    {formatSpeed(currentUploadingFile.uploadSpeed)}
                  </span>
                )}
              </div>
            </div>
          </div>

          {/* Current file being uploaded */}
          {currentUploadingFile && (
            <div className="bg-background/50 border p-3 mt-4">
              <div className="flex items-center gap-3">
                <Loader2 className="w-5 h-5 animate-spin text-primary shrink-0" />
                <div className="flex-1 min-w-0">
                  <p className="text-sm font-mono truncate">{currentUploadingFile.file.name}</p>
                  <div className="flex items-center gap-4 text-xs text-muted-foreground mt-1">
                    <span>{formatFileSize(currentUploadingFile.file.size)}</span>
                    <span>{currentUploadingFile.progress.toFixed(0)}%</span>
                    {currentUploadingFile.uploadSpeed && currentUploadingFile.progress < 100 && (
                      <span>
                        {formatTimeRemaining(
                          ((currentUploadingFile.file.size * (100 - currentUploadingFile.progress) / 100) /
                          currentUploadingFile.uploadSpeed)
                        )}
                      </span>
                    )}
                  </div>
                  <Progress value={currentUploadingFile.progress} className="h-1 mt-2" />
                </div>
              </div>
            </div>
          )}
        </div>
      )}

      {/* Drop Zone - hide when uploading */}
      {!isUploading && (
        <div
          onDrop={handleDrop}
          onDragOver={handleDragOver}
          onDragLeave={handleDragLeave}
          className={cn(
            'border-2 border-dashed p-8 text-center transition-colors cursor-pointer',
            isDragOver
              ? 'border-primary bg-primary/5'
              : 'border-border hover:border-primary/50 hover:bg-muted/30'
          )}
          onClick={() => fileInputRef.current?.click()}
        >
          <input
            ref={fileInputRef}
            type="file"
            multiple
            accept={getAcceptString()}
            onChange={handleFileSelect}
            className="hidden"
          />
          <Upload className="w-10 h-10 mx-auto mb-3 text-muted-foreground" />
          <p className="text-sm font-medium mb-1">
            Drop files here or click to browse
          </p>
          <p className="text-xs text-muted-foreground">
            {accept === 'video' && 'Supported: MP4, MOV, AVI, MKV, WebM'}
            {accept === 'elan' && 'Supported: EAF, PFSX (ELAN files)'}
            {accept === 'all' && 'Supported: Videos (MP4, MOV, etc.) and ELAN files (EAF)'}
          </p>
        </div>
      )}

      {/* File List */}
      {files.length > 0 && !isUploading && (
        <div className="border">
          {/* List Header */}
          <div className="flex items-center justify-between px-3 py-2 border-b bg-muted/30">
            <div className="flex items-center gap-3">
              <span className="text-xs font-mono">
                {files.length} files ({formatFileSize(totalSize)})
              </span>
              {pendingCount > 0 && (
                <span className="text-xs px-1.5 py-0.5 bg-yellow-500/10 text-yellow-600 font-mono">
                  {pendingCount} pending
                </span>
              )}
              {completedCount > 0 && (
                <span className="text-xs px-1.5 py-0.5 bg-green-500/10 text-green-600 font-mono">
                  {completedCount} completed
                </span>
              )}
              {errorCount > 0 && (
                <span className="text-xs px-1.5 py-0.5 bg-red-500/10 text-red-600 font-mono">
                  {errorCount} failed
                </span>
              )}
            </div>
            <div className="flex items-center gap-1">
              {completedCount > 0 && (
                <Button
                  variant="ghost"
                  size="sm"
                  onClick={clearCompleted}
                  className="h-6 px-2 text-xs"
                >
                  Clear completed
                </Button>
              )}
              <Button
                variant="ghost"
                size="sm"
                onClick={clearAll}
                className="h-6 px-2 text-xs text-red-500"
              >
                <Trash2 className="w-3 h-3 mr-1" />
                Clear all
              </Button>
            </div>
          </div>

          {/* File Items */}
          <div className="max-h-64 overflow-auto divide-y">
            {files.map(file => (
              <FileItem key={file.id} file={file} onRemove={removeFile} />
            ))}
          </div>

          {/* Upload Button */}
          {pendingCount > 0 && (
            <div className="px-3 py-3 border-t bg-muted/20">
              <Button
                onClick={uploadAll}
                disabled={uploadingCount > 0}
                className="w-full h-10"
                size="lg"
              >
                <UploadCloud className="w-5 h-5 mr-2" />
                Upload {pendingCount} {pendingCount === 1 ? 'file' : 'files'} ({formatFileSize(
                  files.filter(f => f.status === 'pending').reduce((sum, f) => sum + f.file.size, 0)
                )})
              </Button>
            </div>
          )}
        </div>
      )}
    </div>
  )
}

// Separate component for file items to reduce re-renders
function FileItem({ file, onRemove }: { file: UploadedFile; onRemove: (id: string) => void }) {
  return (
    <div
      className={cn(
        'flex items-center gap-3 px-3 py-2 hover:bg-muted/30 transition-colors',
        file.status === 'completed' && 'bg-green-500/5',
        file.status === 'error' && 'bg-red-500/5'
      )}
    >
      {/* Icon */}
      <div className={cn(
        'w-10 h-10 flex items-center justify-center shrink-0 rounded',
        file.type === 'video' ? 'bg-blue-500/10 text-blue-500' : 'bg-green-500/10 text-green-500'
      )}>
        {file.status === 'uploading' ? (
          <Loader2 className="w-5 h-5 animate-spin" />
        ) : file.status === 'completed' ? (
          <CheckCircle className="w-5 h-5 text-green-500" />
        ) : file.status === 'error' ? (
          <AlertCircle className="w-5 h-5 text-red-500" />
        ) : file.type === 'video' ? (
          <FileVideo className="w-5 h-5" />
        ) : (
          <FileText className="w-5 h-5" />
        )}
      </div>

      {/* File Info */}
      <div className="flex-1 min-w-0">
        <p className="text-sm font-mono truncate">{file.file.name}</p>
        <div className="flex items-center gap-2 text-xs text-muted-foreground">
          <span>{formatFileSize(file.file.size)}</span>
          <span className="uppercase">{file.type}</span>
          {file.status === 'uploading' && file.uploadSpeed && (
            <>
              <span>•</span>
              <span className="text-primary">{formatSpeed(file.uploadSpeed)}</span>
            </>
          )}
        </div>
        {file.status === 'uploading' && (
          <div className="mt-1.5">
            <Progress value={file.progress} className="h-1.5" />
            <p className="text-xs text-muted-foreground mt-0.5">
              {file.progress.toFixed(0)}% uploaded
            </p>
          </div>
        )}
        {file.status === 'error' && (
          <p className="text-xs text-red-500 mt-1">{file.error}</p>
        )}
        {file.status === 'completed' && (
          <p className="text-xs text-green-600 mt-1">Upload complete</p>
        )}
      </div>

      {/* Remove Button */}
      {file.status !== 'uploading' && (
        <Button
          variant="ghost"
          size="icon"
          className="h-8 w-8 shrink-0"
          onClick={() => onRemove(file.id)}
        >
          <X className="w-4 h-4" />
        </Button>
      )}
    </div>
  )
}
