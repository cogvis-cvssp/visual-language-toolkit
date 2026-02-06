import { useState } from 'react'
import { Link } from 'react-router-dom'
import {
  FolderHeart,
  Folder,
  Upload,
  FolderOpen,
  Loader2,
  Video,
  ArrowRight,
} from 'lucide-react'
import { Button } from '@/components/ui/Button'
import { Input } from '@/components/ui/Input'
import { FileUpload } from '@/components/common'
import { cn } from '@/lib/utils'
import type { Step1Props, SourceType } from '../types'

export function SourceSelection({
  hasWorkspace,
  workspaceVideoCount,
  workspacePath,
  onUseWorkspace,
  customPath,
  isScanning,
  onCustomPathChange,
  onScanPath,
  onFilesUploaded,
}: Step1Props) {
  const [activeTab, setActiveTab] = useState<SourceType>('workspace')

  return (
    <div className="max-w-4xl mx-auto space-y-6">
      <div>
        <h2 className="text-lg font-semibold mb-2">Select Video Source</h2>
        <p className="text-sm text-muted-foreground">
          Choose where to load videos from for pose extraction
        </p>
      </div>

      {/* Source Type Tabs */}
      <div className="flex gap-2 border-b border-border">
        <button
          onClick={() => setActiveTab('workspace')}
          className={cn(
            'flex items-center gap-2 px-4 py-2 text-sm font-medium border-b-2 -mb-px transition-colors',
            activeTab === 'workspace'
              ? 'border-primary text-primary'
              : 'border-transparent text-muted-foreground hover:text-foreground'
          )}
        >
          <FolderHeart className="w-4 h-4" />
          Workspace
        </button>
        <button
          onClick={() => setActiveTab('local')}
          className={cn(
            'flex items-center gap-2 px-4 py-2 text-sm font-medium border-b-2 -mb-px transition-colors',
            activeTab === 'local'
              ? 'border-primary text-primary'
              : 'border-transparent text-muted-foreground hover:text-foreground'
          )}
        >
          <Folder className="w-4 h-4" />
          Local Path
        </button>
        <button
          onClick={() => setActiveTab('upload')}
          className={cn(
            'flex items-center gap-2 px-4 py-2 text-sm font-medium border-b-2 -mb-px transition-colors',
            activeTab === 'upload'
              ? 'border-primary text-primary'
              : 'border-transparent text-muted-foreground hover:text-foreground'
          )}
        >
          <Upload className="w-4 h-4" />
          Upload
        </button>
      </div>

      {/* Workspace Selection */}
      {activeTab === 'workspace' && (
        <div className="space-y-4">
          {hasWorkspace ? (
            <div className="border border-border rounded-lg p-6 space-y-4">
              <div className="flex items-start gap-4">
                <div className="p-3 rounded-lg bg-primary/10">
                  <Video className="w-6 h-6 text-primary" />
                </div>
                <div className="flex-1">
                  <h3 className="font-semibold text-base">Workspace Ready</h3>
                  <p className="text-sm text-muted-foreground mt-1">
                    {workspaceVideoCount} video{workspaceVideoCount !== 1 ? 's' : ''} found in your workspace
                  </p>
                  <p className="text-xs text-muted-foreground mt-1 font-mono truncate" title={workspacePath}>
                    {workspacePath}
                  </p>
                </div>
              </div>
              <Button onClick={onUseWorkspace} className="w-full">
                Use workspace videos
                <ArrowRight className="w-4 h-4 ml-2" />
              </Button>
            </div>
          ) : (
            <div className="text-center py-12 text-muted-foreground">
              <FolderHeart className="w-12 h-12 mx-auto mb-3 opacity-30" />
              <p>No workspace configured</p>
              <p className="text-sm mt-1">
                Set up your workspace first to load videos for extraction.
              </p>
              <Link to="/datasets">
                <Button variant="outline" className="mt-4">
                  Go to Workspace Setup
                  <ArrowRight className="w-4 h-4 ml-2" />
                </Button>
              </Link>
            </div>
          )}
        </div>
      )}

      {/* Local Path Selection */}
      {activeTab === 'local' && (
        <div className="space-y-4">
          <div className="flex gap-3">
            <div className="flex-1">
              <Input
                value={customPath}
                onChange={(e) => onCustomPathChange(e.target.value)}
                placeholder="/path/to/videos"
                className="font-mono"
              />
            </div>
            <Button
              onClick={onScanPath}
              disabled={!customPath || isScanning}
            >
              {isScanning ? (
                <Loader2 className="w-4 h-4 mr-2 animate-spin" />
              ) : (
                <FolderOpen className="w-4 h-4 mr-2" />
              )}
              Scan
            </Button>
          </div>
          <p className="text-xs text-muted-foreground">
            Enter the path to a directory containing video files. Subdirectories will be scanned recursively.
          </p>
        </div>
      )}

      {/* File Upload */}
      {activeTab === 'upload' && (
        <div className="space-y-4">
          <FileUpload
            onFilesUploaded={onFilesUploaded}
            accept="video"
            className="min-h-[200px]"
          />
        </div>
      )}
    </div>
  )
}
