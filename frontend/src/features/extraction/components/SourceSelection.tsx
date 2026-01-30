import { useState } from 'react'
import {
  Database,
  Folder,
  Upload,
  FolderOpen,
  Loader2,
  Check,
} from 'lucide-react'
import { Button } from '@/components/ui/Button'
import { Input } from '@/components/ui/Input'
import { FileUpload } from '@/components/common'
import { cn } from '@/lib/utils'
import type { Step1Props, SourceType } from '../types'
import type { DatasetInfo } from '@/types'

export function SourceSelection({
  datasets,
  datasetsLoading,
  isLoadingDataset,
  selectedDataset,
  customPath,
  isScanning,
  onSelectDataset,
  onCustomPathChange,
  onScanPath,
  onFilesUploaded,
}: Step1Props) {
  const [activeTab, setActiveTab] = useState<SourceType>('dataset')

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
          onClick={() => setActiveTab('dataset')}
          className={cn(
            'flex items-center gap-2 px-4 py-2 text-sm font-medium border-b-2 -mb-px transition-colors',
            activeTab === 'dataset'
              ? 'border-primary text-primary'
              : 'border-transparent text-muted-foreground hover:text-foreground'
          )}
        >
          <Database className="w-4 h-4" />
          Datasets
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

      {/* Dataset Selection */}
      {activeTab === 'dataset' && (
        <div className="space-y-4">
          {datasetsLoading ? (
            <div className="grid grid-cols-2 md:grid-cols-3 gap-3">
              {[...Array(6)].map((_, i) => (
                <div key={i} className="h-24 bg-muted animate-pulse rounded" />
              ))}
            </div>
          ) : datasets.length === 0 ? (
            <div className="text-center py-12 text-muted-foreground">
              <Database className="w-12 h-12 mx-auto mb-3 opacity-30" />
              <p>No datasets available</p>
              <p className="text-sm mt-1">Check that the API is running and datasets are configured</p>
            </div>
          ) : (
            <div className="grid grid-cols-2 md:grid-cols-3 gap-3">
              {datasets.map((dataset) => (
                <DatasetCard
                  key={dataset.name}
                  dataset={dataset}
                  isSelected={selectedDataset?.name === dataset.name}
                  isLoading={selectedDataset?.name === dataset.name && isLoadingDataset}
                  onClick={() => onSelectDataset(dataset)}
                />
              ))}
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

// Dataset Card Component
function DatasetCard({
  dataset,
  isSelected,
  isLoading,
  onClick,
}: {
  dataset: DatasetInfo
  isSelected: boolean
  isLoading: boolean
  onClick: () => void
}) {
  return (
    <button
      onClick={onClick}
      disabled={isLoading}
      className={cn(
        'relative text-left p-4 border rounded transition-all',
        isSelected
          ? 'border-primary bg-primary/5 ring-1 ring-primary'
          : 'border-border hover:border-primary/50 hover:bg-muted/30',
        isLoading && 'cursor-wait opacity-80'
      )}
    >
      {isLoading ? (
        <div className="absolute top-2 right-2">
          <Loader2 className="w-4 h-4 text-primary animate-spin" />
        </div>
      ) : isSelected ? (
        <div className="absolute top-2 right-2">
          <Check className="w-4 h-4 text-primary" />
        </div>
      ) : null}
      <div className="flex items-center gap-2 mb-2">
        <Database className="w-4 h-4 text-muted-foreground" />
        <span className="font-semibold">{dataset.name}</span>
      </div>
      <div className="flex items-center gap-3 text-xs text-muted-foreground">
        {isLoading ? (
          <span>Loading videos...</span>
        ) : (
          <>
            <span>{dataset.total_samples.toLocaleString()} samples</span>
            <span>{dataset.languages.join(', ')}</span>
          </>
        )}
      </div>
    </button>
  )
}
