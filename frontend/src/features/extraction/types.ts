import type { ExtractionConfig, VideoInfo, DatasetInfo, ExtractionJob } from '@/types'
import type { DetectedFeatures } from '@/api'

export type SourceType = 'dataset' | 'local' | 'upload'
export type WizardStep = 1 | 2 | 3 | 4

export interface ExtractionPathsType {
  wilorCheckpoint?: string
  wilorDetector?: string
  nlfCheckpoint?: string
  mediapipeModelPath?: string
}

export interface StepProps {
  onNext?: () => void
  onBack?: () => void
}

export interface Step1Props extends StepProps {
  datasets: DatasetInfo[]
  datasetsLoading: boolean
  isLoadingDataset: boolean
  selectedDataset: DatasetInfo | null
  customPath: string
  isScanning: boolean
  onSelectDataset: (dataset: DatasetInfo) => void
  onCustomPathChange: (path: string) => void
  onScanPath: () => void
  onFilesUploaded: (videos: VideoInfo[]) => void
  sourceType: SourceType | null
}

export interface Step2Props extends StepProps {
  videos: VideoInfo[]
  selectedVideos: VideoInfo[]
  featureMap: Map<string, DetectedFeatures>
  detectingFeatures: boolean
  onToggleVideo: (video: VideoInfo) => void
  onSelectAll: () => void
  onSelectNone: () => void
  onRefreshFeatures: () => void
  dataSourceName: string
}

export interface Step3Props extends StepProps {
  config: Partial<ExtractionConfig>
  setConfig: (config: Partial<ExtractionConfig>) => void
  outputPath: string
  setOutputPath: (path: string) => void
  extractionPaths: ExtractionPathsType
  setExtractionPaths: (paths: Partial<ExtractionPathsType>) => void
  dataSourceName?: string
  selectedCount: number
  totalSize: number
}

export interface Step4Props extends StepProps {
  config: Partial<ExtractionConfig>
  outputPath: string
  selectedCount: number
  totalSize: number
  isStarting: boolean
  activeJob?: ExtractionJob
  onStart: () => void
  onViewJobs: () => void
}

export interface JobMonitorPanelProps {
  jobs: ExtractionJob[]
  activeJobId: string | null
  activeJob?: ExtractionJob
  onSelectJob: (id: string) => void
  onCancelJob: (id: string) => void
  onRefresh: () => void
  onClose: () => void
}
