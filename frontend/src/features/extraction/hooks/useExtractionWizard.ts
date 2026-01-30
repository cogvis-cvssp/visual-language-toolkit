import { useState, useCallback, useEffect, useRef, useMemo } from 'react'
import { useQuery } from '@tanstack/react-query'
import { useVideoDiscovery, useStartExtraction, useExtractionStatus, useCancelExtraction, useExtractionJobs } from '@/hooks'
import { useAppStore } from '@/stores/appStore'
import * as api from '@/api'
import type { ExtractionConfig, VideoInfo, DatasetInfo } from '@/types'
import type { WizardStep, SourceType } from '../types'

export function useExtractionWizard() {
  // Wizard state
  const [currentStep, setCurrentStep] = useState<WizardStep>(1)
  const [sourceType, setSourceType] = useState<SourceType | null>(null)

  // Source selection state
  const [selectedDataset, setSelectedDataset] = useState<DatasetInfo | null>(null)
  const [customPath, setCustomPath] = useState('')
  const [isScanning, setIsScanning] = useState(false)
  const [isLoadingDataset, setIsLoadingDataset] = useState(false)

  // Job monitoring state
  const [activeJobId, setActiveJobId] = useState<string | null>(null)
  const [showJobPanel, setShowJobPanel] = useState(false)

  // Extraction config
  const [config, setConfig] = useState<Partial<ExtractionConfig>>({
    enable_mediapipe: true,
    enable_wilor: false,
    enable_nlf: false,
    enable_segmentation: true,
    mediapipe_hands: true,
    mediapipe_face: false,
    device: 'cuda:0',
    batch_size: 32,
    skip_existing: true,
    output_format: 'h5',
    compress: true,
  })

  // Global store
  const {
    dataSource,
    setDataSource,
    clearDataSource,
    selectedVideoFiles,
    setSelectedVideoFiles,
    toggleVideoSelection,
    addNotification,
    outputPath,
    setOutputPath,
    extractionPaths,
    setExtractionPaths,
    addExtractedFeatures,
    addRecentItem,
    setWorkspaceContext,
  } = useAppStore()

  // Computed values
  const hasDataSource = dataSource.type !== 'none'
  const videos = hasDataSource ? dataSource.videos : []

  // Queries
  const { data: datasets, isLoading: datasetsLoading } = useQuery({
    queryKey: ['datasets-list'],
    queryFn: api.listDatasets,
    staleTime: 5 * 60 * 1000,
  })

  const { data: discoveredVideos, isLoading: isDiscovering, refetch: rediscover } = useVideoDiscovery(
    customPath,
    sourceType === 'local' && !!customPath
  )

  // Stable query key for feature detection - only include essential identifiers
  // Using JSON.stringify ensures stable string comparison rather than array reference comparison
  const videoPaths = useMemo(() => videos.map(v => v.path), [videos])
  const videoPathsKey = useMemo(() => JSON.stringify(videoPaths.sort()), [videoPaths])

  // Feature detection query
  const { data: detectedFeatures, isLoading: detectingFeatures, refetch: refetchFeatures } = useQuery({
    queryKey: ['detected-features', videoPathsKey, outputPath],
    queryFn: () => api.detectFeatures(videoPaths, outputPath || undefined),
    enabled: videoPaths.length > 0 && currentStep >= 2,
    staleTime: 30 * 1000,
    // Prevent background refetches that could cause flickering
    refetchOnWindowFocus: false,
    refetchOnMount: false,
  })

  // Build feature map for quick lookup
  const featureMap = useMemo(() => {
    const map = new Map<string, api.DetectedFeatures>()
    if (detectedFeatures?.features) {
      for (const f of detectedFeatures.features) {
        if (f.video_path) {
          map.set(f.video_path, f)
        }
      }
    }
    return map
  }, [detectedFeatures])

  const { data: jobs, refetch: refetchJobs } = useExtractionJobs()
  const { data: activeJobData } = useExtractionStatus(activeJobId || '', !!activeJobId)

  const startMutation = useStartExtraction()
  const cancelMutation = useCancelExtraction()

  // Auto-set output path based on dataset
  useEffect(() => {
    if (selectedDataset && !outputPath) {
      setOutputPath(`~/vltk_output/${selectedDataset.name.toLowerCase()}/`)
    }
  }, [selectedDataset, outputPath, setOutputPath])

  // Auto-select active job
  useEffect(() => {
    if (jobs && jobs.length > 0 && !activeJobId) {
      const runningJob = jobs.find(j => j.status === 'running' || j.status === 'pending')
      if (runningJob) {
        setActiveJobId(runningJob.job_id)
        setShowJobPanel(true)
      }
    }
  }, [jobs, activeJobId])

  // Request ID ref to prevent race conditions when syncing discovered videos
  const discoveryRequestIdRef = useRef(0)

  // Sync discovered videos to data source with race condition protection
  useEffect(() => {
    const currentRequestId = ++discoveryRequestIdRef.current

    if (discoveredVideos?.videos && sourceType === 'local') {
      // Only update if this is still the most recent request
      if (currentRequestId === discoveryRequestIdRef.current) {
        setDataSource({
          type: 'local',
          rootPath: customPath,
          videos: discoveredVideos.videos,
        })
      }
    }
  }, [discoveredVideos, customPath, sourceType, setDataSource])

  // Handlers
  const handleSelectDataset = useCallback(async (dataset: DatasetInfo) => {
    // Clear previous data first
    clearDataSource()
    setSelectedVideoFiles([])

    // Set loading and selected state
    setSelectedDataset(dataset)
    setSourceType('dataset')
    setIsLoadingDataset(true)

    try {
      const response = await api.loadDatasetForExtraction(dataset.name)
      setDataSource({
        type: 'dataset',
        datasetId: dataset.name.toLowerCase(),
        datasetName: dataset.name,
        rootPath: dataset.root,
        videos: response.videos.map(v => ({
          path: v.path,
          name: v.name,
          size_mb: v.size_mb || 0,
        })),
      })
      setCurrentStep(2)
    } catch (error) {
      addNotification('error', `Failed to load dataset: ${error}`)
      setSelectedDataset(null)
      setSourceType(null)
    } finally {
      setIsLoadingDataset(false)
    }
  }, [setDataSource, clearDataSource, setSelectedVideoFiles, addNotification])

  const handleScanPath = useCallback(async () => {
    if (!customPath) return
    setIsScanning(true)
    setSourceType('local')

    try {
      await rediscover()
      setCurrentStep(2)
    } catch (error) {
      addNotification('error', `Failed to scan directory: ${error}`)
    } finally {
      setIsScanning(false)
    }
  }, [customPath, rediscover, addNotification])

  const handleFilesUploaded = useCallback((uploadedVideos: VideoInfo[]) => {
    setSourceType('upload')

    // Update data source with uploaded videos
    const allVideos = [...dataSource.videos, ...uploadedVideos]
    setDataSource({
      type: 'uploaded',
      rootPath: '/tmp/vltk_uploads',
      videos: allVideos,
    })

    // Add each video to recent items for easy access across the app
    uploadedVideos.forEach(video => {
      addRecentItem({
        type: 'video',
        path: video.path,
        name: video.name,
      })
    })

    // Update workspace context to show uploaded videos
    setWorkspaceContext({
      type: 'directory',
      name: `Uploaded Videos (${allVideos.length})`,
      path: '/tmp/vltk_uploads',
      lastAccessed: Date.now(),
    })

    addNotification('success', `${uploadedVideos.length} files uploaded and added to workspace`)
    if (currentStep === 1) {
      setCurrentStep(2)
    }
  }, [dataSource.videos, setDataSource, addRecentItem, setWorkspaceContext, addNotification, currentStep])

  const handleSelectAll = useCallback(() => {
    setSelectedVideoFiles(videos)
  }, [videos, setSelectedVideoFiles])

  const handleSelectNone = useCallback(() => {
    setSelectedVideoFiles([])
  }, [setSelectedVideoFiles])

  const handleStartExtraction = useCallback(async () => {
    if (!outputPath) {
      addNotification('error', 'Output path is required')
      return
    }

    const videosToProcess = selectedVideoFiles.length > 0 ? selectedVideoFiles : videos

    if (videosToProcess.length === 0) {
      addNotification('error', 'No videos selected for extraction')
      return
    }

    try {
      const job = await startMutation.mutateAsync({
        inputPath: dataSource.rootPath || '/tmp',
        outputRoot: outputPath,
        config: {
          ...config,
          wilor_checkpoint: extractionPaths.wilorCheckpoint,
          wilor_detector: extractionPaths.wilorDetector,
          nlf_checkpoint: extractionPaths.nlfCheckpoint,
        },
        recursive: true,
        videoPaths: videosToProcess.map(v => v.path),
      })
      setActiveJobId(job.job_id)
      setShowJobPanel(true)
      setCurrentStep(4)
      addNotification('success', `Extraction job ${job.job_id.slice(0, 8)} started`)

      // Track extracted features
      for (const video of videosToProcess) {
        addExtractedFeatures({
          videoPath: video.path,
          mediapipe: config.enable_mediapipe ? `${outputPath}/mediapipe/${video.name}.h5` : undefined,
          wilor: config.enable_wilor ? `${outputPath}/wilor/${video.name}.h5` : undefined,
          nlf: config.enable_nlf ? `${outputPath}/nlf/${video.name}.h5` : undefined,
        })
      }
    } catch (error) {
      addNotification('error', `Failed to start extraction: ${error}`)
    }
  }, [
    outputPath, config, startMutation, addNotification,
    selectedVideoFiles, videos, extractionPaths, dataSource.rootPath, addExtractedFeatures
  ])

  const handleReset = useCallback(() => {
    clearDataSource()
    setSelectedDataset(null)
    setSourceType(null)
    setCustomPath('')
    setCurrentStep(1)
  }, [clearDataSource])

  const canProceedToStep = (step: WizardStep): boolean => {
    switch (step) {
      case 2: return hasDataSource && videos.length > 0
      case 3: return hasDataSource && videos.length > 0
      case 4: return hasDataSource && videos.length > 0 && !!outputPath
      default: return true
    }
  }

  // Computed values for display
  const selectedCount = selectedVideoFiles.length
  const totalVideos = videos.length

  const totalSize = useMemo(() => {
    const vids = selectedVideoFiles.length > 0 ? selectedVideoFiles : videos
    return vids.reduce((acc, v) => acc + (v.size_mb || 0) * 1024 * 1024, 0)
  }, [selectedVideoFiles, videos])

  return {
    // State
    currentStep,
    setCurrentStep,
    sourceType,
    selectedDataset,
    customPath,
    setCustomPath,
    isScanning: isScanning || isDiscovering,
    activeJobId,
    setActiveJobId,
    showJobPanel,
    setShowJobPanel,
    config,
    setConfig,

    // Store values
    dataSource,
    selectedVideoFiles,
    outputPath,
    setOutputPath,
    extractionPaths,
    setExtractionPaths,

    // Computed
    hasDataSource,
    videos,
    featureMap,
    detectingFeatures,
    selectedCount,
    totalVideos,
    totalSize,

    // Query data
    datasets: datasets || [],
    datasetsLoading,
    isLoadingDataset,
    jobs: jobs || [],
    activeJobData,

    // Handlers
    handleSelectDataset,
    handleScanPath,
    handleFilesUploaded,
    handleSelectAll,
    handleSelectNone,
    handleStartExtraction,
    handleReset,
    toggleVideoSelection,
    refetchFeatures,
    refetchJobs,
    cancelJob: cancelMutation.mutate,
    canProceedToStep,

    // Mutation states
    isStarting: startMutation.isPending,
  }
}
