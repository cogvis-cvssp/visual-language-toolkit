import { useState, useEffect, useMemo, useCallback } from 'react'
import { useAppStore } from '@/stores/appStore'
import { useWorkspaceStore } from '@/stores/workspaceStore'
import { usePoses, usePoseFrame, useSegments, useAnnotations } from '@/hooks'
import type { VideoInfo, Segment } from '@/types'

export function useViewerData() {
  const {
    dataSource,
    currentVideoPath,
    setCurrentVideoPath,
    currentPosePath,
    setCurrentPosePath,
    currentSegmentsPath,
    setCurrentSegmentsPath,
    currentTime,
    setCurrentTime,
    isPlaying,
    setIsPlaying,
    selectedSegment,
    setSelectedSegment,
    showPoseOverlay,
    setShowPoseOverlay,
    showSegments,
    setShowSegments,
    poseViewMode,
    setPoseViewMode,
    extractedFeatures,
    getExtractedFeatures,
    timelineZoom,
    setTimelineZoom,
    addRecentItem,
  } = useAppStore()

  const [duration, setDuration] = useState(0)
  const [currentFrame, setCurrentFrame] = useState(0)
  const [selectedVideo, setSelectedVideo] = useState<VideoInfo | null>(null)
  const [showAnnotations, setShowAnnotations] = useState(false)
  const [visibleAnnotationTiers, setVisibleAnnotationTiers] = useState<string[]>([])

  const videos = dataSource.videos || []

  // Feature detection
  const currentFeatures = useMemo(() => {
    if (!currentVideoPath) return null
    return getExtractedFeatures(currentVideoPath) ?? null
  }, [currentVideoPath, getExtractedFeatures, extractedFeatures])

  const hasPoseFeatures = !!currentFeatures?.mediapipe || !!currentFeatures?.wilor || !!currentFeatures?.nlf || !!currentPosePath
  const hasSegmentFeatures = !!currentFeatures?.segments || !!currentSegmentsPath
  const has3DFeatures = !!currentFeatures?.wilor || !!currentFeatures?.nlf

  // ELAN detection from workspace
  const workspaceMatches = useWorkspaceStore((s) => s.matches)
  const elanPathFromWorkspace = useMemo(() => {
    if (!currentVideoPath) return undefined
    const match = workspaceMatches.find((m) => m.video.path === currentVideoPath)
    return match?.elan?.path ?? undefined
  }, [currentVideoPath, workspaceMatches])

  const hasAnnotations = !!elanPathFromWorkspace

  // Annotations hook
  const { data: annotationData, isLoading: isLoadingAnnotations } = useAnnotations(
    elanPathFromWorkspace,
    undefined,
    !!elanPathFromWorkspace
  )

  useEffect(() => {
    if (annotationData?.tiers && annotationData.tiers.length > 0 && visibleAnnotationTiers.length === 0) {
      setVisibleAnnotationTiers(annotationData.tiers)
    }
  }, [annotationData?.tiers, visibleAnnotationTiers.length])

  useEffect(() => {
    setVisibleAnnotationTiers([])
  }, [elanPathFromWorkspace])

  // Pose and segment queries
  const { data: poseMetadata } = usePoses(currentPosePath || '', 0, 1, 1, !!currentPosePath)
  const { data: poseFrame } = usePoseFrame(currentPosePath || '', currentFrame, !!currentPosePath)
  const { data: segmentsData } = useSegments(currentSegmentsPath || '', !!currentSegmentsPath)

  useEffect(() => {
    if (poseMetadata?.fps) setCurrentFrame(Math.floor(currentTime * poseMetadata.fps))
  }, [currentTime, poseMetadata?.fps])

  // Auto-populate paths when features are detected
  useEffect(() => {
    if (currentVideoPath && currentFeatures && !currentPosePath) {
      if (currentFeatures.mediapipe) setCurrentPosePath(currentFeatures.mediapipe)
      else if (currentFeatures.wilor) setCurrentPosePath(currentFeatures.wilor)
      else if (currentFeatures.nlf) setCurrentPosePath(currentFeatures.nlf)
    }
    if (currentVideoPath && currentFeatures && !currentSegmentsPath) {
      if (currentFeatures.segments) setCurrentSegmentsPath(currentFeatures.segments)
    }
  }, [currentVideoPath, currentFeatures, currentPosePath, currentSegmentsPath]) // eslint-disable-line react-hooks/exhaustive-deps

  const handleVideoSelect = useCallback((video: VideoInfo) => {
    setSelectedVideo(video)
    setCurrentVideoPath(video.path)
  }, [setCurrentVideoPath])

  const handleSegmentClick = useCallback((segment: Segment) => {
    setSelectedSegment(segment)
    setCurrentTime(segment.start)
  }, [setSelectedSegment, setCurrentTime])

  return {
    // Data source
    dataSource,
    videos,
    selectedVideo,
    handleVideoSelect,
    // Paths
    currentVideoPath,
    setCurrentVideoPath,
    currentPosePath,
    setCurrentPosePath,
    currentSegmentsPath,
    setCurrentSegmentsPath,
    // Playback
    currentTime,
    setCurrentTime,
    isPlaying,
    setIsPlaying,
    duration,
    setDuration,
    currentFrame,
    // Features
    currentFeatures,
    hasPoseFeatures,
    hasSegmentFeatures,
    has3DFeatures,
    // Pose data
    poseMetadata,
    poseFrame,
    poseViewMode,
    setPoseViewMode,
    // Segments
    segmentsData,
    selectedSegment,
    setSelectedSegment,
    handleSegmentClick,
    showSegments,
    setShowSegments,
    showPoseOverlay,
    setShowPoseOverlay,
    // Annotations
    showAnnotations,
    setShowAnnotations,
    hasAnnotations,
    annotationData,
    isLoadingAnnotations,
    visibleAnnotationTiers,
    setVisibleAnnotationTiers,
    // Timeline
    timelineZoom,
    setTimelineZoom,
    // Misc
    addRecentItem,
  }
}
