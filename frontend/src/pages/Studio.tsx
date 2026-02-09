/**
 * Annotate Page - Unified Viewer + Segmenter
 *
 * Orchestrator component that composes sub-components for View and Segment modes.
 * URL: /annotate  (view mode default)
 *       /annotate?mode=segment  (segment mode)
 */

import { useState, useEffect } from 'react'
import { useStudioMode } from '@/hooks/useStudioMode'
import { useViewerData } from '@/hooks/useViewerData'
import { useSegmenterData } from '@/hooks/useSegmenterData'
import { useAppStore } from '@/stores/appStore'
import { EmptyStudioState } from '@/components/studio/EmptyStudioState'
import { ViewModeContent } from '@/components/studio/ViewModeContent'
import { SegmentModeContent } from '@/components/studio/SegmentModeContent'
import { AnnotateWorkspace } from '@/components/studio/AnnotateWorkspace'

export function Studio() {
  const { mode, searchParams, handleModeChange } = useStudioMode()

  // View mode data
  const viewer = useViewerData()

  // Segment mode data
  const seg = useSegmenterData()

  // Shared state
  const [showShortcutsHelp, setShowShortcutsHelp] = useState(false)
  const { pendingNavigation, setPendingNavigation } = useAppStore()

  // URL parameter handling (view mode)
  useEffect(() => {
    const videoParam = searchParams.get('video')
    const posesParam = searchParams.get('poses')
    const segmentsParam = searchParams.get('segments')

    if (videoParam && videoParam !== viewer.currentVideoPath) {
      viewer.setCurrentVideoPath(videoParam)
      viewer.addRecentItem({ type: 'video', path: videoParam, name: videoParam.split('/').pop() || videoParam })
    }
    if (posesParam && posesParam !== viewer.currentPosePath) viewer.setCurrentPosePath(posesParam)
    if (segmentsParam && segmentsParam !== viewer.currentSegmentsPath) viewer.setCurrentSegmentsPath(segmentsParam)
  }, []) // eslint-disable-line react-hooks/exhaustive-deps

  // Handle pending navigation from other pages
  useEffect(() => {
    if (pendingNavigation) {
      if (pendingNavigation.target === '/viewer' || pendingNavigation.target === '/studio' || pendingNavigation.target === '/annotate') {
        const { params } = pendingNavigation
        if (params.video) viewer.setCurrentVideoPath(params.video)
        if (params.poses) viewer.setCurrentPosePath(params.poses)
        if (params.segments) viewer.setCurrentSegmentsPath(params.segments)
        if (params.mode === 'segment') handleModeChange('segment')
        else if (params.mode === 'annotate') handleModeChange('annotate')
        setPendingNavigation(null)
      } else if (pendingNavigation.target === '/segmenter' || pendingNavigation.target === '/studio?mode=segment' || pendingNavigation.target === '/annotate?mode=segment') {
        const { params } = pendingNavigation
        if (params.video) {
          seg.setSegVideoPath(params.video)
          viewer.setCurrentVideoPath(params.video)
        }
        if (params.elan) seg.setSegElanPath(params.elan)
        if (params.angles) seg.setSegAnglesPath(params.angles)
        if (params.hamer) seg.setSegHamerPath(params.hamer)
        handleModeChange('segment')
        seg.setSegInputMode('manual')
        setPendingNavigation(null)
      }
    }
  }, [pendingNavigation]) // eslint-disable-line react-hooks/exhaustive-deps

  // Empty state for view mode
  const hasDataSource = viewer.dataSource.type !== 'none'
  const hasDirectVideoPath = !!viewer.currentVideoPath

  if (mode === 'view' && !hasDataSource && !hasDirectVideoPath) {
    return (
      <EmptyStudioState
        mode={mode}
        onModeChange={handleModeChange}
        currentVideoPath={viewer.currentVideoPath ?? undefined}
        setCurrentVideoPath={viewer.setCurrentVideoPath}
        currentPosePath={viewer.currentPosePath ?? undefined}
        setCurrentPosePath={viewer.setCurrentPosePath}
        currentSegmentsPath={viewer.currentSegmentsPath ?? undefined}
        setCurrentSegmentsPath={viewer.setCurrentSegmentsPath}
      />
    )
  }

  if (mode === 'view') {
    return (
      <ViewModeContent
        mode={mode}
        onModeChange={handleModeChange}
        viewer={viewer}
      />
    )
  }

  if (mode === 'annotate') {
    return (
      <AnnotateWorkspace
        videoPath={viewer.currentVideoPath ?? undefined}
        elanPath={seg.segElanPath ?? undefined}
        className="h-full"
      />
    )
  }

  return (
    <SegmentModeContent
      mode={mode}
      onModeChange={handleModeChange}
      seg={seg}
      showShortcutsHelp={showShortcutsHelp}
      onToggleShortcuts={() => setShowShortcutsHelp(prev => !prev)}
    />
  )
}

export default Studio
