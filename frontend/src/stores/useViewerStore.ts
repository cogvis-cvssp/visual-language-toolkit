import { create } from 'zustand'
import type { Segment } from '@/types'

// ============================================================================
// Type Definitions
// ============================================================================

type PoseViewMode = '2d' | '3d' | 'mesh'

interface ViewerState {
  // Current paths
  currentVideoPath?: string
  setCurrentVideoPath: (path?: string) => void

  currentPosePath?: string
  setCurrentPosePath: (path?: string) => void

  currentSegmentsPath?: string
  setCurrentSegmentsPath: (path?: string) => void

  // Playback state
  currentTime: number
  setCurrentTime: (time: number) => void

  isPlaying: boolean
  setIsPlaying: (playing: boolean) => void

  // Selection
  selectedSegment?: Segment
  setSelectedSegment: (segment?: Segment) => void

  // Viewer settings
  showPoseOverlay: boolean
  setShowPoseOverlay: (show: boolean) => void

  showSegments: boolean
  setShowSegments: (show: boolean) => void

  poseViewMode: PoseViewMode
  setPoseViewMode: (mode: PoseViewMode) => void

  // Timeline
  timelineZoom: number
  setTimelineZoom: (zoom: number) => void

  // Navigation State
  pendingNavigation: {
    target: string
    params: Record<string, string>
  } | null
  setPendingNavigation: (nav: { target: string; params: Record<string, string> } | null) => void

  // Helper to load content in viewer
  loadInViewer: (videoPath: string, posePath?: string, segmentsPath?: string) => void
}

export const useViewerStore = create<ViewerState>()((set) => ({
  // Current paths
  currentVideoPath: undefined,
  setCurrentVideoPath: (path) => set({ currentVideoPath: path }),

  currentPosePath: undefined,
  setCurrentPosePath: (path) => set({ currentPosePath: path }),

  currentSegmentsPath: undefined,
  setCurrentSegmentsPath: (path) => set({ currentSegmentsPath: path }),

  // Playback
  currentTime: 0,
  setCurrentTime: (time) => set({ currentTime: time }),

  isPlaying: false,
  setIsPlaying: (playing) => set({ isPlaying: playing }),

  // Selection
  selectedSegment: undefined,
  setSelectedSegment: (segment) => set({ selectedSegment: segment }),

  // Viewer settings
  showPoseOverlay: true,
  setShowPoseOverlay: (show) => set({ showPoseOverlay: show }),

  showSegments: true,
  setShowSegments: (show) => set({ showSegments: show }),

  poseViewMode: '2d',
  setPoseViewMode: (mode) => set({ poseViewMode: mode }),

  // Timeline
  timelineZoom: 1,
  setTimelineZoom: (zoom) => set({ timelineZoom: zoom }),

  // Navigation State
  pendingNavigation: null,
  setPendingNavigation: (nav) => set({ pendingNavigation: nav }),

  // Helper to load content in viewer
  loadInViewer: (videoPath, posePath, segmentsPath) => {
    set({
      currentVideoPath: videoPath,
      currentPosePath: posePath,
      currentSegmentsPath: segmentsPath,
      pendingNavigation: {
        target: '/viewer',
        params: {
          video: videoPath,
          ...(posePath ? { poses: posePath } : {}),
          ...(segmentsPath ? { segments: segmentsPath } : {}),
        },
      },
    })
  },
}))
