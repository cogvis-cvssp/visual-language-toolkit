import { create } from 'zustand'
import { persist } from 'zustand/middleware'
import { useShallow } from 'zustand/react/shallow'
import type { Segment, ExtractionJob, VideoInfo, SampleInfo } from '@/types'

// ============================================================================
// Type Definitions
// ============================================================================

// Data source types
export type DataSourceType = 'none' | 'dataset' | 'local' | 'uploaded'

export interface DataSource {
  type: DataSourceType
  datasetId?: string
  datasetName?: string
  rootPath?: string
  videos: VideoInfo[]
  samples?: SampleInfo[]
  /** Flag indicating videos need to be re-fetched (set after persistence restore) */
  _needsVideoRefresh?: boolean
}

export interface ExtractionPaths {
  wilorCheckpoint?: string
  wilorDetector?: string
  nlfCheckpoint?: string
  mediapipeModelPath?: string
}

export interface ExtractedFeatures {
  videoPath: string
  mediapipe?: string
  wilor?: string
  nlf?: string
  segments?: string
}

export interface ApiHealthStatus {
  status: string
  timestamp: string
}

// Recent item tracking
export interface RecentItem {
  type: 'video' | 'features' | 'dataset' | 'directory'
  path: string
  name: string
  timestamp: number
  datasetId?: string
}

// Workspace context - tracks what the user is currently working with
export interface WorkspaceContext {
  type: 'dataset' | 'directory' | 'none'
  name: string
  path?: string
  datasetId?: string
  lastAccessed: number
}

// Notification with navigation
export interface AppNotification {
  id: string
  type: 'info' | 'success' | 'warning' | 'error'
  message: string
  title?: string
  action?: {
    label: string
    path: string
    params?: Record<string, string>
  }
  persistent?: boolean
  timestamp: number
}

interface AppState {
  // ============================================================================
  // UI State
  // ============================================================================

  // Theme
  theme: 'light' | 'dark'
  setTheme: (theme: 'light' | 'dark') => void
  toggleTheme: () => void

  // Sidebar
  sidebarCollapsed: boolean
  setSidebarCollapsed: (collapsed: boolean) => void

  // ============================================================================
  // Workspace Context State
  // ============================================================================

  // Current workspace context - what the user is working with
  workspaceContext: WorkspaceContext
  setWorkspaceContext: (context: WorkspaceContext) => void
  clearWorkspaceContext: () => void

  // Recent items history (persisted)
  recentItems: RecentItem[]
  addRecentItem: (item: Omit<RecentItem, 'timestamp'>) => void
  clearRecentItems: () => void

  // Recent output directories (persisted)
  recentOutputPaths: string[]
  addRecentOutputPath: (path: string) => void

  // ============================================================================
  // Data Source State
  // ============================================================================

  // Data Source - the primary source of data for the session
  dataSource: DataSource
  setDataSource: (source: DataSource) => void
  clearDataSource: () => void

  // ============================================================================
  // Extraction State
  // ============================================================================

  // Extraction checkpoint paths
  extractionPaths: ExtractionPaths
  setExtractionPaths: (paths: Partial<ExtractionPaths>) => void

  // Output path for extractions
  outputPath: string
  setOutputPath: (path: string) => void

  // Extracted features tracking
  extractedFeatures: ExtractedFeatures[]
  addExtractedFeatures: (features: ExtractedFeatures) => void
  getExtractedFeatures: (videoPath: string) => ExtractedFeatures | undefined

  // Extraction jobs
  activeExtractionJobs: ExtractionJob[]
  addExtractionJob: (job: ExtractionJob) => void
  updateExtractionJob: (job: ExtractionJob) => void
  removeExtractionJob: (jobId: string) => void

  // ============================================================================
  // Viewer State
  // ============================================================================

  // NOTE: These viewer states handle file paths and basic playback for the video viewer.
  // For the dedicated segmentation editing tool with undo/redo, history persistence,
  // and advanced editing features, use useSegmenterStore instead.

  // Current project/session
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

  // Viewer settings
  showPoseOverlay: boolean
  setShowPoseOverlay: (show: boolean) => void

  showSegments: boolean
  setShowSegments: (show: boolean) => void

  poseViewMode: '2d' | '3d' | 'mesh'
  setPoseViewMode: (mode: '2d' | '3d' | 'mesh') => void

  // Timeline
  timelineZoom: number
  setTimelineZoom: (zoom: number) => void

  // ============================================================================
  // Selection State
  // ============================================================================

  // NOTE: For full segmenter editing functionality (undo/redo, multi-select,
  // segment manipulation, history, etc.), use useSegmenterStore instead.
  // The selectedSegment here is ONLY for basic viewer highlighting,
  // NOT for the full segmenter editing workflow.

  selectedSegment?: Segment
  setSelectedSegment: (segment?: Segment) => void

  selectedVideoFiles: VideoInfo[]
  setSelectedVideoFiles: (files: VideoInfo[]) => void
  toggleVideoSelection: (file: VideoInfo) => void

  // ============================================================================
  // Analysis State
  // ============================================================================

  // Selected dataset for analysis operations
  selectedAnalysisDataset: string | null
  setSelectedAnalysisDataset: (dataset: string | null) => void

  // API health status
  apiHealthStatus: ApiHealthStatus | null
  setApiHealthStatus: (status: ApiHealthStatus | null) => void

  // ============================================================================
  // Notification State (Enhanced)
  // ============================================================================

  notifications: AppNotification[]
  notificationHistory: AppNotification[]  // Persisted history for review
  addNotification: (
    type: 'info' | 'success' | 'warning' | 'error',
    message: string,
    options?: {
      title?: string
      action?: { label: string; path: string; params?: Record<string, string> }
      persistent?: boolean
    }
  ) => string
  removeNotification: (id: string) => void
  clearNotifications: () => void
  clearNotificationHistory: () => void

  // ============================================================================
  // Navigation State
  // ============================================================================

  // Pending navigation - used for cross-page state transfer
  pendingNavigation: {
    target: string
    params: Record<string, string>
  } | null
  setPendingNavigation: (nav: { target: string; params: Record<string, string> } | null) => void

  // Load sample/video in viewer helper
  loadInViewer: (videoPath: string, posePath?: string, segmentsPath?: string) => void

  // Load video in segmenter helper
  loadInSegmenter: (videoPath: string, elanPath?: string, anglesPath?: string, hamerPath?: string) => void

  // Add video to workspace from dataset browser
  addToWorkspace: (video: VideoInfo, datasetContext?: { id: string; name: string }) => void

  // Remove video from workspace
  removeFromWorkspace: (videoPath: string) => void

  // Check if video is in workspace
  isInWorkspace: (videoPath: string) => boolean
}

const defaultDataSource: DataSource = {
  type: 'none',
  videos: [],
}

const defaultWorkspaceContext: WorkspaceContext = {
  type: 'none',
  name: '',
  lastAccessed: 0,
}

const MAX_RECENT_ITEMS = 20
const MAX_RECENT_OUTPUT_PATHS = 10

export const useAppStore = create<AppState>()(
  persist(
    (set, get) => ({
      // Theme
      theme: 'dark',
      setTheme: (theme) => set({ theme }),
      toggleTheme: () => set((state) => ({ theme: state.theme === 'light' ? 'dark' : 'light' })),

      // Sidebar
      sidebarCollapsed: false,
      setSidebarCollapsed: (collapsed) => set({ sidebarCollapsed: collapsed }),

      // Workspace Context
      workspaceContext: defaultWorkspaceContext,
      setWorkspaceContext: (context) => set({ workspaceContext: { ...context, lastAccessed: Date.now() } }),
      clearWorkspaceContext: () => set({ workspaceContext: defaultWorkspaceContext }),

      // Recent Items
      recentItems: [],
      addRecentItem: (item) => set((state) => {
        const newItem = { ...item, timestamp: Date.now() }
        // Remove duplicate if exists
        const filtered = state.recentItems.filter(
          (i) => !(i.type === item.type && i.path === item.path)
        )
        // Add to front and limit
        return {
          recentItems: [newItem, ...filtered].slice(0, MAX_RECENT_ITEMS),
        }
      }),
      clearRecentItems: () => set({ recentItems: [] }),

      // Recent Output Paths
      recentOutputPaths: [],
      addRecentOutputPath: (path) => set((state) => {
        if (!path) return state
        // Remove duplicate if exists
        const filtered = state.recentOutputPaths.filter((p) => p !== path)
        // Add to front and limit
        return {
          recentOutputPaths: [path, ...filtered].slice(0, MAX_RECENT_OUTPUT_PATHS),
        }
      }),

      // Data Source
      dataSource: defaultDataSource,
      setDataSource: (source) => {
        // Clear error notifications when data source changes
        const currentNotifications = get().notifications
        const nonErrorNotifications = currentNotifications.filter(n => n.type !== 'error')
        set({
          dataSource: source,
          notifications: nonErrorNotifications,
        })
        // Also update workspace context when data source changes
        if (source.type === 'dataset' && source.datasetName) {
          get().setWorkspaceContext({
            type: 'dataset',
            name: source.datasetName,
            datasetId: source.datasetId,
            path: source.rootPath,
            lastAccessed: Date.now(),
          })
          get().addRecentItem({
            type: 'dataset',
            path: source.rootPath || '',
            name: source.datasetName,
            datasetId: source.datasetId,
          })
        } else if (source.type === 'local' && source.rootPath) {
          get().setWorkspaceContext({
            type: 'directory',
            name: source.rootPath.split('/').pop() || source.rootPath,
            path: source.rootPath,
            lastAccessed: Date.now(),
          })
          get().addRecentItem({
            type: 'directory',
            path: source.rootPath,
            name: source.rootPath.split('/').pop() || source.rootPath,
          })
        }
      },
      clearDataSource: () => set({
        dataSource: defaultDataSource,
        selectedVideoFiles: [],
        extractedFeatures: [],
      }),

      // Extraction paths
      extractionPaths: {},
      setExtractionPaths: (paths) => set((state) => ({
        extractionPaths: { ...state.extractionPaths, ...paths },
      })),

      // Output path
      outputPath: '',
      setOutputPath: (path) => {
        set({ outputPath: path })
        // Track recent output paths
        if (path) {
          get().addRecentOutputPath(path)
        }
      },

      // Extracted features
      extractedFeatures: [],
      addExtractedFeatures: (features) => set((state) => {
        const existing = state.extractedFeatures.findIndex(f => f.videoPath === features.videoPath)
        if (existing >= 0) {
          const updated = [...state.extractedFeatures]
          updated[existing] = { ...updated[existing], ...features }
          return { extractedFeatures: updated }
        }
        return { extractedFeatures: [...state.extractedFeatures, features] }
      }),
      getExtractedFeatures: (videoPath) => {
        return get().extractedFeatures.find(f => f.videoPath === videoPath)
      },

      // Current paths
      currentVideoPath: undefined,
      setCurrentVideoPath: (path) => {
        set({ currentVideoPath: path })
        // Track recent videos
        if (path) {
          get().addRecentItem({
            type: 'video',
            path,
            name: path.split('/').pop() || path,
          })
        }
      },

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

      selectedVideoFiles: [],
      setSelectedVideoFiles: (files) => set({ selectedVideoFiles: files }),
      toggleVideoSelection: (file) =>
        set((state) => {
          const exists = state.selectedVideoFiles.some((f) => f.path === file.path)
          if (exists) {
            return {
              selectedVideoFiles: state.selectedVideoFiles.filter((f) => f.path !== file.path),
            }
          }
          return {
            selectedVideoFiles: [...state.selectedVideoFiles, file],
          }
        }),

      // Extraction jobs
      activeExtractionJobs: [],
      addExtractionJob: (job) =>
        set((state) => ({
          activeExtractionJobs: [...state.activeExtractionJobs, job],
        })),
      updateExtractionJob: (job) =>
        set((state) => ({
          activeExtractionJobs: state.activeExtractionJobs.map((j) =>
            j.job_id === job.job_id ? job : j
          ),
        })),
      removeExtractionJob: (jobId) =>
        set((state) => ({
          activeExtractionJobs: state.activeExtractionJobs.filter((j) => j.job_id !== jobId),
        })),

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

      // Analysis
      selectedAnalysisDataset: null,
      setSelectedAnalysisDataset: (dataset) => set({ selectedAnalysisDataset: dataset }),

      apiHealthStatus: null,
      setApiHealthStatus: (status) => set({ apiHealthStatus: status }),

      // Enhanced Notifications with navigation actions and history
      notifications: [],
      notificationHistory: [],
      addNotification: (type, message, options) => {
        // Use crypto.randomUUID() for collision-resistant unique IDs
        // Falls back to timestamp + random string for older browsers
        const id = typeof crypto !== 'undefined' && crypto.randomUUID
          ? crypto.randomUUID()
          : `${Date.now()}-${Math.random().toString(36).substring(2, 11)}`
        const notification = {
          id,
          type,
          message,
          title: options?.title,
          action: options?.action,
          persistent: options?.persistent,
          timestamp: Date.now(),
        }
        set((state) => ({
          notifications: [...state.notifications, notification],
          // Add to history (keep last 100)
          notificationHistory: [notification, ...state.notificationHistory].slice(0, 100),
        }))
        return id
      },
      removeNotification: (id) =>
        set((state) => ({
          notifications: state.notifications.filter((n) => n.id !== id),
        })),
      clearNotifications: () => set({ notifications: [] }),
      clearNotificationHistory: () => set({ notificationHistory: [] }),

      // Navigation State
      pendingNavigation: null,
      setPendingNavigation: (nav) => set({ pendingNavigation: nav }),

      // Helper to load content in viewer (Annotate view mode)
      loadInViewer: (videoPath, posePath, segmentsPath) => {
        set({
          currentVideoPath: videoPath,
          currentPosePath: posePath,
          currentSegmentsPath: segmentsPath,
          pendingNavigation: {
            target: '/annotate',
            params: {
              video: videoPath,
              ...(posePath ? { poses: posePath } : {}),
              ...(segmentsPath ? { segments: segmentsPath } : {}),
            },
          },
        })
        // Track recent video
        get().addRecentItem({
          type: 'video',
          path: videoPath,
          name: videoPath.split('/').pop() || videoPath,
        })
      },

      // Helper to load content in segmenter (Annotate segment mode)
      loadInSegmenter: (videoPath, elanPath, anglesPath, hamerPath) => {
        set({
          currentVideoPath: videoPath,
          pendingNavigation: {
            target: '/annotate?mode=segment',
            params: {
              video: videoPath,
              ...(elanPath ? { elan: elanPath } : {}),
              ...(anglesPath ? { angles: anglesPath } : {}),
              ...(hamerPath ? { hamer: hamerPath } : {}),
            },
          },
        })
        // Track recent video
        get().addRecentItem({
          type: 'video',
          path: videoPath,
          name: videoPath.split('/').pop() || videoPath,
        })
      },

      // Add video to workspace
      addToWorkspace: (video, datasetContext) => {
        set((state) => {
          // Check if video already exists in workspace
          const exists = state.dataSource.videos.some(v => v.path === video.path)
          if (exists) return state

          // Add video to workspace, preserving or setting dataset context
          return {
            dataSource: {
              ...state.dataSource,
              type: state.dataSource.type === 'none' ? 'dataset' : state.dataSource.type,
              datasetId: datasetContext?.id || state.dataSource.datasetId,
              datasetName: datasetContext?.name || state.dataSource.datasetName,
              videos: [...state.dataSource.videos, video],
            },
          }
        })
        // Add notification
        get().addNotification('success', `Added "${video.name}" to workspace`, {
          title: 'Video Added',
          action: {
            label: 'View Workspace',
            path: '/annotate?mode=segment',
          },
        })
      },

      // Remove video from workspace
      removeFromWorkspace: (videoPath) => {
        set((state) => {
          const filtered = state.dataSource.videos.filter(v => v.path !== videoPath)
          // If no videos left, reset to 'none' type
          if (filtered.length === 0) {
            return {
              dataSource: {
                ...defaultDataSource,
              },
            }
          }
          return {
            dataSource: {
              ...state.dataSource,
              videos: filtered,
            },
          }
        })
      },

      // Check if video is in workspace
      isInWorkspace: (videoPath) => {
        return get().dataSource.videos.some(v => v.path === videoPath)
      },
    }),
    {
      name: 'vltk-storage',
      partialize: (state) => ({
        theme: state.theme,
        sidebarCollapsed: state.sidebarCollapsed,
        extractionPaths: state.extractionPaths,
        outputPath: state.outputPath,
        recentOutputPaths: state.recentOutputPaths,
        selectedAnalysisDataset: state.selectedAnalysisDataset,
        recentItems: state.recentItems,
        workspaceContext: state.workspaceContext,
        // Persist the last data source for quick resumption
        // Store root path so videos can be re-fetched on reload
        dataSource: state.dataSource.type !== 'none' ? {
          type: state.dataSource.type,
          datasetId: state.dataSource.datasetId,
          datasetName: state.dataSource.datasetName,
          rootPath: state.dataSource.rootPath,
          // Don't persist videos array - too large, will be re-fetched
          videos: [],
          // Flag to indicate videos need to be refreshed on app load
          _needsVideoRefresh: true,
        } : state.dataSource,
      }),
    }
  )
)

// ============================================================================
// Shallow Selectors for Performance
// ============================================================================
// Use these pre-built selectors to prevent unnecessary re-renders.
// They use useShallow to do shallow comparison of returned objects/arrays.

/**
 * Hook for theme state only - prevents re-renders from other state changes
 */
export const useTheme = () =>
  useAppStore(useShallow((state) => ({
    theme: state.theme,
    setTheme: state.setTheme,
    toggleTheme: state.toggleTheme,
  })))

/**
 * Hook for sidebar state only
 */
export const useSidebar = () =>
  useAppStore(useShallow((state) => ({
    sidebarCollapsed: state.sidebarCollapsed,
    setSidebarCollapsed: state.setSidebarCollapsed,
  })))

/**
 * Hook for data source state - commonly used across many components
 */
export const useDataSource = () =>
  useAppStore(useShallow((state) => ({
    dataSource: state.dataSource,
    setDataSource: state.setDataSource,
    clearDataSource: state.clearDataSource,
  })))

/**
 * Hook for workspace context state
 */
export const useWorkspaceContext = () =>
  useAppStore(useShallow((state) => ({
    workspaceContext: state.workspaceContext,
    setWorkspaceContext: state.setWorkspaceContext,
    clearWorkspaceContext: state.clearWorkspaceContext,
  })))

/**
 * Hook for recent items state
 */
export const useRecentItems = () =>
  useAppStore(useShallow((state) => ({
    recentItems: state.recentItems,
    addRecentItem: state.addRecentItem,
    clearRecentItems: state.clearRecentItems,
  })))

/**
 * Hook for notifications state
 */
export const useNotifications = () =>
  useAppStore(useShallow((state) => ({
    notifications: state.notifications,
    addNotification: state.addNotification,
    removeNotification: state.removeNotification,
    clearNotifications: state.clearNotifications,
  })))

/**
 * Hook for viewer playback state
 */
export const useViewerPlayback = () =>
  useAppStore(useShallow((state) => ({
    currentTime: state.currentTime,
    setCurrentTime: state.setCurrentTime,
    isPlaying: state.isPlaying,
    setIsPlaying: state.setIsPlaying,
  })))

/**
 * Hook for viewer paths state
 */
export const useViewerPaths = () =>
  useAppStore(useShallow((state) => ({
    currentVideoPath: state.currentVideoPath,
    setCurrentVideoPath: state.setCurrentVideoPath,
    currentPosePath: state.currentPosePath,
    setCurrentPosePath: state.setCurrentPosePath,
    currentSegmentsPath: state.currentSegmentsPath,
    setCurrentSegmentsPath: state.setCurrentSegmentsPath,
  })))

/**
 * Hook for viewer settings state
 */
export const useViewerSettings = () =>
  useAppStore(useShallow((state) => ({
    showPoseOverlay: state.showPoseOverlay,
    setShowPoseOverlay: state.setShowPoseOverlay,
    showSegments: state.showSegments,
    setShowSegments: state.setShowSegments,
    poseViewMode: state.poseViewMode,
    setPoseViewMode: state.setPoseViewMode,
    timelineZoom: state.timelineZoom,
    setTimelineZoom: state.setTimelineZoom,
  })))

/**
 * Hook for extraction state
 */
export const useExtraction = () =>
  useAppStore(useShallow((state) => ({
    extractionPaths: state.extractionPaths,
    setExtractionPaths: state.setExtractionPaths,
    outputPath: state.outputPath,
    setOutputPath: state.setOutputPath,
    extractedFeatures: state.extractedFeatures,
    addExtractedFeatures: state.addExtractedFeatures,
    getExtractedFeatures: state.getExtractedFeatures,
  })))

/**
 * Hook for video selection state
 */
export const useVideoSelection = () =>
  useAppStore(useShallow((state) => ({
    selectedVideoFiles: state.selectedVideoFiles,
    setSelectedVideoFiles: state.setSelectedVideoFiles,
    toggleVideoSelection: state.toggleVideoSelection,
  })))

/**
 * Hook for workspace video management
 */
export const useWorkspaceVideos = () =>
  useAppStore(useShallow((state) => ({
    videos: state.dataSource.videos,
    addToWorkspace: state.addToWorkspace,
    removeFromWorkspace: state.removeFromWorkspace,
    isInWorkspace: state.isInWorkspace,
  })))

/**
 * Hook for navigation helpers
 */
export const useNavigationHelpers = () =>
  useAppStore(useShallow((state) => ({
    loadInViewer: state.loadInViewer,
    loadInSegmenter: state.loadInSegmenter,
    pendingNavigation: state.pendingNavigation,
    setPendingNavigation: state.setPendingNavigation,
  })))
