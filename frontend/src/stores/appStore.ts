import { create } from 'zustand'
import { persist } from 'zustand/middleware'
import { useShallow } from 'zustand/react/shallow'
import type { Segment, VideoInfo } from '@/types'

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
  /** Flag indicating videos need to be re-fetched (set after persistence restore) */
  _needsVideoRefresh?: boolean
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

  // ============================================================================
  // Data Source State
  // ============================================================================

  // Data Source - the primary source of data for the session
  dataSource: DataSource
  setDataSource: (source: DataSource) => void
  clearDataSource: () => void

  // ============================================================================
  // Viewer State
  // ============================================================================

  // Current project/session
  currentVideoPath?: string
  setCurrentVideoPath: (path?: string) => void

  currentSegmentsPath?: string
  setCurrentSegmentsPath: (path?: string) => void

  // Playback state
  currentTime: number
  setCurrentTime: (time: number) => void

  isPlaying: boolean
  setIsPlaying: (playing: boolean) => void

  // Viewer settings
  showSegments: boolean
  setShowSegments: (show: boolean) => void

  // Timeline
  timelineZoom: number
  setTimelineZoom: (zoom: number) => void

  // ============================================================================
  // Selection State
  // ============================================================================

  selectedSegment?: Segment
  setSelectedSegment: (segment?: Segment) => void

  selectedVideoFiles: VideoInfo[]
  setSelectedVideoFiles: (files: VideoInfo[]) => void
  toggleVideoSelection: (file: VideoInfo) => void

  // ============================================================================
  // Analysis State
  // ============================================================================

  // API health status
  apiHealthStatus: ApiHealthStatus | null
  setApiHealthStatus: (status: ApiHealthStatus | null) => void

  // ============================================================================
  // Notification State
  // ============================================================================

  notifications: AppNotification[]
  notificationHistory: AppNotification[]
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

  pendingNavigation: {
    target: string
    params: Record<string, string>
  } | null
  setPendingNavigation: (nav: { target: string; params: Record<string, string> } | null) => void

  // Load sample/video in viewer helper
  loadInViewer: (videoPath: string, segmentsPath?: string) => void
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
        const filtered = state.recentItems.filter(
          (i) => !(i.type === item.type && i.path === item.path)
        )
        return {
          recentItems: [newItem, ...filtered].slice(0, MAX_RECENT_ITEMS),
        }
      }),
      clearRecentItems: () => set({ recentItems: [] }),

      // Data Source
      dataSource: defaultDataSource,
      setDataSource: (source) => {
        const currentNotifications = get().notifications
        const nonErrorNotifications = currentNotifications.filter(n => n.type !== 'error')
        set({
          dataSource: source,
          notifications: nonErrorNotifications,
        })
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
        workspaceContext: defaultWorkspaceContext,
        selectedVideoFiles: [],
      }),

      // Current paths
      currentVideoPath: undefined,
      setCurrentVideoPath: (path) => {
        set({ currentVideoPath: path })
        if (path) {
          get().addRecentItem({
            type: 'video',
            path,
            name: path.split('/').pop() || path,
          })
        }
      },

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

      // Viewer settings
      showSegments: true,
      setShowSegments: (show) => set({ showSegments: show }),

      // Timeline
      timelineZoom: 1,
      setTimelineZoom: (zoom) => set({ timelineZoom: zoom }),

      // Analysis
      apiHealthStatus: null,
      setApiHealthStatus: (status) => set({ apiHealthStatus: status }),

      // Notifications
      notifications: [],
      notificationHistory: [],
      addNotification: (type, message, options) => {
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

      // Helper to load content in viewer
      loadInViewer: (videoPath, segmentsPath) => {
        set({
          currentVideoPath: videoPath,
          currentSegmentsPath: segmentsPath,
          pendingNavigation: {
            target: '/viewer',
            params: {
              video: videoPath,
              ...(segmentsPath ? { segments: segmentsPath } : {}),
            },
          },
        })
        get().addRecentItem({
          type: 'video',
          path: videoPath,
          name: videoPath.split('/').pop() || videoPath,
        })
      },
    }),
    {
      name: 'vltk-storage',
      partialize: (state) => ({
        theme: state.theme,
        sidebarCollapsed: state.sidebarCollapsed,
        recentItems: state.recentItems,
        workspaceContext: state.workspaceContext,
        dataSource: state.dataSource.type !== 'none' ? {
          type: state.dataSource.type,
          datasetId: state.dataSource.datasetId,
          datasetName: state.dataSource.datasetName,
          rootPath: state.dataSource.rootPath,
          videos: [],
          _needsVideoRefresh: true,
        } : state.dataSource,
      }),
    }
  )
)

// ============================================================================
// Shallow Selectors for Performance
// ============================================================================

export const useTheme = () =>
  useAppStore(useShallow((state) => ({
    theme: state.theme,
    setTheme: state.setTheme,
    toggleTheme: state.toggleTheme,
  })))

export const useSidebar = () =>
  useAppStore(useShallow((state) => ({
    sidebarCollapsed: state.sidebarCollapsed,
    setSidebarCollapsed: state.setSidebarCollapsed,
  })))

export const useDataSource = () =>
  useAppStore(useShallow((state) => ({
    dataSource: state.dataSource,
    setDataSource: state.setDataSource,
    clearDataSource: state.clearDataSource,
  })))

export const useWorkspaceContext = () =>
  useAppStore(useShallow((state) => ({
    workspaceContext: state.workspaceContext,
    setWorkspaceContext: state.setWorkspaceContext,
    clearWorkspaceContext: state.clearWorkspaceContext,
  })))

export const useRecentItems = () =>
  useAppStore(useShallow((state) => ({
    recentItems: state.recentItems,
    addRecentItem: state.addRecentItem,
    clearRecentItems: state.clearRecentItems,
  })))

export const useNotifications = () =>
  useAppStore(useShallow((state) => ({
    notifications: state.notifications,
    addNotification: state.addNotification,
    removeNotification: state.removeNotification,
    clearNotifications: state.clearNotifications,
  })))

export const useViewerPlayback = () =>
  useAppStore(useShallow((state) => ({
    currentTime: state.currentTime,
    setCurrentTime: state.setCurrentTime,
    isPlaying: state.isPlaying,
    setIsPlaying: state.setIsPlaying,
  })))

export const useViewerPaths = () =>
  useAppStore(useShallow((state) => ({
    currentVideoPath: state.currentVideoPath,
    setCurrentVideoPath: state.setCurrentVideoPath,
    currentSegmentsPath: state.currentSegmentsPath,
    setCurrentSegmentsPath: state.setCurrentSegmentsPath,
  })))

export const useViewerSettings = () =>
  useAppStore(useShallow((state) => ({
    showSegments: state.showSegments,
    setShowSegments: state.setShowSegments,
    timelineZoom: state.timelineZoom,
    setTimelineZoom: state.setTimelineZoom,
  })))

export const useVideoSelection = () =>
  useAppStore(useShallow((state) => ({
    selectedVideoFiles: state.selectedVideoFiles,
    setSelectedVideoFiles: state.setSelectedVideoFiles,
    toggleVideoSelection: state.toggleVideoSelection,
  })))

export const useNavigationHelpers = () =>
  useAppStore(useShallow((state) => ({
    loadInViewer: state.loadInViewer,
    pendingNavigation: state.pendingNavigation,
    setPendingNavigation: state.setPendingNavigation,
  })))
