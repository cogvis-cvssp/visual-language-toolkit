import { create } from 'zustand'
import { persist } from 'zustand/middleware'
import type { VideoInfo, SampleInfo } from '@/types'

// ============================================================================
// Type Definitions
// ============================================================================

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

export interface RecentItem {
  type: 'video' | 'features' | 'dataset' | 'directory'
  path: string
  name: string
  timestamp: number
  datasetId?: string
}

export interface WorkspaceContext {
  type: 'dataset' | 'directory' | 'none'
  name: string
  path?: string
  datasetId?: string
  lastAccessed: number
}

interface DataSourceState {
  // Data Source - the primary source of data for the session
  dataSource: DataSource
  setDataSource: (source: DataSource) => void
  clearDataSource: () => void

  // Workspace Context
  workspaceContext: WorkspaceContext
  setWorkspaceContext: (context: WorkspaceContext) => void
  clearWorkspaceContext: () => void

  // Recent Items
  recentItems: RecentItem[]
  addRecentItem: (item: Omit<RecentItem, 'timestamp'>) => void
  clearRecentItems: () => void

  // Video selection
  selectedVideoFiles: VideoInfo[]
  setSelectedVideoFiles: (files: VideoInfo[]) => void
  toggleVideoSelection: (file: VideoInfo) => void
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

export const useDataSourceStore = create<DataSourceState>()(
  persist(
    (set, get) => ({
      // Data Source
      dataSource: defaultDataSource,
      setDataSource: (source) => {
        set({ dataSource: source })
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
      }),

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

      // Video selection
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
    }),
    {
      name: 'vltk-datasource-storage',
      partialize: (state) => ({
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
