import { create } from 'zustand'
import { persist } from 'zustand/middleware'
import * as api from '@/api'
import type { WorkspaceScanResponse, WorkspaceFileInfo, WorkspaceMatch } from '@/api'
import { useAppStore } from './appStore'

// ============================================================================
// Workspace State Types
// ============================================================================

export interface WorkspaceState {
  // State
  sourcePath: string
  sourceType: 'directory' | 'upload' | 'url' | 'none'
  matches: WorkspaceMatch[]
  unmatchedVideos: WorkspaceFileInfo[]
  unmatchedElan: WorkspaceFileInfo[]
  features: WorkspaceFileInfo[]
  isScanning: boolean
  scanError: string | null
  counts: Record<string, number>
  annotatorId: string

  // Actions
  scanDirectory: (path: string, recursive?: boolean) => Promise<void>
  uploadFiles: (files: File[]) => Promise<void>
  fetchUrl: (url: string, filename?: string) => Promise<void>
  manualMatch: (videoPath: string, elanPath: string | null) => Promise<void>
  clearWorkspace: () => void
  rescan: () => Promise<void>
  loadStatus: () => Promise<void>
  setAnnotatorId: (id: string) => Promise<void>

  // Bridge to appStore
  _syncToAppStore: () => void
  _applyResponse: (response: WorkspaceScanResponse, type: 'directory' | 'upload' | 'url') => void
}

// ============================================================================
// Default State
// ============================================================================

const defaultState = {
  sourcePath: '',
  sourceType: 'none' as const,
  matches: [] as WorkspaceMatch[],
  unmatchedVideos: [] as WorkspaceFileInfo[],
  unmatchedElan: [] as WorkspaceFileInfo[],
  features: [] as WorkspaceFileInfo[],
  isScanning: false,
  scanError: null as string | null,
  counts: {} as Record<string, number>,
  annotatorId: '',
}

// ============================================================================
// Store
// ============================================================================

export const useWorkspaceStore = create<WorkspaceState>()(
  persist(
    (set, get) => ({
      ...defaultState,

      /**
       * Apply a scan/status response to store state and sync to appStore.
       */
      _applyResponse: (response: WorkspaceScanResponse, type: 'directory' | 'upload' | 'url') => {
        set({
          sourcePath: response.path,
          sourceType: type,
          matches: response.matches,
          unmatchedVideos: response.unmatched_videos,
          unmatchedElan: response.unmatched_elan,
          features: response.features,
          counts: response.counts,
          annotatorId: response.annotator_id || get().annotatorId,
          isScanning: false,
          scanError: null,
        })
        get()._syncToAppStore()
      },

      /**
       * Scan a local directory for videos, ELAN files, and features.
       * Sets all match data from the response.
       */
      scanDirectory: async (path: string, recursive = true) => {
        set({ isScanning: true, scanError: null })
        try {
          const response = await api.scanWorkspace(path, recursive)
          get()._applyResponse(response, 'directory')
        } catch (error) {
          const message = error instanceof Error ? error.message : 'Failed to scan directory'
          set({ isScanning: false, scanError: message })
        }
      },

      /**
       * Upload files to the workspace, then rescan to pick them up.
       */
      uploadFiles: async (files: File[]) => {
        set({ isScanning: true, scanError: null })
        try {
          const response = await api.uploadWorkspaceFiles(files)
          get()._applyResponse(response, 'upload')
        } catch (error) {
          const message = error instanceof Error ? error.message : 'Failed to upload files'
          set({ isScanning: false, scanError: message })
        }
      },

      /**
       * Download a file from a URL into the workspace.
       */
      fetchUrl: async (url: string, filename?: string) => {
        set({ isScanning: true, scanError: null })
        try {
          const response = await api.fetchWorkspaceUrl(url, filename)
          get()._applyResponse(response, 'url')
        } catch (error) {
          const message = error instanceof Error ? error.message : 'Failed to fetch URL'
          set({ isScanning: false, scanError: message })
        }
      },

      /**
       * Manually pair a video with an ELAN file (or unpair by passing null).
       */
      manualMatch: async (videoPath: string, elanPath: string | null) => {
        try {
          const response = await api.manualMatchWorkspace(videoPath, elanPath)
          // Preserve current sourceType since manual matching doesn't change the source
          const currentType = get().sourceType
          get()._applyResponse(response, currentType === 'none' ? 'directory' : currentType)
        } catch (error) {
          const message = error instanceof Error ? error.message : 'Failed to update match'
          set({ scanError: message })
        }
      },

      /**
       * Set the annotator ID for ELAN exports.
       */
      setAnnotatorId: async (id: string) => {
        try {
          await api.setAnnotatorId(id)
          set({ annotatorId: id })
        } catch {
          // Still update locally even if server call fails
          set({ annotatorId: id })
        }
      },

      /**
       * Clear all workspace data and reset to initial state.
       */
      clearWorkspace: () => {
        // Fire-and-forget the server clear -- don't block the UI
        api.clearWorkspace().catch(() => {
          // Silently ignore errors on clear
        })
        set({ ...defaultState })
        // Also clear appStore data source
        useAppStore.getState().clearDataSource()
      },

      /**
       * Rescan the current workspace path.
       */
      rescan: async () => {
        const { sourcePath, sourceType } = get()
        if (!sourcePath || sourceType === 'none') return
        set({ isScanning: true, scanError: null })
        try {
          const response = await api.rescanWorkspace()
          get()._applyResponse(response, sourceType)
        } catch (error) {
          const message = error instanceof Error ? error.message : 'Failed to rescan'
          set({ isScanning: false, scanError: message })
        }
      },

      /**
       * Load current workspace status from the server (used on app startup).
       */
      loadStatus: async () => {
        try {
          const response = await api.getWorkspaceStatus()
          if (response.path) {
            const currentType = get().sourceType
            get()._applyResponse(response, currentType === 'none' ? 'directory' : currentType)
          }
        } catch {
          // Server may not have a workspace yet -- that's fine
        }
      },

      /**
       * Bridge workspace data to appStore's dataSource so existing components
       * that read from appStore continue to work.
       */
      _syncToAppStore: () => {
        const state = get()
        const appStore = useAppStore.getState()

        // Build a video list from matches + unmatched videos
        const videos = [
          ...state.matches.map((m) => ({
            path: m.video.path,
            name: m.video.name,
            size_mb: m.video.size_mb,
            duration_sec: m.video.duration_sec,
            fps: m.video.fps,
          })),
          ...state.unmatchedVideos.map((v) => ({
            path: v.path,
            name: v.name,
            size_mb: v.size_mb,
            duration_sec: v.duration_sec,
            fps: v.fps,
          })),
        ]

        appStore.setDataSource({
          type: 'local',
          rootPath: state.sourcePath,
          videos,
        })
      },
    }),
    {
      name: 'vltk-workspace',
      partialize: (state) => ({
        sourcePath: state.sourcePath,
        sourceType: state.sourceType,
        annotatorId: state.annotatorId,
      }),
      onRehydrateStorage: () => (state) => {
        // After restoring persisted state, load full data from server
        if (state?.sourcePath && state.sourceType !== 'none') {
          state.loadStatus()
        }
      },
    }
  )
)
