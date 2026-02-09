import { create } from 'zustand'
import { persist } from 'zustand/middleware'
import * as api from '@/api'
import type { WorkspaceScanResponse, WorkspaceFileInfo, WorkspaceMatch, WorkspaceListItem } from '@/api'
import { useAppStore } from './appStore'
import type { ExtractedFeatures } from './appStore'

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

  // Multi-workspace state
  workspaces: WorkspaceListItem[]
  activeWorkspaceName: string | null

  // Actions
  scanDirectory: (path: string, recursive?: boolean) => Promise<void>
  uploadFiles: (files: File[]) => Promise<void>
  fetchUrl: (url: string, filename?: string) => Promise<void>
  manualMatch: (videoPath: string, elanPath: string | null) => Promise<void>
  clearWorkspace: () => void
  rescan: () => Promise<void>
  loadStatus: () => Promise<void>
  setAnnotatorId: (id: string) => Promise<void>

  // Multi-workspace actions
  listWorkspaces: () => Promise<void>
  createWorkspace: (name: string, folderPath: string, recursive?: boolean) => Promise<void>
  switchWorkspace: (name: string) => Promise<void>
  deleteWorkspace: (name: string) => Promise<void>
  renameWorkspace: (oldName: string, newName: string) => Promise<void>
  detachVideo: (videoPath: string) => Promise<void>
  reattachVideo: (videoPath: string) => Promise<void>
  addVideoRef: (videoPath: string) => Promise<void>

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
  workspaces: [] as WorkspaceListItem[],
  activeWorkspaceName: null as string | null,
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
       * Also extracts workspace_name from the response when present.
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
          // Update active workspace name when present in the response
          ...(response.workspace_name ? { activeWorkspaceName: response.workspace_name } : {}),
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

      // ====================================================================
      // Multi-workspace actions
      // ====================================================================

      /**
       * Fetch the list of all workspaces from the server.
       */
      listWorkspaces: async () => {
        try {
          const response = await api.listWorkspaces()
          set({
            workspaces: response.workspaces,
            activeWorkspaceName: response.active_workspace ?? get().activeWorkspaceName,
          })
        } catch (error) {
          const message = error instanceof Error ? error.message : 'Failed to list workspaces'
          set({ scanError: message })
        }
      },

      /**
       * Create a new named workspace from a folder path.
       * The new workspace becomes the active workspace.
       */
      createWorkspace: async (name: string, folderPath: string, recursive = true) => {
        set({ isScanning: true, scanError: null })
        try {
          const response = await api.createWorkspace(name, folderPath, recursive)
          get()._applyResponse(response, 'directory')
          // Refresh workspace list
          get().listWorkspaces()
        } catch (error) {
          const message = error instanceof Error ? error.message : 'Failed to create workspace'
          set({ isScanning: false, scanError: message })
        }
      },

      /**
       * Switch to a different workspace by name.
       */
      switchWorkspace: async (name: string) => {
        set({ isScanning: true, scanError: null })
        try {
          const response = await api.switchWorkspace(name)
          get()._applyResponse(response, 'directory')
          // Refresh workspace list to update last_accessed
          get().listWorkspaces()
        } catch (error) {
          const message = error instanceof Error ? error.message : 'Failed to switch workspace'
          set({ isScanning: false, scanError: message })
        }
      },

      /**
       * Delete a workspace configuration (does NOT delete files on disk).
       * If the deleted workspace was active, reset state.
       */
      deleteWorkspace: async (name: string) => {
        try {
          await api.deleteWorkspace(name)
          const isActive = get().activeWorkspaceName === name
          // Remove from local list
          set((state) => ({
            workspaces: state.workspaces.filter((w) => w.name !== name),
            // If we deleted the active workspace, reset state
            ...(isActive ? {
              ...defaultState,
              workspaces: state.workspaces.filter((w) => w.name !== name),
            } : {}),
          }))
          if (isActive) {
            useAppStore.getState().clearDataSource()
          }
        } catch (error) {
          const message = error instanceof Error ? error.message : 'Failed to delete workspace'
          set({ scanError: message })
        }
      },

      /**
       * Rename a workspace.
       */
      renameWorkspace: async (oldName: string, newName: string) => {
        try {
          await api.renameWorkspace(oldName, newName)
          set((state) => ({
            workspaces: state.workspaces.map((w) =>
              w.name === oldName ? { ...w, name: newName } : w
            ),
            activeWorkspaceName: state.activeWorkspaceName === oldName ? newName : state.activeWorkspaceName,
          }))
        } catch (error) {
          const message = error instanceof Error ? error.message : 'Failed to rename workspace'
          set({ scanError: message })
        }
      },

      /**
       * Detach (hide) a video from the active workspace.
       */
      detachVideo: async (videoPath: string) => {
        try {
          const response = await api.detachVideo(videoPath)
          const currentType = get().sourceType
          get()._applyResponse(response, currentType === 'none' ? 'directory' : currentType)
        } catch (error) {
          const message = error instanceof Error ? error.message : 'Failed to detach video'
          set({ scanError: message })
        }
      },

      /**
       * Re-attach a previously detached video.
       */
      reattachVideo: async (videoPath: string) => {
        try {
          const response = await api.reattachVideo(videoPath)
          const currentType = get().sourceType
          get()._applyResponse(response, currentType === 'none' ? 'directory' : currentType)
        } catch (error) {
          const message = error instanceof Error ? error.message : 'Failed to reattach video'
          set({ scanError: message })
        }
      },

      /**
       * Add an external video reference to the active workspace.
       */
      addVideoRef: async (videoPath: string) => {
        try {
          const response = await api.addVideoRef(videoPath)
          const currentType = get().sourceType
          get()._applyResponse(response, currentType === 'none' ? 'directory' : currentType)
        } catch (error) {
          const message = error instanceof Error ? error.message : 'Failed to add video'
          set({ scanError: message })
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
       * Retries once after a short delay if the server is not ready.
       */
      loadStatus: async () => {
        const tryLoad = async (): Promise<boolean> => {
          try {
            const response = await api.getWorkspaceStatus()
            if (response.path) {
              const currentType = get().sourceType
              get()._applyResponse(response, currentType === 'none' ? 'directory' : currentType)
              return true
            }
            return false
          } catch {
            return false
          }
        }

        // First attempt
        const ok = await tryLoad()
        if (!ok && get().sourcePath) {
          // Retry after 2s -- server may still be starting
          await new Promise((r) => setTimeout(r, 2000))
          await tryLoad()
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

        // Bridge extracted features from workspace matches to appStore
        for (const match of state.matches) {
          if (match.features.length === 0) continue
          const features: ExtractedFeatures = { videoPath: match.video.path }
          for (const f of match.features) {
            if (f.feature_type === 'mediapipe') features.mediapipe = f.path
            else if (f.feature_type === 'wilor') features.wilor = f.path
            else if (f.feature_type === 'smpl' || f.feature_type === 'nlf') features.nlf = f.path
          }
          if (features.mediapipe || features.wilor || features.nlf) {
            appStore.addExtractedFeatures(features)
          }
        }
      },
    }),
    {
      name: 'vltk-workspace',
      partialize: (state) => ({
        sourcePath: state.sourcePath,
        sourceType: state.sourceType,
        annotatorId: state.annotatorId,
        // Persist matches so videos appear immediately on page reload
        matches: state.matches,
        unmatchedVideos: state.unmatchedVideos,
        unmatchedElan: state.unmatchedElan,
        features: state.features,
        counts: state.counts,
        // Multi-workspace persistence
        workspaces: state.workspaces,
        activeWorkspaceName: state.activeWorkspaceName,
      }),
      onRehydrateStorage: () => (state) => {
        if (!state) return
        // If we have persisted workspace data, sync to appStore immediately
        // so videos are visible before the server responds
        if (state.sourcePath && state.sourceType !== 'none') {
          state._syncToAppStore()
          // Then refresh from server in the background for latest data
          state.loadStatus()
        }
        // Always refresh workspace list from server
        state.listWorkspaces()
      },
    }
  )
)
