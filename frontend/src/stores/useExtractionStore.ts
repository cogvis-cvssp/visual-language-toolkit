import { create } from 'zustand'
import { persist } from 'zustand/middleware'
import type { ExtractionJob } from '@/types'

// ============================================================================
// Type Definitions
// ============================================================================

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

interface ExtractionState {
  // Extraction checkpoint paths
  extractionPaths: ExtractionPaths
  setExtractionPaths: (paths: Partial<ExtractionPaths>) => void

  // Output path for extractions
  outputPath: string
  setOutputPath: (path: string) => void

  // Recent output directories
  recentOutputPaths: string[]
  addRecentOutputPath: (path: string) => void

  // Extracted features tracking
  extractedFeatures: ExtractedFeatures[]
  addExtractedFeatures: (features: ExtractedFeatures) => void
  getExtractedFeatures: (videoPath: string) => ExtractedFeatures | undefined
  clearExtractedFeatures: () => void

  // Extraction jobs
  activeExtractionJobs: ExtractionJob[]
  addExtractionJob: (job: ExtractionJob) => void
  updateExtractionJob: (job: ExtractionJob) => void
  removeExtractionJob: (jobId: string) => void
}

const MAX_RECENT_OUTPUT_PATHS = 10

export const useExtractionStore = create<ExtractionState>()(
  persist(
    (set, get) => ({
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
      clearExtractedFeatures: () => set({ extractedFeatures: [] }),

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
    }),
    {
      name: 'vltk-extraction-storage',
      partialize: (state) => ({
        extractionPaths: state.extractionPaths,
        outputPath: state.outputPath,
        recentOutputPaths: state.recentOutputPaths,
      }),
    }
  )
)
