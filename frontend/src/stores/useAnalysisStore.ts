import { create } from 'zustand'
import { persist } from 'zustand/middleware'

// ============================================================================
// Type Definitions
// ============================================================================

export interface ApiHealthStatus {
  status: string
  timestamp: string
}

interface AnalysisState {
  // Selected dataset for analysis operations
  selectedAnalysisDataset: string | null
  setSelectedAnalysisDataset: (dataset: string | null) => void

  // API health status
  apiHealthStatus: ApiHealthStatus | null
  setApiHealthStatus: (status: ApiHealthStatus | null) => void
}

export const useAnalysisStore = create<AnalysisState>()(
  persist(
    (set) => ({
      // Analysis
      selectedAnalysisDataset: null,
      setSelectedAnalysisDataset: (dataset) => set({ selectedAnalysisDataset: dataset }),

      // API health status
      apiHealthStatus: null,
      setApiHealthStatus: (status) => set({ apiHealthStatus: status }),
    }),
    {
      name: 'vltk-analysis-storage',
      partialize: (state) => ({
        selectedAnalysisDataset: state.selectedAnalysisDataset,
      }),
    }
  )
)
