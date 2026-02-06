/**
 * Centralized query key factory for React Query.
 *
 * Using a factory function ensures consistent cache keys across the app,
 * preventing duplicate requests and enabling proper cache invalidation.
 *
 * IMPORTANT: Always use these keys instead of inline string arrays.
 * - Good: queryKey: queryKeys.datasets.list()
 * - Bad:  queryKey: ['datasets-list']
 */

export const queryKeys = {
  // ============================================================================
  // Datasets
  // ============================================================================
  datasets: {
    all: ['datasets'] as const,
    list: () => [...queryKeys.datasets.all, 'list'] as const,
    detail: (id: string) => [...queryKeys.datasets.all, 'detail', id] as const,
    samples: (id: string, split?: string, offset?: number) =>
      [...queryKeys.datasets.all, 'samples', id, split, offset] as const,
    sample: (datasetId: string, sampleId: string) =>
      [...queryKeys.datasets.all, 'sample', datasetId, sampleId] as const,
    vocabulary: (id: string, maxSamples?: number) =>
      [...queryKeys.datasets.all, 'vocabulary', id, maxSamples] as const,
    videos: (id: string) => [...queryKeys.datasets.all, 'videos', id] as const,
    glossExamples: (id: string, gloss: string) =>
      [...queryKeys.datasets.all, 'glossExamples', id, gloss] as const,
  },

  // ============================================================================
  // Connections
  // ============================================================================
  connections: {
    all: ['dataset-connections'] as const,
    list: () => [...queryKeys.connections.all, 'list'] as const,
    validation: () => [...queryKeys.connections.all, 'validation'] as const,
    videos: (name: string) => [...queryKeys.connections.all, 'videos', name] as const,
  },

  // ============================================================================
  // Health & Status
  // ============================================================================
  health: {
    api: ['api-health'] as const,
    gpu: ['gpu-status'] as const,
    info: ['api-info'] as const,
  },

  // ============================================================================
  // Extraction Jobs
  // ============================================================================
  jobs: {
    all: ['extraction-jobs'] as const,
    list: () => [...queryKeys.jobs.all, 'list'] as const,
    detail: (id: string) => [...queryKeys.jobs.all, 'detail', id] as const,
    logs: (id: string) => [...queryKeys.jobs.all, 'logs', id] as const,
  },

  // ============================================================================
  // Analysis
  // ============================================================================
  analysis: {
    concordance: (dataset: string, gloss: string, window?: number) =>
      ['analysis', 'concordance', dataset, gloss, window] as const,
    ngrams: (dataset: string, n: number, minFreq?: number) =>
      ['analysis', 'ngrams', dataset, n, minFreq] as const,
    cooccurrence: (dataset: string, gloss: string, window?: number) =>
      ['analysis', 'cooccurrence', dataset, gloss, window] as const,
    duration: (dataset: string, gloss?: string) =>
      ['analysis', 'duration', dataset, gloss] as const,
    minimalPairs: (dataset: string, threshold?: number) =>
      ['analysis', 'minimal-pairs', dataset, threshold] as const,
    matrix: (dataset: string, topN?: number) =>
      ['analysis', 'matrix', dataset, topN] as const,
  },

  // ============================================================================
  // Unified Annotations
  // ============================================================================
  annotations: {
    all: ['annotations'] as const,
    datasets: () => [...queryKeys.annotations.all, 'datasets'] as const,
    samples: (dataset: string, split?: string, limit?: number, offset?: number) =>
      [...queryKeys.annotations.all, 'samples', dataset, split, limit, offset] as const,
    sample: (dataset: string, sampleId: string) =>
      [...queryKeys.annotations.all, 'sample', dataset, sampleId] as const,
    segments: (dataset: string, sampleId: string) =>
      [...queryKeys.annotations.all, 'segments', dataset, sampleId] as const,
  },

  // ============================================================================
  // Poses & Features
  // ============================================================================
  poses: {
    load: (path: string) => ['poses', 'load', path] as const,
    metadata: (path: string) => ['poses', 'metadata', path] as const,
  },

  features: {
    availability: (dataset: string) => ['features', 'availability', dataset] as const,
    summary: (dataset: string) => ['features', 'summary', dataset] as const,
  },

  // ============================================================================
  // Videos
  // ============================================================================
  videos: {
    discover: (path: string) => ['videos', 'discover', path] as const,
    info: (path: string) => ['videos', 'info', path] as const,
    stream: (path: string) => ['videos', 'stream', path] as const,
  },

  // ============================================================================
  // Settings
  // ============================================================================
  settings: {
    all: ['settings'] as const,
    paths: () => [...queryKeys.settings.all, 'paths'] as const,
    logs: () => [...queryKeys.settings.all, 'logs'] as const,
  },
} as const

// Type helper for query key values
export type QueryKeys = typeof queryKeys
