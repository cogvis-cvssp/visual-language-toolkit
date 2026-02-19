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
  // Health & Status
  // ============================================================================
  health: {
    api: ['api-health'] as const,
    info: ['api-info'] as const,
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
  // Segments
  // ============================================================================
  segments: {
    load: (path: string) => ['segments', 'load', path] as const,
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

  // ============================================================================
  // Workspace
  // ============================================================================
  workspace: {
    all: ['workspace'] as const,
    status: () => [...queryKeys.workspace.all, 'status'] as const,
    scan: (path: string) => [...queryKeys.workspace.all, 'scan', path] as const,
  },

  // ============================================================================
  // Corpus
  // ============================================================================
  corpus: {
    all: ['corpus'] as const,
    status: (workspace?: string) => [...queryKeys.corpus.all, 'status', workspace] as const,
    summary: (workspace?: string) => [...queryKeys.corpus.all, 'summary', workspace] as const,
    glosses: (topN?: number, workspace?: string) => [...queryKeys.corpus.all, 'glosses', topN, workspace] as const,
    glossOccurrences: (gloss: string, signerId?: string, workspace?: string, tierId?: string) =>
      [...queryKeys.corpus.all, 'occurrences', gloss, signerId, workspace, tierId] as const,
    glossStats: (gloss: string, signerId?: string, workspace?: string, tierId?: string) =>
      [...queryKeys.corpus.all, 'stats', gloss, signerId, workspace, tierId] as const,
    glossSignerComparison: (gloss: string, workspace?: string, tierId?: string) =>
      [...queryKeys.corpus.all, 'signer-comparison', gloss, workspace, tierId] as const,
    vocabulary: (limit?: number, workspace?: string) =>
      [...queryKeys.corpus.all, 'vocabulary', limit, workspace] as const,
    concordance: (target: string, contextWindow?: number, workspace?: string) =>
      [...queryKeys.corpus.all, 'concordance', target, contextWindow, workspace] as const,
    ngrams: (n?: number, limit?: number, workspace?: string) =>
      [...queryKeys.corpus.all, 'ngrams', n, limit, workspace] as const,
    cooccurrence: (target: string, window?: number, limit?: number, workspace?: string) =>
      [...queryKeys.corpus.all, 'cooccurrence', target, window, limit, workspace] as const,
    cooccurrenceMatrix: (topN?: number, window?: number, workspace?: string) =>
      [...queryKeys.corpus.all, 'cooccurrence-matrix', topN, window, workspace] as const,
    durationAnalysis: (limit?: number, minCount?: number, workspace?: string) =>
      [...queryKeys.corpus.all, 'duration-analysis', limit, minCount, workspace] as const,
    minimalPairs: (threshold?: number, maxPairs?: number, workspace?: string) =>
      [...queryKeys.corpus.all, 'minimal-pairs', threshold, maxPairs, workspace] as const,
    dashboard: (workspace?: string) =>
      [...queryKeys.corpus.all, 'dashboard', workspace] as const,
    frequencyDistribution: (limit?: number, workspace?: string) =>
      [...queryKeys.corpus.all, 'freq-dist', limit, workspace] as const,
    durationHistogram: (bins?: number, maxMs?: number, workspace?: string) =>
      [...queryKeys.corpus.all, 'dur-hist', bins, maxMs, workspace] as const,
    lexicalRichness: (mattrWindow?: number, workspace?: string) =>
      [...queryKeys.corpus.all, 'lexical-richness', mattrWindow, workspace] as const,
    perSignerRichness: (mattrWindow?: number, workspace?: string) =>
      [...queryKeys.corpus.all, 'per-signer-richness', mattrWindow, workspace] as const,
    transitions: (topN?: number, workspace?: string) =>
      [...queryKeys.corpus.all, 'transitions', topN, workspace] as const,
    fluency: (workspace?: string) =>
      [...queryKeys.corpus.all, 'fluency', workspace] as const,
    perSignerFluency: (workspace?: string) =>
      [...queryKeys.corpus.all, 'per-signer-fluency', workspace] as const,
    pathExtractionPreview: (segmentIndex: number, workspace?: string) =>
      [...queryKeys.corpus.all, 'path-extraction-preview', segmentIndex, workspace] as const,
    signersPerFile: (workspace?: string) =>
      [...queryKeys.corpus.all, 'signers-per-file', workspace] as const,
    metadataStatus: (workspace?: string) =>
      [...queryKeys.corpus.all, 'metadata-status', workspace] as const,
    metadataKeys: (workspace?: string) =>
      [...queryKeys.corpus.all, 'metadata-keys', workspace] as const,
    metadataValues: (key: string, workspace?: string) =>
      [...queryKeys.corpus.all, 'metadata-values', key, workspace] as const,
    tierRoles: (workspace?: string) =>
      [...queryKeys.corpus.all, 'tier-roles', workspace] as const,
    universalSearch: (query: string, workspace?: string, tierId?: string) =>
      [...queryKeys.corpus.all, 'universal-search', query, workspace, tierId] as const,
    groupComparison: (groupBy: string, metadataKey?: string, workspace?: string) =>
      [...queryKeys.corpus.all, 'group-comparison', groupBy, metadataKey, workspace] as const,
    groupTopGlosses: (groupBy: string, groupValue: string, metadataKey?: string, workspace?: string) =>
      [...queryKeys.corpus.all, 'group-top-glosses', groupBy, groupValue, metadataKey, workspace] as const,
    handComparison: (topN?: number, workspace?: string, leftTierIds?: string[], rightTierIds?: string[]) =>
      [...queryKeys.corpus.all, 'hand-comparison', topN, workspace, leftTierIds, rightTierIds] as const,
    availableTiers: (workspace?: string) =>
      [...queryKeys.corpus.all, 'available-tiers', workspace] as const,
    multiTierConcordance: (target: string, anchorTiers?: string[], displayTiers?: string[], windowMs?: number, workspace?: string) =>
      [...queryKeys.corpus.all, 'multi-tier-concordance', target, anchorTiers, displayTiers, windowMs, workspace] as const,
    nonmanualCooccurrence: (manualTiers?: string[], nmTiers?: string[], targetSign?: string, workspace?: string) =>
      [...queryKeys.corpus.all, 'nonmanual-cooccurrence', manualTiers, nmTiers, targetSign, workspace] as const,
    constructedAction: (caTiers?: string[], glossTiers?: string[], workspace?: string) =>
      [...queryKeys.corpus.all, 'constructed-action', caTiers, glossTiers, workspace] as const,
    clauseStructure: (clauseTiers?: string[], glossTiers?: string[], workspace?: string) =>
      [...queryKeys.corpus.all, 'clause-structure', clauseTiers, glossTiers, workspace] as const,
    semanticSimilarity: (topN?: number, minCount?: number, workspace?: string) =>
      [...queryKeys.corpus.all, 'semantic-similarity', topN, minCount, workspace] as const,
    crossTierCooccurrence: (rowTierIds?: string[], colTierIds?: string[], topNRows?: number, topNCols?: number, workspace?: string) =>
      [...queryKeys.corpus.all, 'cross-tier-cooccurrence', rowTierIds, colTierIds, topNRows, topNCols, workspace] as const,
  },

  // ============================================================================
  // Processing
  // ============================================================================
  processing: {
    all: ['processing'] as const,
    jobs: () => [...queryKeys.processing.all, 'jobs'] as const,
    status: (jobId: string) => [...queryKeys.processing.all, 'status', jobId] as const,
  },
} as const

// Type helper for query key values
export type QueryKeys = typeof queryKeys
