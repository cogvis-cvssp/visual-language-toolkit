import { useQuery, useMutation } from '@tanstack/react-query'
import { queryKeys } from '@/api/queryKeys'
import * as api from '@/api'
import type { FilterParams } from '@/api'

// ============================================================================
// Dashboard hooks
// ============================================================================

export function useDashboardStats(workspace?: string, source?: string) {
  return useQuery({
    queryKey: [...queryKeys.corpus.dashboard(workspace), source ?? ''],
    queryFn: () => api.getDashboardStats(workspace, source),
    staleTime: 300_000,
  })
}

export function useFrequencyDistribution(limit = 500, workspace?: string, source?: string) {
  return useQuery({
    queryKey: [...queryKeys.corpus.frequencyDistribution(limit, workspace), source ?? ''],
    queryFn: () => api.getFrequencyDistribution(limit, workspace, source),
    staleTime: 300_000,
  })
}

export function useDurationHistogram(bins = 30, maxMs = 3000, workspace?: string, source?: string) {
  return useQuery({
    queryKey: [...queryKeys.corpus.durationHistogram(bins, maxMs, workspace), source ?? ''],
    queryFn: () => api.getDurationHistogram(bins, maxMs, workspace, source),
    staleTime: 300_000,
  })
}

// ============================================================================
// Lexical richness hooks
// ============================================================================

export function useLexicalRichness(mattrWindow = 50, workspace?: string, filters?: FilterParams) {
  const fKey = filters ? JSON.stringify(filters) : ''
  return useQuery({
    queryKey: [...queryKeys.corpus.lexicalRichness(mattrWindow, workspace), fKey],
    queryFn: () => api.getLexicalRichness(mattrWindow, workspace, filters),
    staleTime: 300_000,
  })
}

export function usePerSignerRichness(mattrWindow = 50, workspace?: string, filters?: FilterParams) {
  const fKey = filters ? JSON.stringify(filters) : ''
  return useQuery({
    queryKey: [...queryKeys.corpus.perSignerRichness(mattrWindow, workspace), fKey],
    queryFn: () => api.getPerSignerRichness(mattrWindow, workspace, filters),
    staleTime: 300_000,
  })
}

// ============================================================================
// Transition hooks
// ============================================================================

export function useSignTransitions(topN = 30, workspace?: string, filters?: FilterParams) {
  const fKey = filters ? JSON.stringify(filters) : ''
  return useQuery({
    queryKey: [...queryKeys.corpus.transitions(topN, workspace), fKey],
    queryFn: () => api.getSignTransitions(topN, workspace, filters),
    staleTime: 300_000,
  })
}

// ============================================================================
// Fluency hooks
// ============================================================================

export function useFluencyStats(workspace?: string, filters?: FilterParams) {
  const fKey = filters ? JSON.stringify(filters) : ''
  return useQuery({
    queryKey: [...queryKeys.corpus.fluency(workspace), fKey],
    queryFn: () => api.getFluencyStats(workspace, filters),
    staleTime: 300_000,
  })
}

export function usePerSignerFluency(workspace?: string, filters?: FilterParams) {
  const fKey = filters ? JSON.stringify(filters) : ''
  return useQuery({
    queryKey: [...queryKeys.corpus.perSignerFluency(workspace), fKey],
    queryFn: () => api.getPerSignerFluency(workspace, filters),
    staleTime: 300_000,
  })
}

// ============================================================================
// Existing hooks
// ============================================================================

// Corpus-backed vocabulary hook
export function useCorpusVocabulary(workspace?: string, filters?: FilterParams) {
  const fKey = filters ? JSON.stringify(filters) : ''
  return useQuery({
    queryKey: [...queryKeys.corpus.vocabulary(undefined, workspace), fKey],
    queryFn: () => api.getCorpusVocabulary(workspace, filters),
    staleTime: 300_000,
  })
}

// Corpus-backed concordance (query hook)
export function useCorpusConcordanceQuery(
  target: string,
  contextWindow = 5,
  workspace?: string,
  filters?: FilterParams
) {
  const fKey = filters ? JSON.stringify(filters) : ''
  return useQuery({
    queryKey: [...queryKeys.corpus.concordance(target, contextWindow, workspace), fKey],
    queryFn: () => api.getCorpusConcordance(target, contextWindow, workspace, 0, filters),
    enabled: !!target && target.length > 0,
    staleTime: 300_000,
  })
}

// Corpus-backed concordance (mutation for on-demand)
export function useCorpusConcordanceMutation() {
  return useMutation({
    mutationFn: ({
      target,
      contextWindow,
      workspace,
      filters,
    }: {
      target: string
      contextWindow?: number
      workspace?: string
      filters?: FilterParams
    }) => api.getCorpusConcordance(target, contextWindow ?? 5, workspace, 0, filters),
  })
}

// Corpus-backed n-grams
export function useCorpusNgramsQuery(n = 2, limit = 50, workspace?: string, filters?: FilterParams) {
  const fKey = filters ? JSON.stringify(filters) : ''
  return useQuery({
    queryKey: [...queryKeys.corpus.ngrams(n, limit, workspace), fKey],
    queryFn: () => api.getCorpusNgrams(n, limit, workspace, filters),
    staleTime: 300_000,
  })
}

export function useCorpusNgramsMutation() {
  return useMutation({
    mutationFn: ({
      n,
      limit,
      workspace,
      filters,
    }: {
      n?: number
      limit?: number
      workspace?: string
      filters?: FilterParams
    }) => api.getCorpusNgrams(n ?? 2, limit ?? 50, workspace, filters),
  })
}

// Corpus-backed co-occurrence search
export function useCorpusCooccurrenceSearch(
  target: string,
  window = 3,
  limit = 50,
  workspace?: string,
  filters?: FilterParams
) {
  const fKey = filters ? JSON.stringify(filters) : ''
  return useQuery({
    queryKey: [...queryKeys.corpus.cooccurrence(target, window, limit, workspace), fKey],
    queryFn: () => api.getCorpusCooccurrence(target, window, limit, workspace, filters),
    enabled: !!target && target.length > 0,
    staleTime: 300_000,
  })
}

// Corpus-backed co-occurrence matrix
export function useCorpusCooccurrenceMatrix(
  topN = 30,
  window = 2,
  workspace?: string,
  filters?: FilterParams
) {
  const fKey = filters ? JSON.stringify(filters) : ''
  return useQuery({
    queryKey: [...queryKeys.corpus.cooccurrenceMatrix(topN, window, workspace), fKey],
    queryFn: () => api.getCorpusCooccurrenceMatrix(topN, window, workspace, filters),
    staleTime: 300_000,
  })
}

// Corpus-backed duration analysis
export function useCorpusDurationAnalysis(
  limit = 50,
  minCount = 5,
  workspace?: string,
  filters?: FilterParams
) {
  const fKey = filters ? JSON.stringify(filters) : ''
  return useQuery({
    queryKey: [...queryKeys.corpus.durationAnalysis(limit, minCount, workspace), fKey],
    queryFn: () => api.getCorpusDurationAnalysis(limit, minCount, workspace, filters),
    staleTime: 300_000,
  })
}

// Corpus-backed minimal pairs
export function useCorpusMinimalPairs(
  threshold = 0.7,
  maxPairs = 50,
  workspace?: string,
  source?: string
) {
  return useQuery({
    queryKey: [...queryKeys.corpus.minimalPairs(threshold, maxPairs, workspace), source ?? ''],
    queryFn: () => api.getCorpusMinimalPairs(threshold, maxPairs, workspace, source),
    staleTime: 300_000,
  })
}

// ============================================================================
// Cross-tier analysis hooks
// ============================================================================

export function useAvailableTiers(workspace?: string) {
  return useQuery({
    queryKey: queryKeys.corpus.availableTiers(workspace),
    queryFn: () => api.getAvailableTiers(workspace),
    staleTime: 300_000,
  })
}

export function useMultiTierConcordance(
  target: string,
  anchorTierIds?: string[],
  displayTierIds?: string[],
  contextWindowMs = 2000,
  limit = 200,
  workspace?: string,
  filters?: FilterParams
) {
  const fKey = filters ? JSON.stringify(filters) : ''
  return useQuery({
    queryKey: [...queryKeys.corpus.multiTierConcordance(target, anchorTierIds, displayTierIds, contextWindowMs, workspace), fKey],
    queryFn: () => api.getMultiTierConcordance(target, anchorTierIds, displayTierIds, contextWindowMs, limit, workspace, filters),
    enabled: !!target && target.length > 0,
    staleTime: 300_000,
  })
}

export function useNonManualCooccurrence(
  manualTierIds?: string[],
  nonmanualTierIds?: string[],
  targetSign?: string,
  minCount = 5,
  topN = 100,
  workspace?: string,
  filters?: FilterParams
) {
  const fKey = filters ? JSON.stringify(filters) : ''
  return useQuery({
    queryKey: [...queryKeys.corpus.nonmanualCooccurrence(manualTierIds, nonmanualTierIds, targetSign, workspace), fKey],
    queryFn: () => api.getNonManualCooccurrence(manualTierIds, nonmanualTierIds, targetSign, minCount, topN, workspace, filters),
    staleTime: 300_000,
  })
}

export function useConstructedAction(
  caTierIds?: string[],
  glossTierIds?: string[],
  topN = 50,
  workspace?: string,
  filters?: FilterParams
) {
  const fKey = filters ? JSON.stringify(filters) : ''
  return useQuery({
    queryKey: [...queryKeys.corpus.constructedAction(caTierIds, glossTierIds, workspace), fKey],
    queryFn: () => api.getConstructedAction(caTierIds, glossTierIds, topN, workspace, filters),
    staleTime: 300_000,
  })
}

export function useClauseStructure(
  clauseTierIds?: string[],
  glossTierIds?: string[],
  topN = 50,
  workspace?: string,
  filters?: FilterParams
) {
  const fKey = filters ? JSON.stringify(filters) : ''
  return useQuery({
    queryKey: [...queryKeys.corpus.clauseStructure(clauseTierIds, glossTierIds, workspace), fKey],
    queryFn: () => api.getClauseStructure(clauseTierIds, glossTierIds, topN, workspace, filters),
    staleTime: 300_000,
  })
}

export function useSemanticSimilarity(
  topN = 200,
  minCount = 5,
  workspace?: string,
  filters?: FilterParams
) {
  const fKey = filters ? JSON.stringify(filters) : ''
  return useQuery({
    queryKey: [...queryKeys.corpus.semanticSimilarity(topN, minCount, workspace), fKey],
    queryFn: () => api.getSemanticSimilarity(topN, minCount, workspace, filters),
    staleTime: 300_000,
  })
}

export function useCrossTierCooccurrence(
  rowTierIds: string[],
  colTierIds: string[],
  topNRows = 30,
  topNCols = 30,
  minOverlapMs = 0,
  workspace?: string,
  filters?: FilterParams
) {
  const fKey = filters ? JSON.stringify(filters) : ''
  return useQuery({
    queryKey: [...queryKeys.corpus.crossTierCooccurrence(rowTierIds, colTierIds, topNRows, topNCols, workspace), fKey],
    queryFn: () => api.getCrossTierCooccurrence(rowTierIds, colTierIds, topNRows, topNCols, minOverlapMs, workspace, filters),
    enabled: rowTierIds.length > 0 && colTierIds.length > 0,
    staleTime: 300_000,
  })
}
