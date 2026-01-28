import { useQuery, useMutation } from '@tanstack/react-query'
import * as api from '@/api'

// Types (re-exported from api for convenience)
export type {
  ConcordanceEntry,
  ConcordanceResponse,
  NgramEntry,
  NgramsResponse,
  CooccurrenceEntry,
  CooccurrenceResponse,
  DurationStats,
  DurationAnalysisResponse,
  MinimalPair,
  MinimalPairsResponse,
  GlossExample,
  GlossExamplesResponse,
} from '@/api'

export interface VocabularyResponse {
  total_tokens: number
  vocabulary_size: number
  frequencies: Record<string, number>
  hapax_legomena: number
  type_token_ratio: number
}

// Hooks

// Concordance hooks
export function useConcordance(
  dataset: string | null,
  gloss: string,
  contextWindow: number = 5
) {
  return useQuery({
    queryKey: ['concordance', dataset, gloss, contextWindow],
    queryFn: () => api.buildConcordance(dataset!, gloss, contextWindow),
    enabled: !!dataset && !!gloss && gloss.length > 0,
  })
}

export function useConcordanceMutation() {
  return useMutation({
    mutationFn: ({
      dataset,
      gloss,
      contextWindow,
    }: {
      dataset: string
      gloss: string
      contextWindow?: number
    }) => api.buildConcordance(dataset, gloss, contextWindow ?? 5),
  })
}

// N-gram hooks
export function useNgrams(
  dataset: string | null,
  n: number = 2,
  minFrequency: number = 2
) {
  return useQuery({
    queryKey: ['ngrams', dataset, n, minFrequency],
    queryFn: () => api.extractNgrams(dataset!, n, minFrequency),
    enabled: !!dataset,
  })
}

export function useNgramsMutation() {
  return useMutation({
    mutationFn: ({
      dataset,
      n,
      minFrequency,
    }: {
      dataset: string
      n?: number
      minFrequency?: number
    }) => api.extractNgrams(dataset, n ?? 2, minFrequency ?? 2),
  })
}

// Co-occurrence hooks (for analyzing collocates of a specific target gloss)
export function useCooccurrence(
  dataset: string | null,
  gloss: string,
  windowSize: number = 3,
  minFrequency: number = 2
) {
  return useQuery({
    queryKey: ['cooccurrence', dataset, gloss, windowSize, minFrequency],
    queryFn: () => api.getCooccurrence(dataset!, gloss, windowSize, minFrequency),
    enabled: !!dataset && !!gloss && gloss.length > 0,
  })
}

export function useCooccurrenceMutation() {
  return useMutation({
    mutationFn: ({
      dataset,
      gloss,
      windowSize,
      minFrequency,
    }: {
      dataset: string
      gloss: string
      windowSize?: number
      minFrequency?: number
    }) => api.getCooccurrence(dataset, gloss, windowSize ?? 3, minFrequency ?? 2),
  })
}

// Co-occurrence matrix hooks (for visualizing all top gloss pairs)
export function useCooccurrenceMatrix(
  dataset: string | null,
  topN: number = 30,
  windowSize: number = 2
) {
  return useQuery({
    queryKey: ['cooccurrence-matrix', dataset, topN, windowSize],
    queryFn: () => api.getCooccurrenceMatrix(dataset!, topN, windowSize),
    enabled: !!dataset,
  })
}

// Duration analysis hooks
export function useDurationAnalysis(dataset: string | null) {
  return useQuery({
    queryKey: ['duration-analysis', dataset],
    queryFn: () => api.getDurationAnalysis(dataset!),
    enabled: !!dataset,
  })
}

export function useDurationAnalysisMutation() {
  return useMutation({
    mutationFn: (dataset: string) => api.getDurationAnalysis(dataset),
  })
}

// Minimal pairs hooks
export function useMinimalPairs(
  dataset: string | null,
  similarityThreshold: number = 0.7,
  maxPairs: number = 50
) {
  return useQuery({
    queryKey: ['minimal-pairs', dataset, similarityThreshold, maxPairs],
    queryFn: () => api.findMinimalPairs(dataset!, similarityThreshold, maxPairs),
    enabled: !!dataset,
  })
}

export function useMinimalPairsMutation() {
  return useMutation({
    mutationFn: ({
      dataset,
      similarityThreshold,
      maxPairs,
    }: {
      dataset: string
      similarityThreshold?: number
      maxPairs?: number
    }) => api.findMinimalPairs(dataset, similarityThreshold ?? 0.7, maxPairs ?? 50),
  })
}

// Gloss examples hooks
export function useGlossExamples(
  dataset: string | null,
  gloss: string | null,
  limit: number = 20
) {
  return useQuery({
    queryKey: ['gloss-examples', dataset, gloss, limit],
    queryFn: () => api.getGlossExamples(dataset!, gloss!, limit),
    enabled: !!dataset && !!gloss,
  })
}

export function useGlossExamplesMutation() {
  return useMutation({
    mutationFn: ({
      dataset,
      gloss,
      limit,
    }: {
      dataset: string
      gloss: string
      limit?: number
    }) => api.getGlossExamples(dataset, gloss, limit ?? 20),
  })
}

// Vocabulary analysis hook (uses existing dataset vocabulary API)
export function useVocabularyAnalysis(dataset: string | null, limit: number = 500) {
  return useQuery({
    queryKey: ['vocabulary-analysis', dataset, limit],
    queryFn: () => api.getDatasetVocabulary(dataset!, limit),
    enabled: !!dataset,
  })
}
