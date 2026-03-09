import { useQuery, useMutation, useQueryClient } from '@tanstack/react-query'
import { queryKeys } from '@/api/queryKeys'
import * as api from '@/api'

export function useCorpusStatus(workspace?: string) {
  return useQuery({
    queryKey: queryKeys.corpus.status(workspace),
    queryFn: () => api.getCorpusStatus(workspace),
    staleTime: 300_000,
  })
}

export function useCorpusSummary(workspace?: string) {
  return useQuery({
    queryKey: queryKeys.corpus.summary(workspace),
    queryFn: () => api.getCorpusSummary(workspace),
    staleTime: 300_000,
  })
}

export function useCorpusGlosses(topN = 100, workspace?: string) {
  return useQuery({
    queryKey: queryKeys.corpus.glosses(topN, workspace),
    queryFn: () => api.getCorpusGlosses(topN, workspace),
    staleTime: 300_000,
  })
}

export function useGlossOccurrences(gloss: string, signerId?: string, workspace?: string, tierId?: string) {
  return useQuery({
    queryKey: queryKeys.corpus.glossOccurrences(gloss, signerId, workspace, tierId),
    queryFn: () => api.getGlossOccurrences(gloss, signerId, workspace, tierId),
    enabled: !!gloss,
  })
}

export function useGlossStats(gloss: string, signerId?: string, workspace?: string, tierId?: string) {
  return useQuery({
    queryKey: queryKeys.corpus.glossStats(gloss, signerId, workspace, tierId),
    queryFn: () => api.getGlossStats(gloss, signerId, workspace, tierId),
    enabled: !!gloss,
  })
}

export function useGlossSignerComparison(gloss: string, workspace?: string, tierId?: string) {
  return useQuery({
    queryKey: queryKeys.corpus.glossSignerComparison(gloss, workspace, tierId),
    queryFn: () => api.getGlossSignerComparison(gloss, workspace, tierId),
    enabled: !!gloss,
  })
}

export function useCorpusSearch() {
  return useMutation({
    mutationFn: ({ query, limit, workspace }: { query: string; limit?: number; workspace?: string }) =>
      api.searchCorpus(query, limit, workspace),
  })
}

export function useCorpusConcordance() {
  return useMutation({
    mutationFn: ({ target, contextWindow, workspace }: { target: string; contextWindow?: number; workspace?: string }) =>
      api.getCorpusConcordance(target, contextWindow, workspace),
  })
}

export function useCorpusNgrams() {
  return useMutation({
    mutationFn: ({ n, limit, workspace }: { n?: number; limit?: number; workspace?: string }) =>
      api.getCorpusNgrams(n, limit, workspace),
  })
}

export function useCorpusCooccurrence() {
  return useMutation({
    mutationFn: ({ target, window, limit, workspace }: { target: string; window?: number; limit?: number; workspace?: string }) =>
      api.getCorpusCooccurrence(target, window, limit, workspace),
  })
}

export function useCompareWorkspaces() {
  return useMutation({
    mutationFn: ({ gloss, workspaceNames }: { gloss: string; workspaceNames: string[] }) =>
      api.compareWorkspaces(gloss, workspaceNames),
  })
}

export function useRebuildCorpus() {
  const queryClient = useQueryClient()
  return useMutation({
    mutationFn: api.rebuildCorpus,
    onSuccess: () => {
      queryClient.invalidateQueries({ queryKey: queryKeys.corpus.all })
    },
  })
}

export function useIngestionStatus() {
  const queryClient = useQueryClient()
  return useQuery({
    queryKey: ['ingestion-status'],
    queryFn: async () => {
      const status = await api.getIngestionStatus()
      // When ingestion finishes, refresh corpus data
      if (!status.running && status.completed > 0) {
        queryClient.invalidateQueries({ queryKey: queryKeys.corpus.all })
      }
      return status
    },
    refetchInterval: (query) => {
      return query.state.data?.running ? 2000 : false
    },
    staleTime: 1000,
  })
}

export function usePathExtractionPreview(segmentIndex: number | null, workspace?: string) {
  return useQuery({
    queryKey: queryKeys.corpus.pathExtractionPreview(segmentIndex ?? 0, workspace),
    queryFn: () => api.previewPathExtraction(segmentIndex!, workspace),
    enabled: segmentIndex !== null,
    staleTime: 300_000,
  })
}

export function useSignersPerFile(workspace?: string) {
  return useQuery({
    queryKey: queryKeys.corpus.signersPerFile(workspace),
    queryFn: () => api.getSignersPerFile(workspace),
    staleTime: 300_000,
  })
}

export function useApplyPathExtraction() {
  const queryClient = useQueryClient()
  return useMutation({
    mutationFn: ({ request, workspace }: { request: api.PathExtractionApplyRequest; workspace?: string }) =>
      api.applyPathExtraction(request, workspace),
    onSuccess: () => {
      queryClient.invalidateQueries({ queryKey: queryKeys.corpus.all })
    },
  })
}

// ============================================================================
// Metadata hooks
// ============================================================================

export function useMetadataStatus(workspace?: string) {
  return useQuery({
    queryKey: queryKeys.corpus.metadataStatus(workspace),
    queryFn: () => api.getMetadataStatus(workspace),
    staleTime: 300_000,
  })
}

export function useMetadataKeys(workspace?: string) {
  return useQuery({
    queryKey: queryKeys.corpus.metadataKeys(workspace),
    queryFn: () => api.listMetadataKeys(workspace),
    staleTime: 300_000,
  })
}

export function useMetadataValues(key: string | undefined, workspace?: string) {
  return useQuery({
    queryKey: queryKeys.corpus.metadataValues(key ?? '', workspace),
    queryFn: () => api.getMetadataValues(key!, workspace),
    enabled: !!key,
    staleTime: 300_000,
  })
}

// ============================================================================
// Tier role hooks
// ============================================================================

export function useTierRoles(workspace?: string) {
  return useQuery({
    queryKey: queryKeys.corpus.tierRoles(workspace),
    queryFn: () => api.getTierRoles(workspace),
    staleTime: 300_000,
  })
}

export function useSetTierRoles() {
  const queryClient = useQueryClient()
  return useMutation({
    mutationFn: ({ assignments, workspace }: { assignments: Record<string, string>; workspace?: string }) =>
      api.setTierRoles(assignments, workspace),
    onSuccess: () => {
      queryClient.invalidateQueries({ queryKey: queryKeys.corpus.all })
    },
  })
}

export function useDeleteTierRole() {
  const queryClient = useQueryClient()
  return useMutation({
    mutationFn: ({ pattern, workspace }: { pattern: string; workspace?: string }) =>
      api.deleteTierRole(pattern, workspace),
    onSuccess: () => {
      queryClient.invalidateQueries({ queryKey: queryKeys.corpus.all })
    },
  })
}

export function useDeleteAllTierRoles() {
  const queryClient = useQueryClient()
  return useMutation({
    mutationFn: ({ workspace }: { workspace?: string }) =>
      api.deleteAllTierRoles(workspace),
    onSuccess: () => {
      queryClient.invalidateQueries({ queryKey: queryKeys.corpus.all })
    },
  })
}

export function useAutoDetectTierRoles() {
  return useMutation({
    mutationFn: ({ workspace }: { workspace?: string }) =>
      api.autoDetectTierRoles(workspace),
  })
}

// ============================================================================
// Group comparison
// ============================================================================

export function useGroupComparison(
  groupBy: string,
  metadataKey?: string,
  workspace?: string,
  source?: string
) {
  return useQuery({
    queryKey: [...queryKeys.corpus.groupComparison(groupBy, metadataKey, workspace), source ?? ''],
    queryFn: () => api.getGroupComparison(groupBy, metadataKey, workspace, source),
    enabled: groupBy === 'participant' || !!metadataKey,
    staleTime: 300_000,
  })
}

export function useGroupTopGlosses(
  groupBy: string,
  groupValue: string,
  metadataKey?: string,
  workspace?: string,
  source?: string
) {
  return useQuery({
    queryKey: [...queryKeys.corpus.groupTopGlosses(groupBy, groupValue, metadataKey, workspace), source ?? ''],
    queryFn: () => api.getGroupTopGlosses(groupBy, groupValue, metadataKey, 30, workspace, source),
    enabled: !!groupValue,
    staleTime: 300_000,
  })
}

export function useHandComparison(topN?: number, workspace?: string, leftTierIds?: string[], rightTierIds?: string[]) {
  return useQuery({
    queryKey: queryKeys.corpus.handComparison(topN, workspace, leftTierIds, rightTierIds),
    queryFn: () => api.getHandComparison(topN, workspace, leftTierIds, rightTierIds),
    staleTime: 300_000,
  })
}

// ============================================================================
// Universal search
// ============================================================================

export function useUniversalSearch(query: string, workspace?: string, limit = 50, tierId?: string) {
  return useQuery({
    queryKey: queryKeys.corpus.universalSearch(query, workspace, tierId),
    queryFn: () => api.universalSearch(query, limit, workspace, tierId),
    enabled: query.trim().length >= 2,
    staleTime: 300_000,
    placeholderData: (prev) => prev,
  })
}

// ============================================================================
// Substring extraction hooks
// ============================================================================

export function useSubstringExtractionPreview() {
  return useMutation({
    mutationFn: ({
      segmentIndex,
      definitions,
      workspace,
    }: {
      segmentIndex: number
      definitions: api.SubstringFieldDef[]
      workspace?: string
    }) => api.previewSubstringExtraction(segmentIndex, definitions, workspace),
  })
}

export function useApplySubstringExtraction() {
  const queryClient = useQueryClient()
  return useMutation({
    mutationFn: ({
      segmentIndex,
      definitions,
      setParticipantKey,
      workspace,
    }: {
      segmentIndex: number
      definitions: api.SubstringFieldDef[]
      setParticipantKey?: string
      workspace?: string
    }) => api.applySubstringExtraction(segmentIndex, definitions, setParticipantKey, workspace),
    onSuccess: () => {
      queryClient.invalidateQueries({ queryKey: queryKeys.corpus.all })
    },
  })
}

export function useApplySegmentField() {
  const queryClient = useQueryClient()
  return useMutation({
    mutationFn: ({
      segmentIndex,
      fieldName,
      setParticipantKey,
      workspace,
    }: {
      segmentIndex: number
      fieldName: string
      setParticipantKey?: boolean
      workspace?: string
    }) => api.applySegmentAsMetadata(segmentIndex, fieldName, setParticipantKey, workspace),
    onSuccess: () => {
      queryClient.invalidateQueries({ queryKey: queryKeys.corpus.all })
    },
  })
}

// ============================================================================
// Delimiter extraction hooks
// ============================================================================

export function useDelimiterExtractionPreview() {
  return useMutation({
    mutationFn: ({
      segmentIndex,
      delimiter,
      assignments,
      workspace,
    }: {
      segmentIndex: number
      delimiter: string
      assignments: api.DelimiterFieldAssignment[]
      workspace?: string
    }) => api.previewDelimiterExtraction(segmentIndex, delimiter, assignments, workspace),
  })
}

export function useApplyDelimiterExtraction() {
  const queryClient = useQueryClient()
  return useMutation({
    mutationFn: ({
      segmentIndex,
      delimiter,
      assignments,
      setParticipantKey,
      workspace,
    }: {
      segmentIndex: number
      delimiter: string
      assignments: api.DelimiterFieldAssignment[]
      setParticipantKey?: string
      workspace?: string
    }) => api.applyDelimiterExtraction(segmentIndex, delimiter, assignments, setParticipantKey, workspace),
    onSuccess: () => {
      queryClient.invalidateQueries({ queryKey: queryKeys.corpus.all })
    },
  })
}
