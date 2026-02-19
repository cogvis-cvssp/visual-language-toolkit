// Video and file types
export interface VideoInfo {
  path: string
  name: string
  size_mb: number
  duration_sec?: number
  fps?: number
  width?: number
  height?: number
  num_frames?: number
}

export interface VideoDiscoveryResponse {
  root_path: string
  videos: VideoInfo[]
  total_count: number
  total_size_mb: number
}

// Segment types
export interface Segment {
  start: number
  end: number
  label?: string
  confidence?: number
  tier: string
}

export interface SegmentsResponse {
  metadata?: Record<string, unknown>
  tiers: string[]
  segments: Segment[]
  count: number
}

// Metrics types — canonical definition, camelCase to match JS conventions.
// The backend returns snake_case; API layers must transform before returning this type.
export interface SegmentationMetrics {
  boundaryPrecision: number
  boundaryRecall: number
  boundaryF1: number
  meanIou: number
}

// Corpus types
export interface CorpusStatus {
  file_count: number
  segment_count: number
  last_updated: string | null
}

export interface CorpusSummary {
  total_files: number
  total_segments: number
  vocabulary_size: number
  signer_count: number
  total_tiers: number
}

export interface GlossFrequency {
  gloss: string
  frequency: number
}

export interface GlossOccurrence {
  label: string
  start_ms: number
  end_ms: number
  duration_ms: number
  annotation_id: string
  confidence: number | null
  source: string
  tier: string
  participant: string
  file_path: string
  file_name: string
  file_stem?: string
}

export interface GlossDurationStats {
  count: number
  mean_ms: number
  std_ms: number
  min_ms: number
  max_ms: number
  median_ms: number
}

export interface SignerDurationStats {
  participant: string
  count: number
  mean_ms: number
  min_ms: number
  max_ms: number
}

export interface ConcordanceResult {
  left: string[]
  target: string
  right: string[]
  start_ms: number
  end_ms: number
  tier: string
  file_path: string
  file_name: string
}

export interface NgramResult {
  ngram: string[]
  frequency: number
}

export interface CooccurrenceResult {
  label: string
  count: number
}

// Corpus vocabulary stats
export interface CorpusVocabularyResponse {
  vocabulary_size: number
  total_tokens: number
  frequencies: Record<string, number>
}

// Corpus co-occurrence matrix
export interface CorpusCooccurrenceMatrixResponse {
  glosses: string[]
  matrix: number[][]
  frequencies: Record<string, number>
}

// Corpus duration analysis
export interface CorpusDurationStatsItem {
  gloss: string
  count: number
  mean_ms: number
  std_ms: number
  min_ms: number
  max_ms: number
  median_ms: number
}

export interface CorpusDurationAnalysisResponse {
  items: CorpusDurationStatsItem[]
  total_glosses: number
}

// Corpus minimal pairs
export interface CorpusMinimalPairItem {
  gloss1: string
  gloss2: string
  similarity: number
}

export interface CorpusMinimalPairsResponse {
  vocabulary_size: number
  total_pairs: number
  similarity_threshold: number
  pairs: CorpusMinimalPairItem[]
}

// Workspace gloss comparison
export interface WorkspaceGlossComparison {
  workspace: string
  db_path: string
  count: number
  mean_ms: number
  std_ms: number
  min_ms: number
  max_ms: number
  median_ms: number
}

// Dashboard types
export interface SignerTokenCount {
  signer: string
  tokens: number
}

export interface DashboardStats {
  total_files: number
  total_segments: number
  vocabulary_size: number
  signer_count: number
  unique_tier_names: number
  total_tokens: number
  hapax_count: number
  dis_legomena_count: number
  avg_signs_per_file: number
  avg_duration_ms: number
  median_duration_ms: number
  total_duration_sec: number
  ttr: number
  top_signers: SignerTokenCount[]
}

export interface FrequencyDistributionItem {
  rank: number
  gloss: string
  frequency: number
}

export interface DurationHistogramBin {
  bin_start: number
  bin_end: number
  count: number
}

// Lexical richness types
export interface LexicalRichness {
  total_tokens: number
  vocabulary_size: number
  ttr: number
  hapax_count: number
  hapax_pct: number
  dis_legomena_count: number
  dis_legomena_pct: number
  yules_k: number
  simpsons_d: number
  brunets_w: number
  honores_r: number
  mattr: number
  mattr_window: number
}

export interface SignerRichnessItem {
  participant: string
  total_tokens: number
  vocabulary_size: number
  ttr: number
  hapax_count: number
  mattr: number
  yules_k: number
}

// Transition types
export interface SignEntropyItem {
  sign: string
  entropy: number
  predictability: number
}

export interface TransitionsResponse {
  signs: string[]
  matrix: number[][]
  entropy_scores: SignEntropyItem[]
  frequencies: Record<string, number>
}

// Fluency types
export interface FileFluencyStats {
  file_name: string
  file_stem: string
  sign_count: number
  span_sec: number
  signs_per_min: number
  avg_sign_duration_ms: number
  pause_count: number
  avg_pause_ms: number
  median_pause_ms: number
}

export interface DurationFrequencyItem {
  gloss: string
  frequency: number
  mean_duration_ms: number
}

export interface FluencyResponse {
  file_stats: FileFluencyStats[]
  pause_histogram: DurationHistogramBin[]
  duration_vs_frequency: DurationFrequencyItem[]
  global_avg_pause_ms: number
  global_median_pause_ms: number
}

export interface SignerFluencyItem {
  participant: string
  sign_count: number
  signs_per_min: number
  avg_sign_duration_ms: number
  avg_pause_ms: number
}

// Universal search types
export interface SearchResultFile {
  file_id: number
  path: string
  name: string
  stem: string
  segment_count: number
  signers: string[]
}

export interface SearchResultGloss {
  gloss: string
  count: number
  file_count: number
  sample_file_path: string | null
  sample_file_name: string | null
}

export interface SearchResultSigner {
  participant: string
  file_count: number
  segment_count: number
}

export interface SearchResultMetadata {
  key: string
  value: string
  file_count: number
  source: string
}

export interface UniversalSearchResponse {
  query: string
  files: SearchResultFile[]
  glosses: SearchResultGloss[]
  signers: SearchResultSigner[]
  metadata: SearchResultMetadata[]
}

// Available tier (for cross-tier tools)
export interface AvailableTier {
  tier_id: string
  linguistic_type: string | null
  segment_count: number
  file_count: number
  suggested_category: string
}

// Multi-tier concordance
export interface OverlappingAnnotation {
  tier: string
  label: string
  start_ms: number
  end_ms: number
  overlap_pct: number
}

export interface MultiTierHit {
  anchor_label: string
  anchor_tier: string
  start_ms: number
  end_ms: number
  file_name: string
  file_path: string
  participant: string
  overlapping: OverlappingAnnotation[]
}

export interface MultiTierConcordanceResponse {
  target: string
  hits: MultiTierHit[]
  total_hits: number
}

// Non-manual co-occurrence
export interface NonManualForm {
  tier_label: string
  count: number
}

export interface SignNonManualStats {
  sign: string
  total_count: number
  with_nonmanual: number
  nonmanual_rate: number
  forms: NonManualForm[]
}

export interface NonManualCooccurrenceResponse {
  signs: SignNonManualStats[]
  total_signs_analyzed: number
  overall_nm_rate: number
}

// Constructed action
export interface SignFrequencyItem {
  sign: string
  freq: number
}

export interface CAVocabSummary {
  total_tokens: number
  vocabulary_size: number
  top_signs: SignFrequencyItem[]
  avg_sign_duration_ms: number
}

export interface DistinctiveSign {
  sign: string
  inside_freq: number
  outside_freq: number
  ratio: number
  direction: string
}

export interface ConstructedActionResponse {
  ca_spans: number
  files_with_ca: number
  total_ca_duration_ms: number
  inside: CAVocabSummary
  outside: CAVocabSummary
  distinctive_signs: DistinctiveSign[]
}

// Clause structure
export interface ClauseTypeStats {
  type: string
  tier: string
  count: number
  avg_duration_ms: number
  avg_signs_per_clause: number
  vocabulary_size: number
  top_signs: SignFrequencyItem[]
}

export interface ClauseStructureResponse {
  clause_types: ClauseTypeStats[]
  total_clauses: number
  avg_signs_per_clause: number
}

// Semantic similarity
export interface SemanticCluster {
  category: string
  glosses: string[]
  synset_name: string
}

export interface SimilarPair {
  gloss1: string
  gloss2: string
  similarity: number
  relation_type: string
}

export interface SemanticSimilarityResponse {
  clusters: SemanticCluster[]
  pairs: SimilarPair[]
  wordnet_matched: number
  unmatched: number
}

// Cross-tier co-occurrence
export interface CrossTierCooccurrenceResponse {
  row_labels: string[]
  col_labels: string[]
  matrix: number[][]
  row_frequencies: Record<string, number>
  col_frequencies: Record<string, number>
  total_overlaps: number
  row_tier_ids: string[]
  col_tier_ids: string[]
}

// Processing types
export interface ProcessingJob {
  job_id: string
  status: string
  created_at: string
  total_videos: number
  processed_videos: number
  type: string
  model: string
}
