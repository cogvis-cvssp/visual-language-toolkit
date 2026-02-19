import { useState } from 'react'
import { HelpCircle, X, ExternalLink } from 'lucide-react'

interface HelpEntry {
  title: string
  what: string
  how: string
  refs: { label: string; url?: string }[]
}

const HELP: Record<string, HelpEntry> = {
  vocabulary: {
    title: 'Vocabulary Analysis',
    what: 'Counts every unique sign (type) and every occurrence (token) across the corpus. Shows the Type-Token Ratio (TTR), hapax legomena (signs appearing only once), and frequency distributions. The Zipf plot checks whether sign frequency follows a power-law distribution, as expected in natural language.',
    how: 'Queries all segments on gloss tiers, groups by normalised label, and counts occurrences. TTR = types / tokens. Hapax = count where frequency = 1. The Zipf plot is a log-log scatter of rank vs. frequency.',
    refs: [
      { label: 'Type-Token Ratio', url: 'https://en.wikipedia.org/wiki/Lexical_density' },
      { label: "Zipf's Law", url: 'https://en.wikipedia.org/wiki/Zipf%27s_law' },
      { label: 'Hapax legomena', url: 'https://en.wikipedia.org/wiki/Hapax_legomenon' },
    ],
  },
  concordance: {
    title: 'KWIC Concordance',
    what: 'Shows every occurrence of a target sign in context. Each line displays the surrounding signs (left context | TARGET | right context) so you can see collocational patterns and usage variation at a glance.',
    how: 'Finds all gloss-tier segments matching the target, then fetches N neighbouring signs on the same tier (ordered by start time). Context window is configurable from 1 to 10 signs.',
    refs: [
      { label: 'KWIC concordance', url: 'https://en.wikipedia.org/wiki/Key_Word_in_Context' },
      { label: 'Corpus linguistics methods', url: 'https://en.wikipedia.org/wiki/Corpus_linguistics' },
    ],
  },
  'multi-tier': {
    title: 'Multi-Tier Concordance',
    what: 'Displays concordance lines with annotations from multiple tiers aligned side-by-side. Useful for seeing how gloss, non-manual, and translation tiers overlap at a given point in the recording.',
    how: 'Queries segments across all selected tiers within a time window around each match, aligning them by temporal overlap.',
    refs: [
      { label: 'ELAN annotation tool', url: 'https://archive.mpi.nl/tla/elan' },
    ],
  },
  ngrams: {
    title: 'N-gram Analysis',
    what: 'Extracts consecutive sequences of 2-5 signs (bigrams, trigrams, etc.) and counts their frequency. Reveals common sign combinations, fixed phrases, and syntactic patterns.',
    how: 'Iterates through gloss-tier segments ordered by time, extracts sliding windows of N consecutive signs, and counts each unique sequence. Displayed sorted by frequency.',
    refs: [
      { label: 'N-gram', url: 'https://en.wikipedia.org/wiki/N-gram' },
      { label: 'Collocation', url: 'https://en.wikipedia.org/wiki/Collocation' },
    ],
  },
  cooccurrence: {
    title: 'Collocation / Co-occurrence',
    what: 'Shows which signs frequently appear near each other. The matrix view shows pairwise co-occurrence counts for the top signs. The network view visualises these as a force-directed graph. The cross-tier tab shows temporal overlap between two tier sets (e.g., manual signs with non-manual features).',
    how: 'For each sign, counts other signs appearing within a configurable context window (sequential neighbours). The matrix is symmetric for same-tier, asymmetric for cross-tier (temporal overlap). Network edges are weighted by co-occurrence count.',
    refs: [
      { label: 'Collocation analysis', url: 'https://en.wikipedia.org/wiki/Collocation' },
      { label: 'Distributional semantics', url: 'https://en.wikipedia.org/wiki/Distributional_semantics' },
    ],
  },
  richness: {
    title: 'Lexical Richness',
    what: "Measures vocabulary diversity using multiple complementary metrics. TTR is simple but length-sensitive. MATTR (Moving Average TTR) is length-independent by computing TTR over a sliding window. Yule's K, Simpson's D, and Honore's R provide further perspectives. A radar chart shows the normalised diversity profile, and per-signer breakdowns compare individual differences.",
    how: "TTR = V/N. MATTR = mean of TTR values over sliding windows of configurable size. Yule's K measures vocabulary consistency (lower = more diverse). Simpson's D = probability two random tokens are different types.",
    refs: [
      { label: 'MATTR', url: 'https://doi.org/10.1093/llc/fqq003' },
      { label: "Yule's K", url: 'https://en.wikipedia.org/wiki/Frequency_spectrum' },
      { label: "Simpson's Diversity Index", url: 'https://en.wikipedia.org/wiki/Diversity_index#Simpson_index' },
    ],
  },
  transitions: {
    title: 'Sign Transitions',
    what: 'Analyses what sign typically follows each sign. Shows a transition probability matrix, and computes Shannon entropy for each sign (high entropy = unpredictable next sign, low = always followed by the same sign). The predictability chart highlights the most and least constrained signs.',
    how: 'Builds bigram transition distributions from consecutive gloss-tier segments. Entropy H = -Sum(P(next) * log2(P(next))). Predictability = 1 - H/H_max.',
    refs: [
      { label: 'Shannon entropy', url: 'https://en.wikipedia.org/wiki/Entropy_(information_theory)' },
      { label: 'Bigram model', url: 'https://en.wikipedia.org/wiki/Bigram' },
    ],
  },
  fluency: {
    title: 'Temporal / Fluency Analysis',
    what: 'Measures signing rate (signs per minute), sign durations, and inter-sign pauses per file and per signer. The pause histogram reveals hesitation and planning patterns. The duration-vs-frequency scatter tests whether frequent signs are articulated more quickly.',
    how: 'Signs/minute = count / (time span in minutes). Pauses = gaps between consecutive sign end and next sign start. Statistics computed per file and per signer (ELAN PARTICIPANT attribute).',
    refs: [
      { label: 'Speech/sign rate', url: 'https://en.wikipedia.org/wiki/Speech_tempo' },
      { label: 'Hesitation and planning', url: 'https://en.wikipedia.org/wiki/Speech_disfluency' },
    ],
  },
  durations: {
    title: 'Duration Analysis',
    what: 'Shows per-sign timing statistics: mean, median, standard deviation, min, and max duration in milliseconds. Useful for identifying signs with unusually long or short productions, and for comparing citation-form vs. connected-signing durations.',
    how: 'For each unique gloss on gloss tiers, computes descriptive statistics from segment start/end times (end_ms - start_ms). Sorted by frequency.',
    refs: [
      { label: 'Articulatory timing', url: 'https://en.wikipedia.org/wiki/Articulation_(phonetics)' },
      { label: 'Phonological reduction', url: 'https://en.wikipedia.org/wiki/Phonological_reduction' },
    ],
  },
  nonmanual: {
    title: 'Non-Manual Feature Co-occurrence',
    what: 'Shows how often each manual sign co-occurs with non-manual annotations (eye gaze, mouth patterns, head movements). The NM rate indicates what percentage of a sign\'s occurrences are accompanied by a non-manual feature. Helps identify grammaticalised non-manuals.',
    how: 'For each sign on manual (gloss) tiers, finds temporally overlapping annotations on selected non-manual tiers. NM rate = occurrences with overlap / total occurrences.',
    refs: [
      { label: 'Non-manual markers in sign language', url: 'https://en.wikipedia.org/wiki/Non-manual_feature' },
      { label: 'Grammaticalisation', url: 'https://en.wikipedia.org/wiki/Grammaticalization' },
    ],
  },
  'constructed-action': {
    title: 'Constructed Action Analysis',
    what: "Compares vocabulary inside vs. outside Constructed Action (CA) spans. CA is when a signer enacts a character's actions or perspective. The distinctive signs table shows which signs appear disproportionately inside or outside CA, revealing enactment-specific vocabulary.",
    how: 'Finds all CA-tier spans, partitions gloss segments by temporal overlap: inside CA vs. outside. Computes frequency for each partition and calculates the frequency ratio to identify distinctive signs.',
    refs: [
      { label: 'Constructed action in sign language', url: 'https://doi.org/10.1353/sls.2002.0006' },
      { label: 'Role shift / enactment', url: 'https://en.wikipedia.org/wiki/Role_shift_(sign_language)' },
    ],
  },
  clauses: {
    title: 'Clause Structure',
    what: 'Groups signs by their enclosing clause annotation. For each clause type shows: count, average duration, average signs per clause, and the most frequent signs within it. Useful for studying argument structure and clause-level syntax.',
    how: 'Groups clause-tier segments by label, then finds overlapping gloss-tier segments within each clause span. Computes duration, sign count, and vocabulary per clause type.',
    refs: [
      { label: 'Clause structure', url: 'https://en.wikipedia.org/wiki/Clause' },
      { label: 'Sign language syntax', url: 'https://en.wikipedia.org/wiki/Sign_language#Syntax' },
    ],
  },
  semantics: {
    title: 'Semantic Similarity',
    what: 'Groups signs by meaning using two methods: (1) WordNet lookup finds synonyms and shared hypernym categories for English gloss labels; (2) distributional similarity uses co-occurrence context vectors for signs without WordNet entries. Shows semantic clusters and a similarity pairs table.',
    how: 'Maps gloss labels to WordNet synsets, identifies synonym/hypernym/co-hyponym relations, and clusters by shared hypernym. For unmatched glosses, builds context vectors from co-occurrence and computes cosine similarity. Wu-Palmer similarity is capped at 60 comparisons per gloss for performance.',
    refs: [
      { label: 'WordNet', url: 'https://en.wikipedia.org/wiki/WordNet' },
      { label: 'Wu-Palmer similarity', url: 'https://doi.org/10.3115/981732.981751' },
      { label: 'Distributional semantics', url: 'https://en.wikipedia.org/wiki/Distributional_semantics' },
    ],
  },
  signers: {
    title: 'Signer / Group Comparison',
    what: 'Compares linguistic metrics across signers or metadata groups. Shows tokens, vocabulary size, TTR, average sign duration, and file count per group. Expand a row to see the top glosses for that group. Useful for studying individual variation and sociolinguistic patterns.',
    how: 'Partitions the corpus by ELAN PARTICIPANT attribute (or a metadata field) and computes per-group statistics. TTR and vocabulary are computed from gloss-tier segments within each partition.',
    refs: [
      { label: 'Sociolinguistic variation', url: 'https://en.wikipedia.org/wiki/Sociolinguistics' },
      { label: 'Individual differences in signing', url: 'https://en.wikipedia.org/wiki/Variation_(linguistics)' },
    ],
  },
  handedness: {
    title: 'Handedness Analysis',
    what: 'Compares vocabulary between left-hand and right-hand tiers. Shows signs unique to each hand, signs shared by both, and simultaneous two-handed productions. Useful for studying phonological symmetry and dominance patterns.',
    how: 'Identifies left/right-hand tiers by role assignment or name pattern, computes per-hand vocabulary, then finds the intersection (shared) and differences (hand-specific) between the two sets.',
    refs: [
      { label: 'Dominance in sign phonology', url: 'https://en.wikipedia.org/wiki/Phonology#Sign_language_phonology' },
    ],
  },
  'cross-workspace': {
    title: 'Cross-Workspace Comparison',
    what: 'Searches for a sign across multiple workspaces (e.g., dictionary vs. natural corpus). Compares KWIC concordance lines, sign durations, and context patterns side by side. The parallel view shows aligned hits from up to 3 workspaces.',
    how: 'Queries each workspace\'s corpus database independently for the target gloss, then aggregates results. Duration statistics and context patterns are computed per-workspace for comparison.',
    refs: [
      { label: 'Register variation', url: 'https://en.wikipedia.org/wiki/Register_(sociolinguistics)' },
      { label: 'Corpus comparison methods', url: 'https://en.wikipedia.org/wiki/Corpus_linguistics#Methods' },
    ],
  },
  'minimal-pairs': {
    title: 'Minimal Pairs',
    what: 'Finds pairs of glosses with similar orthographic form (e.g., HAND / BAND). Useful for spotting potential annotation inconsistencies, near-synonyms, or phonologically related forms. Note: this uses string similarity, not true phonological features.',
    how: 'Compares all gloss pairs using SequenceMatcher ratio (Levenshtein-like). Pairs above the similarity threshold are returned. This is form-based (spelling), not phonological.',
    refs: [
      { label: 'Minimal pairs', url: 'https://en.wikipedia.org/wiki/Minimal_pair' },
      { label: 'Edit distance', url: 'https://en.wikipedia.org/wiki/Levenshtein_distance' },
    ],
  },
}

export function AnalysisHelp({ tool }: { tool: string }) {
  const [open, setOpen] = useState(false)
  const entry = HELP[tool]
  if (!entry) return null

  return (
    <>
      <button
        onClick={() => setOpen(true)}
        className="inline-flex items-center justify-center w-6 h-6 rounded-full text-muted-foreground hover:text-foreground hover:bg-accent transition-colors"
        title="About this tool"
        aria-label={`Help for ${entry.title}`}
      >
        <HelpCircle className="w-4 h-4" />
      </button>

      {open && (
        <div className="fixed inset-0 z-[100] flex items-center justify-center p-4">
          <div className="absolute inset-0 bg-black/50" onClick={() => setOpen(false)} />
          <div className="relative bg-popover border border-border rounded-xl shadow-2xl max-w-lg w-full max-h-[80vh] overflow-y-auto">
            <div className="sticky top-0 bg-popover border-b border-border px-5 py-4 flex items-center justify-between">
              <h2 className="text-lg font-semibold text-foreground">{entry.title}</h2>
              <button
                onClick={() => setOpen(false)}
                className="text-muted-foreground hover:text-foreground transition-colors"
              >
                <X className="w-5 h-5" />
              </button>
            </div>
            <div className="px-5 py-4 space-y-4">
              <div>
                <h3 className="text-xs font-medium text-muted-foreground uppercase tracking-wider mb-1.5">What it shows</h3>
                <p className="text-sm text-foreground leading-relaxed">{entry.what}</p>
              </div>
              <div>
                <h3 className="text-xs font-medium text-muted-foreground uppercase tracking-wider mb-1.5">How it works</h3>
                <p className="text-sm text-foreground leading-relaxed">{entry.how}</p>
              </div>
              <div>
                <h3 className="text-xs font-medium text-muted-foreground uppercase tracking-wider mb-1.5">References</h3>
                <ul className="space-y-1">
                  {entry.refs.map((ref) => (
                    <li key={ref.label} className="text-sm">
                      {ref.url ? (
                        <a
                          href={ref.url}
                          target="_blank"
                          rel="noopener noreferrer"
                          className="text-primary hover:underline inline-flex items-center gap-1"
                        >
                          {ref.label}
                          <ExternalLink className="w-3 h-3" />
                        </a>
                      ) : (
                        <span className="text-foreground">{ref.label}</span>
                      )}
                    </li>
                  ))}
                </ul>
              </div>
            </div>
          </div>
        </div>
      )}
    </>
  )
}

export default AnalysisHelp
