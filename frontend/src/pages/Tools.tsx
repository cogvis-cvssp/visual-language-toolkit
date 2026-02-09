/**
 * Tools Hub Page
 *
 * Central hub for accessing specialized tools in the VLTK toolkit.
 * Organized by category for easy discovery.
 */

import {
  Scissors,
  FileCheck,
  Activity,
  Layers,
  Sparkles,
  BookOpen,
  FileSearch,
  Hash,
  Link2,
  Clock,
  GitCompare,
  ShieldCheck,
  Users,
  Eye,
  Hand,
} from 'lucide-react'
import { ToolCard } from '@/components/common/ToolCard'

// ToolCard imported from shared component (see components/common/ToolCard.tsx)

// ============================================================================
// Section Header
// ============================================================================

function SectionHeader({ title, description }: { title: string; description?: string }) {
  return (
    <div className="mb-4">
      <h2 className="text-lg font-semibold">{title}</h2>
      {description && (
        <p className="text-sm text-muted-foreground mt-1">{description}</p>
      )}
    </div>
  )
}

// ============================================================================
// Main Tools Hub Component
// ============================================================================

export function Tools() {
  return (
    <div className="container mx-auto py-8 px-4 max-w-7xl">
      {/* Header */}
      <div className="mb-8">
        <h1 className="text-3xl font-bold tracking-tight">Tools</h1>
        <p className="text-muted-foreground mt-2">
          Specialized tools for sign language data analysis and processing
        </p>
      </div>

      {/* Featured Tools */}
      <section className="mb-10">
        <SectionHeader
          title="Featured Tools"
          description="Powerful tools for processing and analysis"
        />
        <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-4">
          <ToolCard
            variant="detailed"
            icon={Scissors}
            title="Segmentation Tool"
            description="Compare ground truth annotations with AI predictions, evaluate quality, and export results to ELAN format."
            href="/annotate?mode=segment"
            status="available"
            color="text-pink-500"
            features={[
              'Dual timeline view (GT vs Predictions)',
              'F1 and IoU metrics calculation',
              'Export to ELAN format',
              'Interactive segment editing',
            ]}
          />
        </div>
      </section>

      {/* Analysis Tools */}
      <section className="mb-10">
        <SectionHeader
          title="Analysis Tools"
          description="Linguistic and statistical analysis of sign language data"
        />
        <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 xl:grid-cols-4 gap-4">
          <ToolCard
            variant="detailed"
            icon={BookOpen}
            title="Vocabulary Analysis"
            description="Sign frequency, Zipf's law, type-token ratio, and lexical diversity metrics."
            href="/analysis/vocabulary"
            color="text-blue-500"
            features={[
              'Frequency distributions',
              'Hapax legomena count',
              'TTR calculation',
            ]}
          />
          <ToolCard
            variant="detailed"
            icon={FileSearch}
            title="Concordance (KWIC)"
            description="Keyword-in-context search to find glosses in their surrounding context."
            href="/analysis/concordance"
            color="text-green-500"
            features={[
              'Configurable context window',
              'Jump to video',
              'Export results',
            ]}
          />
          <ToolCard
            variant="detailed"
            icon={Hash}
            title="N-gram Analysis"
            description="Discover frequent gloss sequences and recurring patterns."
            href="/analysis/ngrams"
            color="text-purple-500"
            features={[
              'Bigrams to 5-grams',
              'Frequency filtering',
              'Pattern visualization',
            ]}
          />
          <ToolCard
            variant="detailed"
            icon={Link2}
            title="Collocations"
            description="Analyze co-occurrence patterns and measure association strength."
            href="/analysis/cooccurrence"
            color="text-orange-500"
            features={[
              'PMI calculation',
              'Heatmap visualization',
              'Configurable window',
            ]}
          />
          <ToolCard
            variant="detailed"
            icon={Clock}
            title="Duration Analysis"
            description="Analyze sign timing patterns and duration distributions."
            href="/analysis?tool=duration"
            color="text-cyan-500"
            features={[
              'Per-gloss statistics',
              'Duration histograms',
              'Outlier detection',
            ]}
          />
          <ToolCard
            variant="detailed"
            icon={GitCompare}
            title="Minimal Pairs"
            description="Find phonologically similar signs that differ minimally."
            href="/analysis?tool=minimal-pairs"
            color="text-pink-500"
            features={[
              'Similarity threshold',
              'Difference type analysis',
              'Export pairs list',
            ]}
          />
          <ToolCard
            variant="detailed"
            icon={ShieldCheck}
            title="Quality Metrics"
            description="Assess annotation quality with coverage and consistency metrics."
            href="/analysis/quality"
            color="text-emerald-500"
            features={[
              'Coverage analysis',
              'Consistency checks',
              'Quality reports',
            ]}
          />
          <ToolCard
            variant="detailed"
            icon={Activity}
            title="Embeddings"
            description="Visualize sign representations in 2D/3D embedding space."
            href="/analysis/embeddings"
            status="beta"
            color="text-violet-500"
            features={[
              'PCA/t-SNE/UMAP projection',
              'Clustering support',
              'Interactive exploration',
            ]}
          />
          <ToolCard
            variant="detailed"
            icon={Layers}
            title="Cross-Dataset"
            description="Compare glosses across different sign language datasets."
            href="/analysis/cross-dataset"
            status="beta"
            color="text-indigo-500"
            features={[
              'Multi-dataset search',
              'Duration comparison',
              'Context patterns',
            ]}
          />
          <ToolCard
            variant="detailed"
            icon={Users}
            title="Inter-Rater Reliability"
            description="Calculate Cohen's Kappa and agreement metrics between annotators."
            href="/analysis/reliability"
            status="coming-soon"
            features={[
              'Kappa calculation',
              'Confusion matrix',
              'Agreement visualization',
            ]}
          />
          <ToolCard
            variant="detailed"
            icon={Eye}
            title="Non-Manual Signals"
            description="Analyze facial expressions, head movements, and other non-manual markers."
            href="/analysis/non-manual"
            status="coming-soon"
            features={[
              'NMS inventory',
              'Co-occurrence analysis',
              'Scope patterns',
            ]}
          />
          <ToolCard
            variant="detailed"
            icon={Hand}
            title="Phonology"
            description="Analyze handshapes, locations, movements, and phonological features."
            href="/analysis/phonology"
            status="coming-soon"
            features={[
              'Parameter distributions',
              'Minimal pair detection',
              'Neighborhood analysis',
            ]}
          />
        </div>
      </section>

      {/* Data Tools */}
      <section className="mb-10">
        <SectionHeader
          title="Data Tools"
          description="Tools for managing and validating annotation data"
        />
        <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-4">
          <ToolCard
            variant="detailed"
            icon={FileCheck}
            title="Annotation Validator"
            description="Validate ELAN annotations for consistency, detect gaps, overlaps, and missing tiers."
            href="/tools/validator"
            status="coming-soon"
            features={[
              'Gap and overlap detection',
              'Tier consistency checks',
              'Batch validation',
              'Error report generation',
            ]}
          />
          <ToolCard
            variant="detailed"
            icon={Activity}
            title="Pose Quality Checker"
            description="Analyze pose extraction quality, identify problem frames, and visualize confidence scores."
            href="/tools/quality"
            status="coming-soon"
            features={[
              'Per-frame confidence analysis',
              'Problem frame detection',
              'Quality heatmaps',
              'Batch processing',
            ]}
          />
          <ToolCard
            variant="detailed"
            icon={Layers}
            title="Tier Manager"
            description="Bulk operations on annotation tiers - rename, merge, split, and reorganize tiers across files."
            href="/tools/tiers"
            status="coming-soon"
            features={[
              'Bulk tier renaming',
              'Merge multiple tiers',
              'Extract tier subsets',
              'Cross-file operations',
            ]}
          />
          <ToolCard
            variant="detailed"
            icon={Sparkles}
            title="Feature Visualizer"
            description="Visualize extracted features including hand angles, body poses, and embedding spaces."
            href="/tools/visualizer"
            status="coming-soon"
            features={[
              '3D pose visualization',
              'Embedding space explorer',
              'Feature comparison',
              'Animation playback',
            ]}
          />
        </div>
      </section>

      {/* Info Section */}
      <div className="p-6 bg-muted/30 border">
        <h2 className="text-lg font-semibold mb-2">About Tools</h2>
        <p className="text-sm text-muted-foreground mb-4">
          These specialized tools provide focused interfaces for common tasks in sign language
          research. Each tool is designed to work with the unified data formats used throughout
          VLTK, ensuring seamless integration with datasets, extraction pipelines, and analysis
          modules.
        </p>
        <div className="flex flex-wrap gap-6 text-xs text-muted-foreground">
          <div className="flex items-center gap-2">
            <span className="w-2 h-2 bg-green-500 rounded-full" />
            Available
          </div>
          <div className="flex items-center gap-2">
            <span className="w-2 h-2 bg-amber-500 rounded-full" />
            Beta
          </div>
          <div className="flex items-center gap-2">
            <span className="w-2 h-2 bg-muted-foreground rounded-full" />
            Coming Soon
          </div>
        </div>
      </div>
    </div>
  )
}

export default Tools
