/**
 * Tools Hub Page
 *
 * Central hub for accessing specialized tools in the VLTK toolkit.
 * Organized by category for easy discovery.
 */

import { useNavigate } from 'react-router-dom'
import {
  Scissors,
  ArrowRight,
  FileCheck,
  Activity,
  Layers,
  Sparkles,
  Construction,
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
  type LucideIcon,
} from 'lucide-react'
import { Card, CardContent, CardHeader, CardTitle, CardDescription } from '@/components/ui/Card'
import { Button } from '@/components/ui/Button'
import { cn } from '@/lib/utils'

// ============================================================================
// Tool Card Component
// ============================================================================

interface ToolCardProps {
  icon: LucideIcon
  title: string
  description: string
  href: string
  status?: 'available' | 'coming-soon' | 'beta'
  features?: string[]
  color?: string
}

function ToolCard({ icon: Icon, title, description, href, status = 'available', features, color = 'text-primary' }: ToolCardProps) {
  const navigate = useNavigate()
  const isAvailable = status === 'available' || status === 'beta'

  return (
    <Card
      className={cn(
        'group transition-all rounded-none',
        isAvailable && 'cursor-pointer hover:shadow-lg hover:border-primary/50',
        !isAvailable && 'opacity-60 cursor-not-allowed'
      )}
      onClick={() => isAvailable && navigate(href)}
    >
      <CardHeader className="pb-3">
        <div className="flex items-start justify-between">
          <div className={cn(
            'p-3 transition-colors',
            isAvailable ? 'bg-primary/10 group-hover:bg-primary/20' : 'bg-muted'
          )}>
            <Icon className={cn(
              'w-6 h-6',
              isAvailable ? color : 'text-muted-foreground'
            )} />
          </div>
          {status === 'beta' && (
            <span className="text-[10px] font-medium bg-amber-500/20 text-amber-500 px-2 py-0.5">
              BETA
            </span>
          )}
          {status === 'coming-soon' && (
            <span className="text-[10px] font-medium bg-muted text-muted-foreground px-2 py-0.5 flex items-center gap-1">
              <Construction className="w-3 h-3" />
              Coming Soon
            </span>
          )}
        </div>
        <CardTitle className="text-base mt-3">{title}</CardTitle>
        <CardDescription className="text-sm">{description}</CardDescription>
      </CardHeader>
      <CardContent className="pt-0">
        {features && features.length > 0 && (
          <ul className="space-y-1.5 mb-4">
            {features.map((feature, index) => (
              <li key={index} className="text-xs text-muted-foreground flex items-center gap-2">
                <span className="w-1 h-1 bg-primary rounded-full flex-shrink-0" />
                {feature}
              </li>
            ))}
          </ul>
        )}
        {isAvailable && (
          <Button variant="ghost" size="sm" className="w-full rounded-none group-hover:bg-primary group-hover:text-primary-foreground">
            Open Tool
            <ArrowRight className="w-4 h-4 ml-2 transition-transform group-hover:translate-x-1" />
          </Button>
        )}
      </CardContent>
    </Card>
  )
}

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
            icon={Scissors}
            title="Segmentation Tool"
            description="Compare ground truth annotations with AI predictions, evaluate quality, and export results to ELAN format."
            href="/segmenter"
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
            <span className="w-2 h-2 bg-gray-500 rounded-full" />
            Coming Soon
          </div>
        </div>
      </div>
    </div>
  )
}

export default Tools
