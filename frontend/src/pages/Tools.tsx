/**
 * Tools Hub Page
 *
 * Central hub for accessing specialized tools in the VLTK toolkit.
 * Currently includes:
 * - Segmentation Tool: Compare GT vs predictions, evaluate, export to ELAN
 *
 * Future tools may include:
 * - Pose Quality Checker
 * - Annotation Validator
 * - Batch Processing Tool
 */

import React from 'react'
import { useNavigate } from 'react-router-dom'
import {
  Scissors,
  ArrowRight,
  FileCheck,
  Activity,
  Layers,
  Sparkles,
  Construction,
} from 'lucide-react'
import { Card, CardContent, CardHeader, CardTitle, CardDescription } from '@/components/ui/Card'
import { Button } from '@/components/ui/Button'
import { cn } from '@/lib/utils'

// ============================================================================
// Tool Card Component
// ============================================================================

interface ToolCardProps {
  icon: React.ElementType
  title: string
  description: string
  href: string
  status?: 'available' | 'coming-soon' | 'beta'
  features?: string[]
}

function ToolCard({ icon: Icon, title, description, href, status = 'available', features }: ToolCardProps) {
  const navigate = useNavigate()
  const isAvailable = status === 'available' || status === 'beta'

  return (
    <Card
      className={cn(
        'group cursor-pointer transition-all hover:shadow-lg hover:border-primary/50',
        !isAvailable && 'opacity-60 cursor-not-allowed'
      )}
      onClick={() => isAvailable && navigate(href)}
    >
      <CardHeader>
        <div className="flex items-start justify-between">
          <div className={cn(
            'p-3 rounded-lg transition-colors',
            isAvailable ? 'bg-primary/10 group-hover:bg-primary/20' : 'bg-muted'
          )}>
            <Icon className={cn(
              'w-6 h-6',
              isAvailable ? 'text-primary' : 'text-muted-foreground'
            )} />
          </div>
          {status === 'beta' && (
            <span className="text-[10px] font-medium bg-amber-500/20 text-amber-500 px-2 py-0.5 rounded-full">
              BETA
            </span>
          )}
          {status === 'coming-soon' && (
            <span className="text-[10px] font-medium bg-muted text-muted-foreground px-2 py-0.5 rounded-full flex items-center gap-1">
              <Construction className="w-3 h-3" />
              Coming Soon
            </span>
          )}
        </div>
        <CardTitle className="text-lg mt-4">{title}</CardTitle>
        <CardDescription>{description}</CardDescription>
      </CardHeader>
      <CardContent>
        {features && features.length > 0 && (
          <ul className="space-y-1 mb-4">
            {features.map((feature, index) => (
              <li key={index} className="text-xs text-muted-foreground flex items-center gap-2">
                <span className="w-1 h-1 bg-primary rounded-full" />
                {feature}
              </li>
            ))}
          </ul>
        )}
        {isAvailable && (
          <Button variant="ghost" size="sm" className="w-full group-hover:bg-primary group-hover:text-primary-foreground">
            Open Tool
            <ArrowRight className="w-4 h-4 ml-2 transition-transform group-hover:translate-x-1" />
          </Button>
        )}
      </CardContent>
    </Card>
  )
}

// ============================================================================
// Main Tools Hub Component
// ============================================================================

export function Tools() {
  return (
    <div className="container mx-auto py-8 px-4 max-w-6xl">
      {/* Header */}
      <div className="mb-8">
        <h1 className="text-3xl font-bold tracking-tight">Tools</h1>
        <p className="text-muted-foreground mt-2">
          Specialized tools for sign language data analysis and processing
        </p>
      </div>

      {/* Tools Grid */}
      <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-6">
        {/* Segmentation Tool */}
        <ToolCard
          icon={Scissors}
          title="Segmentation Tool"
          description="Compare ground truth annotations with AI predictions, evaluate quality, and export results to ELAN format."
          href="/segmenter"
          status="available"
          features={[
            'Dual timeline view (GT vs Predictions)',
            'F1 and IoU metrics calculation',
            'Export to ELAN format',
            'Interactive segment editing',
          ]}
        />

        {/* Annotation Validator - Coming Soon */}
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

        {/* Pose Quality Checker - Coming Soon */}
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

        {/* Tier Manager - Coming Soon */}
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

        {/* Feature Visualizer - Coming Soon */}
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

      {/* Info Section */}
      <div className="mt-12 p-6 bg-muted/30 rounded-lg border">
        <h2 className="text-lg font-semibold mb-2">About Tools</h2>
        <p className="text-sm text-muted-foreground">
          These specialized tools provide focused interfaces for common tasks in sign language
          research. Each tool is designed to work with the unified data formats used throughout
          VLTK, ensuring seamless integration with datasets, extraction pipelines, and analysis
          modules.
        </p>
        <div className="mt-4 flex gap-4 text-xs text-muted-foreground">
          <div className="flex items-center gap-1">
            <span className="w-2 h-2 bg-green-500 rounded-full" />
            Available
          </div>
          <div className="flex items-center gap-1">
            <span className="w-2 h-2 bg-amber-500 rounded-full" />
            Beta
          </div>
          <div className="flex items-center gap-1">
            <span className="w-2 h-2 bg-gray-500 rounded-full" />
            Coming Soon
          </div>
        </div>
      </div>
    </div>
  )
}

export default Tools
