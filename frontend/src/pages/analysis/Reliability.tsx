/**
 * Inter-Rater Reliability Analysis Page
 *
 * Coming soon - will provide tools to calculate Cohen's Kappa
 * and other agreement metrics between annotators.
 */

import { Users } from 'lucide-react'
import { ComingSoon } from '@/components/ComingSoon'

export function ReliabilityAnalysis() {
  return (
    <ComingSoon
      title="Inter-Rater Reliability"
      description="Calculate Cohen's Kappa and agreement metrics between multiple annotators."
      icon={Users}
      features={[
        'Upload annotations from multiple annotators',
        'Pairwise kappa calculation',
        'Per-tier reliability breakdown',
        'Boundary agreement visualization',
        'Confusion matrix heatmap',
        'Export reliability reports',
      ]}
      availableAlternative={{
        label: 'Try Quality Metrics',
        href: '/analysis/quality',
      }}
    />
  )
}

export default ReliabilityAnalysis
