/**
 * Non-Manual Signal Analysis Page
 *
 * Coming soon - will provide analysis of facial expressions,
 * head movements, and other non-manual markers.
 */

import { Eye } from 'lucide-react'
import { ComingSoon } from '@/components/ComingSoon'

export function NonManualAnalysis() {
  return (
    <ComingSoon
      title="Non-Manual Signal Analysis"
      description="Analyze facial expressions, head movements, and other non-manual markers in sign language data."
      icon={Eye}
      features={[
        'NMS inventory by category (facial, head, body, gaze)',
        'Co-occurrence analysis with manual signs',
        'Scope pattern analysis',
        'Timing analysis relative to sign onset',
        'Grammatical pattern detection',
      ]}
      availableAlternative={{
        label: 'Try Vocabulary Analysis',
        href: '/analysis/vocabulary',
      }}
    />
  )
}

export default NonManualAnalysis
