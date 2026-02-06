/**
 * Phonological Analysis Page
 *
 * Coming soon - will provide analysis of handshapes,
 * locations, movements, and phonological features.
 */

import { Hand } from 'lucide-react'
import { ComingSoon } from '@/components/ComingSoon'

export function PhonologyAnalysis() {
  return (
    <ComingSoon
      title="Phonological Analysis"
      description="Analyze handshapes, locations, movements, and other phonological parameters in sign language data."
      icon={Hand}
      features={[
        'Parameter inventory (handshape, location, movement, orientation)',
        'Frequency distributions for each parameter',
        'Minimal pair detection and analysis',
        'Phonological neighborhood analysis',
        'Export phonological feature tables',
      ]}
      availableAlternative={{
        label: 'Try Minimal Pairs Tool',
        href: '/analysis?tool=minimal-pairs',
      }}
    />
  )
}

export default PhonologyAnalysis
