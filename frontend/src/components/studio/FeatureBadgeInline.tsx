import { FileVideo, Activity, Hand } from 'lucide-react'
import { Tooltip } from '@/components/ui/Tooltip'
import { cn } from '@/lib/utils'

interface FeatureBadgeInlineProps {
  type: 'elan' | 'angles' | 'hamer'
  available: boolean
}

export function FeatureBadgeInline({ type, available }: FeatureBadgeInlineProps) {
  if (!available) return null
  const config = {
    elan: { icon: FileVideo, label: 'ELAN', color: 'text-emerald-500 bg-emerald-500/10' },
    angles: { icon: Activity, label: 'Angles', color: 'text-cyan-500 bg-cyan-500/10' },
    hamer: { icon: Hand, label: 'HaMeR', color: 'text-pink-500 bg-pink-500/10' },
  }[type]
  const Icon = config.icon
  return (
    <Tooltip content={config.label}>
      <span className={cn('inline-flex items-center gap-1 px-1.5 py-0.5 text-[10px] font-medium rounded-sm', config.color)}>
        <Icon className="w-3 h-3" />
        {config.label}
      </span>
    </Tooltip>
  )
}
