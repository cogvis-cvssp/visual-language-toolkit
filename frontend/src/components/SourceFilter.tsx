import { cn } from '@/lib/utils'

type SourceValue = 'all' | 'human' | 'model'

interface SourceFilterProps {
  value: SourceValue
  onChange: (value: SourceValue) => void
  className?: string
}

const OPTIONS: { label: string; value: SourceValue }[] = [
  { label: 'All', value: 'all' },
  { label: 'Human', value: 'human' },
  { label: 'AI', value: 'model' },
]

export default function SourceFilter({ value, onChange, className }: SourceFilterProps) {
  return (
    <div className={cn('inline-flex items-center rounded-md border border-border p-0.5 text-xs', className)}>
      {OPTIONS.map((opt) => (
        <button
          key={opt.value}
          onClick={() => onChange(opt.value)}
          className={cn(
            'px-2.5 py-1 rounded-sm transition-colors font-medium',
            value === opt.value
              ? 'bg-primary text-primary-foreground'
              : 'text-muted-foreground hover:text-foreground'
          )}
        >
          {opt.label}
        </button>
      ))}
    </div>
  )
}
