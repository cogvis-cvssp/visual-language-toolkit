/**
 * Shared ToolCard Component
 *
 * Used on both the Dashboard (compact mode) and Tools hub (detailed mode).
 * Supports badges, feature lists, status indicators, and configurable layout.
 *
 * Layout variants:
 * - "compact" (default): icon + title + description, suitable for grid of 6 columns
 * - "detailed": icon + title + description + feature list + action button, for 3-col grids
 */

import { memo } from 'react'
import { useNavigate } from 'react-router-dom'
import { ArrowRight, Construction, type LucideIcon } from 'lucide-react'
import { Card, CardContent, CardHeader, CardTitle, CardDescription } from '@/components/ui/Card'
import { Button } from '@/components/ui/Button'
import { cn } from '@/lib/utils'

export interface ToolCardProps {
  icon: LucideIcon
  title: string
  description: string
  href: string
  status?: 'available' | 'beta' | 'coming-soon' | 'soon'
  /** Optional badge text/number shown in compact mode */
  badge?: string | number
  /** Feature bullet points shown in detailed mode */
  features?: string[]
  /** Icon color class (e.g. "text-pink-500") */
  color?: string
  /** Layout variant: "compact" for Dashboard grids, "detailed" for Tools hub */
  variant?: 'compact' | 'detailed'
}

export const ToolCard = memo(function ToolCard({
  icon: Icon,
  title,
  description,
  href,
  status = 'available',
  badge,
  features,
  color = 'text-primary',
  variant = 'compact',
}: ToolCardProps) {
  const navigate = useNavigate()
  const isAvailable = status === 'available' || status === 'beta'
  const isComingSoon = status === 'coming-soon' || status === 'soon'

  if (variant === 'detailed') {
    return (
      <Card
        className={cn(
          'group transition-all rounded-none',
          isAvailable && 'cursor-pointer hover:shadow-lg hover:border-primary/50',
          isComingSoon && 'opacity-60 cursor-not-allowed'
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
            {isComingSoon && (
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

  // Compact variant (default) -- used on Dashboard
  return (
    <Card
      className={cn(
        'group transition-all rounded-none',
        isAvailable && 'cursor-pointer hover:border-primary/50',
        isComingSoon && 'opacity-60 cursor-not-allowed'
      )}
      onClick={() => isAvailable && navigate(href)}
    >
      <CardContent className="p-4">
        <div className="flex items-start justify-between mb-3">
          <div className={cn(
            'p-2.5 transition-colors',
            isAvailable ? 'bg-primary/10 group-hover:bg-primary/20' : 'bg-muted'
          )}>
            <Icon className={cn(
              'w-5 h-5',
              isAvailable ? color : 'text-muted-foreground'
            )} />
          </div>
          <div className="flex items-center gap-2">
            {badge !== undefined && (
              <span className="px-1.5 py-0.5 text-[10px] font-mono bg-blue-500/20 text-blue-400 border border-blue-500/30">
                {badge}
              </span>
            )}
            {status === 'beta' && (
              <span className="text-[10px] font-medium bg-amber-500/20 text-amber-500 px-2 py-0.5">
                BETA
              </span>
            )}
            {isComingSoon && (
              <span className="text-[10px] font-medium bg-muted text-muted-foreground px-2 py-0.5">
                SOON
              </span>
            )}
          </div>
        </div>
        <h3 className="font-semibold text-sm mb-1">{title}</h3>
        <p className="text-xs text-muted-foreground line-clamp-2">{description}</p>
      </CardContent>
    </Card>
  )
})

