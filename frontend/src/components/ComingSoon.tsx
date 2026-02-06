/**
 * Coming Soon Component
 *
 * A placeholder component for features that are not yet available.
 * Shows a friendly message with optional icon and alternative suggestions.
 */

import { Link } from 'react-router-dom'
import { Construction, type LucideIcon } from 'lucide-react'

interface ComingSoonProps {
  title: string
  description: string
  icon?: LucideIcon
  availableAlternative?: { label: string; href: string }
  features?: string[]
}

export function ComingSoon({
  title,
  description,
  icon: Icon,
  availableAlternative,
  features,
}: ComingSoonProps) {
  return (
    <div className="h-full flex items-center justify-center p-8">
      <div className="text-center max-w-md">
        {Icon && (
          <div className="mx-auto mb-6 p-4 bg-muted/50 w-fit">
            <Icon className="w-16 h-16 text-muted-foreground/30" />
          </div>
        )}
        <h2 className="text-2xl font-semibold mb-2">{title}</h2>
        <p className="text-muted-foreground mb-4">{description}</p>
        <span className="inline-flex items-center gap-2 px-3 py-1 bg-amber-500/10 text-amber-600 text-sm font-medium mb-6">
          <Construction className="w-4 h-4" />
          Coming Soon
        </span>

        {features && features.length > 0 && (
          <div className="mb-6 text-left bg-muted/30 p-4">
            <p className="text-sm font-medium mb-2">Planned features:</p>
            <ul className="space-y-1.5">
              {features.map((feature, index) => (
                <li
                  key={index}
                  className="text-sm text-muted-foreground flex items-center gap-2"
                >
                  <span className="w-1.5 h-1.5 bg-amber-500 rounded-full flex-shrink-0" />
                  {feature}
                </li>
              ))}
            </ul>
          </div>
        )}

        {availableAlternative && (
          <div className="mt-4">
            <p className="text-sm text-muted-foreground mb-2">
              Try this instead:
            </p>
            <Link
              to={availableAlternative.href}
              className="inline-flex items-center justify-center h-9 px-3 py-1.5 text-sm font-medium border border-input bg-background hover:bg-accent hover:text-accent-foreground"
            >
              {availableAlternative.label}
            </Link>
          </div>
        )}
      </div>
    </div>
  )
}

export default ComingSoon
