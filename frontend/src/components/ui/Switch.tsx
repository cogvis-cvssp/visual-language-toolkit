/**
 * Switch Component
 *
 * Built on Radix UI Switch primitive with project design tokens.
 * Replaces inline toggle implementations across the app.
 * Uses sharp aesthetic (rounded-sm thumb, no border-radius on track).
 */

import * as React from 'react'
import * as SwitchPrimitives from '@radix-ui/react-switch'
import { cn } from '@/lib/utils'

export interface SwitchProps
  extends React.ComponentPropsWithoutRef<typeof SwitchPrimitives.Root> {
  /** Optional label displayed to the left of the switch */
  label?: string
  /** Optional description text below the label */
  description?: string
}

const rootClassName = cn(
  'peer inline-flex h-5 w-10 shrink-0 cursor-pointer items-center',
  'transition-colors focus-visible:outline-none focus-visible:ring-2',
  'focus-visible:ring-ring focus-visible:ring-offset-2',
  'focus-visible:ring-offset-background disabled:cursor-not-allowed',
  'disabled:opacity-50 data-[state=checked]:bg-primary data-[state=unchecked]:bg-muted',
)

const thumbClassName = cn(
  'pointer-events-none block h-4 w-4 bg-background rounded-sm',
  'shadow-sm transition-transform',
  'data-[state=checked]:translate-x-5 data-[state=unchecked]:translate-x-0.5',
)

const Switch = React.forwardRef<
  React.ElementRef<typeof SwitchPrimitives.Root>,
  SwitchProps
>(({ className, label, description, ...props }, ref) => {
  const id = React.useId()

  const switchElement = (
    <SwitchPrimitives.Root
      id={label ? id : undefined}
      className={cn(rootClassName, className)}
      {...props}
      ref={ref}
    >
      <SwitchPrimitives.Thumb className={thumbClassName} />
    </SwitchPrimitives.Root>
  )

  if (!label) return switchElement

  return (
    <div className="flex items-center justify-between py-3 border-b border-border/50 last:border-0">
      <label htmlFor={id} className="cursor-pointer">
        <p className="font-mono text-xs">{label}</p>
        {description && (
          <p className="text-[10px] text-muted-foreground">{description}</p>
        )}
      </label>
      {switchElement}
    </div>
  )
})
Switch.displayName = 'Switch'

export { Switch }
