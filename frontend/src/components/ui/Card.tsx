import * as React from 'react'
import { cva, type VariantProps } from 'class-variance-authority'
import { cn } from '@/lib/utils'

const cardVariants = cva(
  'border bg-card text-card-foreground rounded-none',
  {
    variants: {
      variant: {
        default: 'border-border shadow-sm',
        technical: 'border-2 border-foreground/20 shadow-none',
        inset: 'border border-border bg-muted/30 shadow-inner',
        stat: 'border border-border bg-background',
      },
    },
    defaultVariants: {
      variant: 'default',
    },
  }
)

export interface CardProps
  extends React.HTMLAttributes<HTMLDivElement>,
    VariantProps<typeof cardVariants> {}

const Card = React.forwardRef<HTMLDivElement, CardProps>(
  ({ className, variant, ...props }, ref) => (
    <div
      ref={ref}
      className={cn(cardVariants({ variant, className }))}
      {...props}
    />
  )
)
Card.displayName = 'Card'

export interface CardHeaderProps extends React.HTMLAttributes<HTMLDivElement> {
  /** Add a border below the header */
  bordered?: boolean
  /** Use compact padding */
  compact?: boolean
}

const CardHeader = React.forwardRef<HTMLDivElement, CardHeaderProps>(
  ({ className, bordered, compact, ...props }, ref) => (
    <div
      ref={ref}
      className={cn(
        'flex flex-col space-y-1',
        compact ? 'p-3' : 'p-4',
        bordered && 'border-b border-border',
        className
      )}
      {...props}
    />
  )
)
CardHeader.displayName = 'CardHeader'

export interface CardTitleProps extends React.HTMLAttributes<HTMLHeadingElement> {
  /** Use monospace font for technical titles */
  mono?: boolean
}

const CardTitle = React.forwardRef<HTMLParagraphElement, CardTitleProps>(
  ({ className, mono, ...props }, ref) => (
    <h3
      ref={ref}
      className={cn(
        'text-lg font-semibold leading-none tracking-tight',
        mono && 'font-mono text-base',
        className
      )}
      {...props}
    />
  )
)
CardTitle.displayName = 'CardTitle'

const CardDescription = React.forwardRef<
  HTMLParagraphElement,
  React.HTMLAttributes<HTMLParagraphElement>
>(({ className, ...props }, ref) => (
  <p
    ref={ref}
    className={cn('text-sm text-muted-foreground', className)}
    {...props}
  />
))
CardDescription.displayName = 'CardDescription'

export interface CardContentProps extends React.HTMLAttributes<HTMLDivElement> {
  /** Use compact padding */
  compact?: boolean
  /** Remove all padding */
  noPadding?: boolean
}

const CardContent = React.forwardRef<HTMLDivElement, CardContentProps>(
  ({ className, compact, noPadding, ...props }, ref) => (
    <div
      ref={ref}
      className={cn(
        noPadding ? 'p-0' : compact ? 'p-3 pt-0' : 'p-4 pt-0',
        className
      )}
      {...props}
    />
  )
)
CardContent.displayName = 'CardContent'

export interface CardFooterProps extends React.HTMLAttributes<HTMLDivElement> {
  /** Add a border above the footer */
  bordered?: boolean
  /** Use compact padding */
  compact?: boolean
}

const CardFooter = React.forwardRef<HTMLDivElement, CardFooterProps>(
  ({ className, bordered, compact, ...props }, ref) => (
    <div
      ref={ref}
      className={cn(
        'flex items-center',
        compact ? 'p-3 pt-0' : 'p-4 pt-0',
        bordered && 'border-t border-border pt-3 mt-3',
        className
      )}
      {...props}
    />
  )
)
CardFooter.displayName = 'CardFooter'

/** Stat display card for showing metrics/values */
export interface CardStatProps extends React.HTMLAttributes<HTMLDivElement> {
  /** The label for the stat */
  label: string
  /** The value to display */
  value: React.ReactNode
  /** Optional description or change indicator */
  description?: React.ReactNode
  /** Use monospace font for value */
  mono?: boolean
}

const CardStat = React.forwardRef<HTMLDivElement, CardStatProps>(
  ({ className, label, value, description, mono, ...props }, ref) => (
    <Card ref={ref} variant="stat" className={cn('p-3', className)} {...props}>
      <p className="text-xs font-medium text-muted-foreground uppercase tracking-wider">
        {label}
      </p>
      <p className={cn(
        'text-2xl font-bold mt-1',
        mono && 'font-mono'
      )}>
        {value}
      </p>
      {description && (
        <p className="text-xs text-muted-foreground mt-1">{description}</p>
      )}
    </Card>
  )
)
CardStat.displayName = 'CardStat'

export {
  Card,
  CardHeader,
  CardFooter,
  CardTitle,
  CardDescription,
  CardContent,
  CardStat,
  cardVariants,
}
