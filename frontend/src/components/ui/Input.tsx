import * as React from 'react'
import { cva, type VariantProps } from 'class-variance-authority'
import { cn } from '@/lib/utils'

const inputVariants = cva(
  'flex w-full border border-input bg-background text-sm ring-offset-background file:border-0 file:bg-transparent file:text-sm file:font-medium placeholder:text-muted-foreground focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-ring disabled:cursor-not-allowed disabled:opacity-50 rounded-none',
  {
    variants: {
      variant: {
        default: 'border-input',
        technical: 'border-2 border-foreground/20 focus-visible:border-foreground/40',
        monospace: 'font-mono text-xs border-input bg-muted/30',
      },
      inputSize: {
        compact: 'h-7 px-2 text-xs',
        sm: 'h-8 px-2 text-xs',
        default: 'h-9 px-3 py-1.5',
        lg: 'h-10 px-4',
      },
    },
    defaultVariants: {
      variant: 'default',
      inputSize: 'default',
    },
  }
)

export interface InputProps
  extends Omit<React.InputHTMLAttributes<HTMLInputElement>, 'size'>,
    VariantProps<typeof inputVariants> {
  /** Use monospace font (shorthand for variant="monospace") */
  mono?: boolean
}

const Input = React.forwardRef<HTMLInputElement, InputProps>(
  ({ className, type, variant, inputSize, mono, ...props }, ref) => {
    return (
      <input
        type={type}
        className={cn(
          inputVariants({
            variant: mono ? 'monospace' : variant,
            inputSize,
            className,
          })
        )}
        ref={ref}
        {...props}
      />
    )
  }
)
Input.displayName = 'Input'

/** Input with an inline label for compact forms */
export interface InputWithLabelProps extends InputProps {
  /** The label text */
  label: string
  /** Label position */
  labelPosition?: 'left' | 'top'
  /** Label width (only for left position) */
  labelWidth?: string
}

const InputWithLabel = React.forwardRef<HTMLInputElement, InputWithLabelProps>(
  ({ className, label, labelPosition = 'left', labelWidth = 'w-20', ...props }, ref) => {
    if (labelPosition === 'top') {
      return (
        <div className={cn('flex flex-col gap-1', className)}>
          <label className="text-xs font-medium text-muted-foreground uppercase tracking-wider">
            {label}
          </label>
          <Input ref={ref} {...props} />
        </div>
      )
    }

    return (
      <div className={cn('flex items-center gap-2', className)}>
        <label className={cn(
          'text-xs font-medium text-muted-foreground uppercase tracking-wider shrink-0',
          labelWidth
        )}>
          {label}
        </label>
        <Input ref={ref} className="flex-1" {...props} />
      </div>
    )
  }
)
InputWithLabel.displayName = 'InputWithLabel'

/** Group of inputs with a shared border */
export interface InputGroupProps extends React.HTMLAttributes<HTMLDivElement> {
  /** Stack direction */
  direction?: 'horizontal' | 'vertical'
}

const InputGroup = React.forwardRef<HTMLDivElement, InputGroupProps>(
  ({ className, direction = 'horizontal', children, ...props }, ref) => (
    <div
      ref={ref}
      className={cn(
        'flex',
        direction === 'horizontal' ? 'flex-row' : 'flex-col',
        '[&>*:not(:first-child)]:border-l-0',
        direction === 'vertical' && '[&>*:not(:first-child)]:border-l [&>*:not(:first-child)]:border-t-0',
        className
      )}
      {...props}
    >
      {children}
    </div>
  )
)
InputGroup.displayName = 'InputGroup'

export { Input, InputWithLabel, InputGroup, inputVariants }
