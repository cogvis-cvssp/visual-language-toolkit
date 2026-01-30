import { AlertCircle, RefreshCw, HelpCircle } from 'lucide-react'
import { Button } from '@/components/ui/Button'
import { cn } from '@/lib/utils'

interface ErrorStateProps {
  title?: string
  message: string
  onRetry?: () => void
  showHelp?: boolean
  helpText?: string
  className?: string
}

export function ErrorState({
  title = 'Error',
  message,
  onRetry,
  showHelp = false,
  helpText = 'If this problem persists, please check the console for more details or contact support.',
  className,
}: ErrorStateProps) {
  return (
    <div
      className={cn(
        'flex flex-col items-center justify-center p-8 text-center',
        className
      )}
    >
      <div className="p-4 rounded-full bg-destructive/10 mb-4">
        <AlertCircle className="w-10 h-10 text-destructive" />
      </div>

      <h3 className="text-lg font-semibold mb-2">{title}</h3>

      <p className="text-muted-foreground max-w-md mb-6">{message}</p>

      {showHelp && (
        <div className="flex items-start gap-2 p-3 bg-muted rounded-md max-w-md mb-6">
          <HelpCircle className="w-5 h-5 text-muted-foreground flex-shrink-0 mt-0.5" />
          <p className="text-sm text-muted-foreground text-left">{helpText}</p>
        </div>
      )}

      {onRetry && (
        <Button onClick={onRetry} variant="outline">
          <RefreshCw className="w-4 h-4 mr-2" />
          Try Again
        </Button>
      )}
    </div>
  )
}

export default ErrorState
