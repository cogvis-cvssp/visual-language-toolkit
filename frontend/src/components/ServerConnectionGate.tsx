import { useState, useEffect, useCallback } from 'react'
import { Server, RefreshCw, Terminal, WifiOff } from 'lucide-react'
import { checkApiHealth } from '@/api'
import { Button } from '@/components/ui/Button'
import { useAppStore } from '@/stores/appStore'
import { cn } from '@/lib/utils'

type ConnectionState = 'connecting' | 'connected' | 'error'

interface ServerConnectionGateProps {
  children: React.ReactNode
}

export function ServerConnectionGate({ children }: ServerConnectionGateProps) {
  const { theme } = useAppStore()
  const [connectionState, setConnectionState] = useState<ConnectionState>('connecting')
  const [errorMessage, setErrorMessage] = useState<string>('')
  const [retryCount, setRetryCount] = useState(0)

  // Apply theme class to document (needed before main App loads)
  useEffect(() => {
    document.documentElement.classList.remove('light', 'dark')
    document.documentElement.classList.add(theme)
  }, [theme])

  const checkConnection = useCallback(async () => {
    setConnectionState('connecting')
    setErrorMessage('')

    try {
      await checkApiHealth()
      setConnectionState('connected')
    } catch (error) {
      setConnectionState('error')
      if (error instanceof Error) {
        if (error.message.includes('Failed to fetch') || error.message.includes('NetworkError')) {
          setErrorMessage('Unable to reach the server. Make sure the backend is running.')
        } else {
          setErrorMessage(error.message)
        }
      } else {
        setErrorMessage('Failed to connect to server')
      }
    }
  }, [])

  useEffect(() => {
    checkConnection()
  }, [checkConnection])

  const handleRetry = () => {
    setRetryCount((prev) => prev + 1)
    checkConnection()
  }

  // If connected, render children
  if (connectionState === 'connected') {
    return <>{children}</>
  }

  // Connection screen (loading or error)
  return (
    <div className="min-h-screen bg-background flex items-center justify-center p-6">
      <div className="max-w-md w-full">
        {/* Logo and Title */}
        <div className="text-center mb-8">
          <div className="inline-flex items-center justify-center w-20 h-20 rounded-2xl bg-gradient-to-br from-primary/20 to-primary/5 mb-4 relative">
            <Server className="w-10 h-10 text-primary" />
            {connectionState === 'connecting' && (
              <div className="absolute inset-0 rounded-2xl border-2 border-primary/30 animate-pulse" />
            )}
          </div>
          <h1 className="text-3xl font-bold tracking-tight bg-gradient-to-r from-foreground to-foreground/70 bg-clip-text">
            VLTK
          </h1>
          <p className="text-muted-foreground mt-1">Visual Language Toolkit</p>
        </div>

        {/* Connection Card */}
        <div className="rounded-xl border bg-card shadow-lg overflow-hidden">
          {connectionState === 'connecting' ? (
            <ConnectingState retryCount={retryCount} />
          ) : (
            <ErrorState
              message={errorMessage}
              onRetry={handleRetry}
              retryCount={retryCount}
            />
          )}
        </div>

        {/* Help Text */}
        <p className="text-xs text-muted-foreground text-center mt-6">
          Need help? Check the{' '}
          <a
            href="https://github.com/your-repo/vltk"
            className="text-primary hover:underline"
            target="_blank"
            rel="noopener noreferrer"
          >
            documentation
          </a>
        </p>
      </div>
    </div>
  )
}

function ConnectingState({ retryCount }: { retryCount: number }) {
  const [dots, setDots] = useState(0)

  // Animate the dots
  useEffect(() => {
    const interval = setInterval(() => {
      setDots((d) => (d + 1) % 4)
    }, 400)
    return () => clearInterval(interval)
  }, [])

  return (
    <div className="p-8 text-center">
      {/* Animated Connection Indicator */}
      <div className="relative inline-flex items-center justify-center mb-8">
        {/* Outer pulsing rings */}
        <div className="absolute w-24 h-24 rounded-full border border-primary/20 animate-[ping_2s_ease-in-out_infinite]" />
        <div className="absolute w-20 h-20 rounded-full border border-primary/30 animate-[ping_2s_ease-in-out_infinite_0.5s]" />

        {/* Connection nodes */}
        <div className="relative w-32 h-16 flex items-center justify-between">
          {/* Left node (Client) */}
          <div className="w-10 h-10 rounded-lg bg-primary/10 flex items-center justify-center z-10">
            <div className="w-6 h-6 rounded bg-primary/20 flex items-center justify-center">
              <div className="w-2 h-2 rounded-full bg-primary" />
            </div>
          </div>

          {/* Animated connection line */}
          <div className="absolute left-10 right-10 h-0.5 bg-muted overflow-hidden">
            <div
              className="h-full bg-gradient-to-r from-primary via-primary to-transparent animate-[slide_1s_ease-in-out_infinite]"
              style={{ width: '50%' }}
            />
          </div>

          {/* Connection dots */}
          <div className="absolute left-1/2 -translate-x-1/2 flex gap-1">
            {[0, 1, 2].map((i) => (
              <div
                key={i}
                className={cn(
                  'w-1.5 h-1.5 rounded-full transition-all duration-300',
                  i < dots ? 'bg-primary scale-100' : 'bg-muted scale-75'
                )}
              />
            ))}
          </div>

          {/* Right node (Server) */}
          <div className="w-10 h-10 rounded-lg bg-primary/10 flex items-center justify-center z-10">
            <Server className="w-5 h-5 text-primary" />
          </div>
        </div>
      </div>

      <h2 className="text-lg font-semibold mb-2">
        Connecting to Server{'.'.repeat(dots)}
      </h2>
      <p className="text-sm text-muted-foreground mb-6">
        {retryCount > 0
          ? `Retrying connection... (attempt ${retryCount + 1})`
          : 'Establishing connection to the VLTK backend'}
      </p>

      {/* Status indicators */}
      <div className="flex items-center justify-center gap-6 text-xs text-muted-foreground">
        <StatusStep label="Resolving" status="complete" />
        <StatusStep label="Connecting" status="active" />
        <StatusStep label="Ready" status="pending" />
      </div>
    </div>
  )
}

function StatusStep({ label, status }: { label: string; status: 'pending' | 'active' | 'complete' }) {
  return (
    <div className="flex items-center gap-1.5">
      <div
        className={cn(
          'w-2 h-2 rounded-full transition-all',
          status === 'complete' && 'bg-green-500',
          status === 'active' && 'bg-primary animate-pulse',
          status === 'pending' && 'bg-muted'
        )}
      />
      <span className={cn(status === 'active' && 'text-foreground font-medium')}>
        {label}
      </span>
    </div>
  )
}

interface ErrorStateProps {
  message: string
  onRetry: () => void
  retryCount: number
}

function ErrorState({ message, onRetry, retryCount }: ErrorStateProps) {
  return (
    <div className="p-8">
      {/* Error Icon */}
      <div className="flex justify-center mb-6">
        <div className="w-14 h-14 rounded-full bg-destructive/10 flex items-center justify-center">
          <WifiOff className="w-7 h-7 text-destructive" />
        </div>
      </div>

      {/* Error Message */}
      <div className="text-center mb-6">
        <h2 className="text-lg font-semibold mb-2">Connection Failed</h2>
        <p className="text-sm text-muted-foreground">{message}</p>
      </div>

      {/* Instructions */}
      <div className="bg-muted/50 rounded-lg p-4 mb-6">
        <h3 className="text-sm font-medium mb-3 flex items-center gap-2">
          <Terminal className="w-4 h-4" />
          To start the server:
        </h3>
        <div className="space-y-2">
          <CodeBlock>./scripts/run_dev.sh</CodeBlock>
        </div>
        <p className="text-xs text-muted-foreground mt-3">
          Or run the API directly:{' '}
          <code className="bg-muted px-1 py-0.5 rounded text-xs">
            uvicorn vltk.api.main:app --reload --port 8000
          </code>
        </p>
      </div>

      {/* Retry Button */}
      <div className="flex flex-col gap-3">
        <Button onClick={onRetry} className="w-full">
          <RefreshCw className={cn('w-4 h-4 mr-2')} />
          Retry Connection
        </Button>
        {retryCount > 2 && (
          <p className="text-xs text-muted-foreground text-center">
            Still having issues? Make sure port 8000 is available and no firewall is blocking it.
          </p>
        )}
      </div>
    </div>
  )
}

function CodeBlock({ children }: { children: React.ReactNode }) {
  return (
    <code className="block bg-background border rounded px-3 py-2 text-sm font-mono text-foreground">
      {children}
    </code>
  )
}

export default ServerConnectionGate
