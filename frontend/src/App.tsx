import { Routes, Route, Navigate, useLocation, useNavigate } from 'react-router-dom'
import { useEffect, useState, useCallback, Component, ReactNode } from 'react'
import { Layout } from '@/components/Layout'
import { ErrorBoundary } from '@/components/common'
import { DebugPanel } from '@/components/common/DebugPanel'
import { CommandPalette, useCommandPalette } from '@/components/CommandPalette'
import { NotificationToast } from '@/components/notifications/NotificationToast'
import {
  Dashboard,
  Extract,
  Viewer,
  Analysis,
  Datasets,
  Settings,
  Data,
  Jobs,
  Segmenter,
  Tools,
} from '@/pages'
import {
  AnalysisLayout,
  AnalysisHub,
  Vocabulary,
  Concordance,
  Ngrams,
  Cooccurrence,
  Quality,
  Reliability,
  NonManual,
  Phonology,
  CrossDataset,
  Embeddings,
} from '@/pages/analysis'
import { useAppStore } from '@/stores/appStore'
import { useDatasetConnectionInit } from '@/hooks/useDatasetConnection'
import { logger } from '@/lib/logger'
import { AlertTriangle, RefreshCw, Home, ArrowLeft } from 'lucide-react'
import { Button } from '@/components/ui/Button'
import { Card, CardContent, CardHeader, CardTitle, CardDescription } from '@/components/ui/Card'

// ============================================================================
// Route Error Boundary
// ============================================================================

interface RouteErrorBoundaryProps {
  children: ReactNode
  routeName: string
  fallbackPath?: string
}

interface RouteErrorBoundaryState {
  hasError: boolean
  error: Error | null
}

class RouteErrorBoundary extends Component<RouteErrorBoundaryProps, RouteErrorBoundaryState> {
  constructor(props: RouteErrorBoundaryProps) {
    super(props)
    this.state = {
      hasError: false,
      error: null,
    }
  }

  static getDerivedStateFromError(error: Error): Partial<RouteErrorBoundaryState> {
    return { hasError: true, error }
  }

  componentDidCatch(error: Error, errorInfo: React.ErrorInfo): void {
    logger.error('RouteErrorBoundary', `Error in ${this.props.routeName}`, {
      error: error.message,
      stack: error.stack,
      componentStack: errorInfo.componentStack,
    })
  }

  handleRetry = (): void => {
    this.setState({ hasError: false, error: null })
  }

  render(): ReactNode {
    if (this.state.hasError) {
      return (
        <RouteErrorFallback
          routeName={this.props.routeName}
          error={this.state.error}
          onRetry={this.handleRetry}
          fallbackPath={this.props.fallbackPath}
        />
      )
    }
    return this.props.children
  }
}

// Route Error Fallback Component with navigation
function RouteErrorFallback({
  routeName,
  error,
  onRetry,
  fallbackPath = '/',
}: {
  routeName: string
  error: Error | null
  onRetry: () => void
  fallbackPath?: string
}) {
  const navigate = useNavigate()

  return (
    <div className="flex items-center justify-center min-h-[400px] p-6">
      <Card className="max-w-lg w-full border-destructive/50">
        <CardHeader className="text-center">
          <div className="mx-auto mb-4 p-3 rounded-full bg-destructive/10 w-fit">
            <AlertTriangle className="w-8 h-8 text-destructive" />
          </div>
          <CardTitle className="text-xl">Error in {routeName}</CardTitle>
          <CardDescription>
            Something went wrong while loading this page. You can try again or navigate away.
          </CardDescription>
        </CardHeader>
        <CardContent className="space-y-4">
          {error && (
            <div className="p-3 bg-muted rounded-md">
              <p className="text-sm font-mono text-muted-foreground break-all">
                {error.message}
              </p>
            </div>
          )}

          {process.env.NODE_ENV === 'development' && error?.stack && (
            <details className="text-sm">
              <summary className="cursor-pointer text-muted-foreground hover:text-foreground">
                View stack trace
              </summary>
              <pre className="mt-2 p-3 bg-muted rounded-md overflow-auto max-h-48 text-xs">
                {error.stack}
              </pre>
            </details>
          )}

          <div className="flex gap-2 justify-center">
            <Button onClick={onRetry} variant="default">
              <RefreshCw className="w-4 h-4 mr-2" />
              Try Again
            </Button>
            <Button onClick={() => navigate(-1)} variant="outline">
              <ArrowLeft className="w-4 h-4 mr-2" />
              Go Back
            </Button>
            <Button onClick={() => navigate(fallbackPath)} variant="outline">
              <Home className="w-4 h-4 mr-2" />
              Dashboard
            </Button>
          </div>
        </CardContent>
      </Card>
    </div>
  )
}

// Wrapper component to provide route-specific error boundary
function WithRouteErrorBoundary({
  children,
  routeName,
  fallbackPath,
}: {
  children: ReactNode
  routeName: string
  fallbackPath?: string
}) {
  // Use location key to reset error boundary on navigation
  const location = useLocation()
  return (
    <RouteErrorBoundary key={location.key} routeName={routeName} fallbackPath={fallbackPath}>
      {children}
    </RouteErrorBoundary>
  )
}

// ============================================================================
// Simple 404 component
// ============================================================================

function NotFound() {
  return (
    <div className="h-full flex items-center justify-center p-6">
      <div className="text-center">
        <h1 className="text-4xl font-bold mb-4">404</h1>
        <p className="text-muted-foreground mb-4">Page not found</p>
        <p className="text-sm text-muted-foreground font-mono">
          {window.location.pathname}
        </p>
        <a href="/" className="text-primary hover:underline mt-4 block">
          Go to Dashboard
        </a>
      </div>
    </div>
  )
}

// ============================================================================
// Custom hook for keyboard events with proper cleanup
// ============================================================================

function useEventListener<K extends keyof WindowEventMap>(
  eventType: K,
  handler: (event: WindowEventMap[K]) => void,
  element: Window | HTMLElement | null = typeof window !== 'undefined' ? window : null
) {
  // Use useCallback's return as the stored callback
  const savedHandler = useCallback(handler, [handler])

  useEffect(() => {
    if (!element) return

    const eventListener = (event: WindowEventMap[K]) => savedHandler(event)
    element.addEventListener(eventType, eventListener as EventListener)

    return () => {
      element.removeEventListener(eventType, eventListener as EventListener)
    }
  }, [eventType, element, savedHandler])
}

// ============================================================================
// Main App Component
// ============================================================================

export default function App() {
  const { theme } = useAppStore()
  const [showDebugPanel, setShowDebugPanel] = useState(false)
  const { isOpen: showCommandPalette, close: closeCommandPalette } = useCommandPalette()

  // Initialize dataset connection validation on app startup
  // This checks if previously connected datasets are still accessible
  useDatasetConnectionInit()

  // Apply theme class to document
  useEffect(() => {
    document.documentElement.classList.remove('light', 'dark')
    document.documentElement.classList.add(theme)
  }, [theme])

  // Keyboard shortcut for debug panel (Ctrl+Shift+D) - using stable callback
  const handleKeyDown = useCallback((e: KeyboardEvent) => {
    if (e.ctrlKey && e.shiftKey && e.key === 'D') {
      e.preventDefault()
      setShowDebugPanel((prev) => !prev)
    }
  }, [])

  // Use the custom event listener hook for proper cleanup
  useEventListener('keydown', handleKeyDown)

  // Log app initialization
  useEffect(() => {
    logger.info('App', 'VLTK Frontend initialized', {
      theme,
      userAgent: navigator.userAgent,
      url: window.location.href,
    })
  }, []) // eslint-disable-line react-hooks/exhaustive-deps

  return (
    <ErrorBoundary>
      <Routes>
        <Route path="/" element={<Layout />}>
          <Route
            index
            element={
              <WithRouteErrorBoundary routeName="Dashboard">
                <Dashboard />
              </WithRouteErrorBoundary>
            }
          />
          <Route
            path="extract"
            element={
              <WithRouteErrorBoundary routeName="Extract" fallbackPath="/">
                <Extract />
              </WithRouteErrorBoundary>
            }
          />
          <Route
            path="viewer"
            element={
              <WithRouteErrorBoundary routeName="Viewer" fallbackPath="/">
                <Viewer />
              </WithRouteErrorBoundary>
            }
          />
          {/* Analysis routes with nested layout */}
          <Route path="analysis" element={<AnalysisLayout />}>
            <Route
              index
              element={
                <WithRouteErrorBoundary routeName="Analysis Hub" fallbackPath="/">
                  <AnalysisHub />
                </WithRouteErrorBoundary>
              }
            />
            <Route
              path="vocabulary"
              element={
                <WithRouteErrorBoundary routeName="Vocabulary" fallbackPath="/analysis">
                  <Vocabulary />
                </WithRouteErrorBoundary>
              }
            />
            <Route
              path="concordance"
              element={
                <WithRouteErrorBoundary routeName="Concordance" fallbackPath="/analysis">
                  <Concordance />
                </WithRouteErrorBoundary>
              }
            />
            <Route
              path="ngrams"
              element={
                <WithRouteErrorBoundary routeName="N-grams" fallbackPath="/analysis">
                  <Ngrams />
                </WithRouteErrorBoundary>
              }
            />
            <Route
              path="cooccurrence"
              element={
                <WithRouteErrorBoundary routeName="Cooccurrence" fallbackPath="/analysis">
                  <Cooccurrence />
                </WithRouteErrorBoundary>
              }
            />
            <Route
              path="quality"
              element={
                <WithRouteErrorBoundary routeName="Quality" fallbackPath="/analysis">
                  <Quality />
                </WithRouteErrorBoundary>
              }
            />
            <Route
              path="reliability"
              element={
                <WithRouteErrorBoundary routeName="Reliability" fallbackPath="/analysis">
                  <Reliability />
                </WithRouteErrorBoundary>
              }
            />
            <Route
              path="non-manual"
              element={
                <WithRouteErrorBoundary routeName="Non-Manual" fallbackPath="/analysis">
                  <NonManual />
                </WithRouteErrorBoundary>
              }
            />
            <Route
              path="phonology"
              element={
                <WithRouteErrorBoundary routeName="Phonology" fallbackPath="/analysis">
                  <Phonology />
                </WithRouteErrorBoundary>
              }
            />
            <Route
              path="cross-dataset"
              element={
                <WithRouteErrorBoundary routeName="Cross-Dataset" fallbackPath="/analysis">
                  <CrossDataset />
                </WithRouteErrorBoundary>
              }
            />
            <Route
              path="embeddings"
              element={
                <WithRouteErrorBoundary routeName="Embeddings" fallbackPath="/analysis">
                  <Embeddings />
                </WithRouteErrorBoundary>
              }
            />
            {/* Redirect missing analysis pages to hub */}
            <Route path="durations" element={<Navigate to="/analysis?tool=duration" replace />} />
            <Route path="duration" element={<Navigate to="/analysis?tool=duration" replace />} />
            <Route path="minimal-pairs" element={<Navigate to="/analysis?tool=minimal-pairs" replace />} />
          </Route>
          {/* Legacy route for backward compatibility */}
          <Route
            path="analysis-old"
            element={
              <WithRouteErrorBoundary routeName="Analysis (Legacy)" fallbackPath="/">
                <Analysis />
              </WithRouteErrorBoundary>
            }
          />
          <Route
            path="datasets"
            element={
              <WithRouteErrorBoundary routeName="Datasets" fallbackPath="/">
                <Datasets />
              </WithRouteErrorBoundary>
            }
          />
          <Route
            path="datasets/:datasetName"
            element={
              <WithRouteErrorBoundary routeName="Dataset Details" fallbackPath="/datasets">
                <Datasets />
              </WithRouteErrorBoundary>
            }
          />
          {/* Redirect /annotations to /datasets - annotations are now integrated */}
          <Route path="annotations" element={<Navigate to="/datasets" replace />} />
          <Route
            path="jobs"
            element={
              <WithRouteErrorBoundary routeName="Jobs" fallbackPath="/">
                <Jobs />
              </WithRouteErrorBoundary>
            }
          />
          <Route
            path="jobs/:jobId"
            element={
              <WithRouteErrorBoundary routeName="Job Details" fallbackPath="/jobs">
                <Jobs />
              </WithRouteErrorBoundary>
            }
          />
          {/* Redirect /extract/jobs to /jobs */}
          <Route path="extract/jobs" element={<Navigate to="/jobs" replace />} />
          <Route
            path="settings"
            element={
              <WithRouteErrorBoundary routeName="Settings" fallbackPath="/">
                <Settings />
              </WithRouteErrorBoundary>
            }
          />
          <Route
            path="data"
            element={
              <WithRouteErrorBoundary routeName="Data" fallbackPath="/">
                <Data />
              </WithRouteErrorBoundary>
            }
          />
          {/* Redirect export to extract page */}
          <Route path="export" element={<Extract />} />
          {/* Tools hub and specific tools */}
          <Route
            path="tools"
            element={
              <WithRouteErrorBoundary routeName="Tools" fallbackPath="/">
                <Tools />
              </WithRouteErrorBoundary>
            }
          />
          <Route
            path="tools/segmenter"
            element={
              <WithRouteErrorBoundary routeName="Segmenter" fallbackPath="/tools">
                <Segmenter />
              </WithRouteErrorBoundary>
            }
          />
          <Route
            path="segmenter"
            element={
              <WithRouteErrorBoundary routeName="Segmenter" fallbackPath="/tools">
                <Segmenter />
              </WithRouteErrorBoundary>
            }
          />
          {/* Catch-all for unmatched routes */}
          <Route path="*" element={<NotFound />} />
        </Route>
      </Routes>

      {/* Debug Panel (toggle with Ctrl+Shift+D) */}
      <DebugPanel isOpen={showDebugPanel} onClose={() => setShowDebugPanel(false)} />

      {/* Command Palette (toggle with Ctrl+K) */}
      <CommandPalette isOpen={showCommandPalette} onClose={closeCommandPalette} />

      {/* Toast Notifications */}
      <NotificationToast />
    </ErrorBoundary>
  )
}
