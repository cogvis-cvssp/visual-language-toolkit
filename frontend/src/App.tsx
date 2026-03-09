import { Routes, Route, Navigate, useLocation, useNavigate } from 'react-router-dom'
import { useEffect, Component, ReactNode } from 'react'
import { Layout } from '@/components/Layout'
import { ErrorBoundary } from '@/components/common'
import { NotificationToast } from '@/components/notifications/NotificationToast'
import { ChatPopup } from '@/components/chat/ChatPopup'
import {
  Datasets,
  Settings,
  ProcessPage,
  ExplorePage,
  ViewerPage,
  DashboardPage,
  ChatPage,
  EvaluationPage,
} from '@/pages'
import {
  AnalysisLayout,
  Vocabulary,
  Concordance,
  Ngrams,
  Cooccurrence,
  CrossWorkspace,
  LexicalRichness,
  Transitions,
  Fluency,
  Durations,
  MinimalPairs,
  SignerComparison,
  Handedness,
  MultiTier,
  NonManual,
  ConstructedAction,
  Clauses,
  SemanticSimilarity,
} from '@/pages/analysis'
import { useAppStore } from '@/stores/appStore'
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
            <div className="p-3 bg-muted rounded-sm">
              <p className="text-sm font-mono text-muted-foreground break-all">
                {error.message}
              </p>
            </div>
          )}

          {import.meta.env.MODE === 'development' && error?.stack && (
            <details className="text-sm">
              <summary className="cursor-pointer text-muted-foreground hover:text-foreground">
                View stack trace
              </summary>
              <pre className="mt-2 p-3 bg-muted rounded-sm overflow-auto max-h-48 text-xs">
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
              Workspaces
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
          Go to Workspaces
        </a>
      </div>
    </div>
  )
}

// ============================================================================
// Main App Component
// ============================================================================

export default function App() {
  const { theme } = useAppStore()

  // Apply theme class to document
  useEffect(() => {
    document.documentElement.classList.remove('light', 'dark')
    document.documentElement.classList.add(theme)
  }, [theme])

  // Log app initialization
  useEffect(() => {
    logger.info('App', 'SLTK Frontend initialized', {
      theme,
      userAgent: navigator.userAgent,
      url: window.location.href,
    })
  }, []) // eslint-disable-line react-hooks/exhaustive-deps

  return (
    <ErrorBoundary>
      <Routes>
        <Route path="/" element={<Layout />}>
          {/* Primary routes */}
          <Route
            index
            element={
              <WithRouteErrorBoundary routeName="Workspaces">
                <Datasets />
              </WithRouteErrorBoundary>
            }
          />
          <Route
            path="dashboard"
            element={
              <WithRouteErrorBoundary routeName="Dashboard" fallbackPath="/">
                <DashboardPage />
              </WithRouteErrorBoundary>
            }
          />
          <Route
            path="process"
            element={
              <WithRouteErrorBoundary routeName="Process" fallbackPath="/">
                <ProcessPage />
              </WithRouteErrorBoundary>
            }
          />
          <Route
            path="explore"
            element={
              <WithRouteErrorBoundary routeName="Explore" fallbackPath="/">
                <ExplorePage />
              </WithRouteErrorBoundary>
            }
          />
          <Route
            path="viewer"
            element={
              <WithRouteErrorBoundary routeName="Viewer" fallbackPath="/">
                <ViewerPage />
              </WithRouteErrorBoundary>
            }
          />
          <Route
            path="chat"
            element={
              <WithRouteErrorBoundary routeName="Chat" fallbackPath="/">
                <ChatPage />
              </WithRouteErrorBoundary>
            }
          />
          <Route
            path="evaluation"
            element={
              <WithRouteErrorBoundary routeName="Evaluation" fallbackPath="/">
                <EvaluationPage />
              </WithRouteErrorBoundary>
            }
          />
          {/* Analysis routes with nested layout */}
          <Route path="analysis" element={<AnalysisLayout />}>
            {/* /analysis -> redirect to vocabulary (no more hub) */}
            <Route index element={<Navigate to="/analysis/vocabulary" replace />} />
            <Route
              path="vocabulary"
              element={
                <WithRouteErrorBoundary routeName="Vocabulary" fallbackPath="/">
                  <Vocabulary />
                </WithRouteErrorBoundary>
              }
            />
            <Route
              path="concordance"
              element={
                <WithRouteErrorBoundary routeName="Concordance" fallbackPath="/analysis/vocabulary">
                  <Concordance />
                </WithRouteErrorBoundary>
              }
            />
            <Route
              path="ngrams"
              element={
                <WithRouteErrorBoundary routeName="N-grams" fallbackPath="/analysis/vocabulary">
                  <Ngrams />
                </WithRouteErrorBoundary>
              }
            />
            <Route
              path="cooccurrence"
              element={
                <WithRouteErrorBoundary routeName="Cooccurrence" fallbackPath="/analysis/vocabulary">
                  <Cooccurrence />
                </WithRouteErrorBoundary>
              }
            />
            <Route
              path="durations"
              element={
                <WithRouteErrorBoundary routeName="Durations" fallbackPath="/analysis/vocabulary">
                  <Durations />
                </WithRouteErrorBoundary>
              }
            />
            <Route
              path="minimal-pairs"
              element={
                <WithRouteErrorBoundary routeName="Minimal Pairs" fallbackPath="/analysis/vocabulary">
                  <MinimalPairs />
                </WithRouteErrorBoundary>
              }
            />
            <Route
              path="cross-workspace"
              element={
                <WithRouteErrorBoundary routeName="Cross-Workspace" fallbackPath="/analysis/vocabulary">
                  <CrossWorkspace />
                </WithRouteErrorBoundary>
              }
            />
            <Route
              path="richness"
              element={
                <WithRouteErrorBoundary routeName="Lexical Richness" fallbackPath="/analysis/vocabulary">
                  <LexicalRichness />
                </WithRouteErrorBoundary>
              }
            />
            <Route
              path="transitions"
              element={
                <WithRouteErrorBoundary routeName="Transitions" fallbackPath="/analysis/vocabulary">
                  <Transitions />
                </WithRouteErrorBoundary>
              }
            />
            <Route
              path="fluency"
              element={
                <WithRouteErrorBoundary routeName="Fluency" fallbackPath="/analysis/vocabulary">
                  <Fluency />
                </WithRouteErrorBoundary>
              }
            />
            <Route
              path="signers"
              element={
                <WithRouteErrorBoundary routeName="Signer Comparison" fallbackPath="/analysis/vocabulary">
                  <SignerComparison />
                </WithRouteErrorBoundary>
              }
            />
            <Route
              path="handedness"
              element={
                <WithRouteErrorBoundary routeName="Handedness" fallbackPath="/analysis/vocabulary">
                  <Handedness />
                </WithRouteErrorBoundary>
              }
            />
            <Route
              path="multi-tier"
              element={
                <WithRouteErrorBoundary routeName="Multi-Tier" fallbackPath="/analysis/vocabulary">
                  <MultiTier />
                </WithRouteErrorBoundary>
              }
            />
            <Route
              path="nonmanual"
              element={
                <WithRouteErrorBoundary routeName="Non-Manual" fallbackPath="/analysis/vocabulary">
                  <NonManual />
                </WithRouteErrorBoundary>
              }
            />
            <Route
              path="constructed-action"
              element={
                <WithRouteErrorBoundary routeName="Constructed Action" fallbackPath="/analysis/vocabulary">
                  <ConstructedAction />
                </WithRouteErrorBoundary>
              }
            />
            <Route
              path="clauses"
              element={
                <WithRouteErrorBoundary routeName="Clauses" fallbackPath="/analysis/vocabulary">
                  <Clauses />
                </WithRouteErrorBoundary>
              }
            />
            <Route
              path="semantics"
              element={
                <WithRouteErrorBoundary routeName="Semantics" fallbackPath="/analysis/vocabulary">
                  <SemanticSimilarity />
                </WithRouteErrorBoundary>
              }
            />
            {/* Legacy redirects */}
            <Route path="duration" element={<Navigate to="/analysis/durations" replace />} />
            <Route path="quality" element={<Navigate to="/analysis/vocabulary" replace />} />
            <Route path="embeddings" element={<Navigate to="/analysis/vocabulary" replace />} />
            <Route path="cross-dataset" element={<Navigate to="/analysis/cross-workspace" replace />} />
            <Route path="minimal-pairs" element={<Navigate to="/analysis/semantics" replace />} />
          </Route>

          {/* Settings */}
          <Route
            path="settings"
            element={
              <WithRouteErrorBoundary routeName="Settings" fallbackPath="/">
                <Settings />
              </WithRouteErrorBoundary>
            }
          />

          {/* ================================================================
           * Legacy redirects - old routes -> new routes
           * ================================================================ */}

          {/* /studio -> /viewer */}
          <Route path="studio" element={<Navigate to="/viewer" replace />} />

          {/* /annotate -> /viewer */}
          <Route path="annotate" element={<Navigate to="/viewer" replace />} />

          {/* /segmenter -> /viewer */}
          <Route path="segmenter" element={<Navigate to="/viewer" replace />} />

          {/* /datasets -> / */}
          <Route path="datasets" element={<Navigate to="/" replace />} />
          <Route path="datasets/:datasetName" element={<Navigate to="/" replace />} />

          {/* /data -> / */}
          <Route path="data" element={<Navigate to="/" replace />} />

          {/* /extract -> /process */}
          <Route path="extract" element={<Navigate to="/process" replace />} />
          <Route path="extract/jobs" element={<Navigate to="/process" replace />} />

          {/* /jobs -> / */}
          <Route path="jobs" element={<Navigate to="/" replace />} />
          <Route path="jobs/:jobId" element={<Navigate to="/" replace />} />

          {/* /tools -> /analysis/vocabulary */}
          <Route path="tools" element={<Navigate to="/analysis/vocabulary" replace />} />
          <Route path="tools/segmenter" element={<Navigate to="/viewer" replace />} />

          {/* /export -> / */}
          <Route path="export" element={<Navigate to="/" replace />} />

          {/* Legacy routes */}
          <Route path="annotations" element={<Navigate to="/" replace />} />
          <Route path="workspace" element={<Navigate to="/" replace />} />
          <Route path="analysis-old" element={<Navigate to="/analysis" replace />} />

          {/* Catch-all for unmatched routes */}
          <Route path="*" element={<NotFound />} />
        </Route>
      </Routes>

      {/* Toast Notifications */}
      <NotificationToast />

      {/* Floating chat popup (visible when not on /chat page) */}
      <ChatPopup />
    </ErrorBoundary>
  )
}
