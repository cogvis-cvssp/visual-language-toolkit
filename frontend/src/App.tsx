import { Routes, Route, Navigate } from 'react-router-dom'
import { useEffect, useState, useCallback } from 'react'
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
} from '@/pages'
import {
  AnalysisLayout,
  AnalysisHub,
  Vocabulary,
  Concordance,
  Ngrams,
  Cooccurrence,
  Quality,
} from '@/pages/analysis'
import { useAppStore } from '@/stores/appStore'
import { logger } from '@/lib/logger'

// Simple 404 component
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

export default function App() {
  const { theme } = useAppStore()
  const [showDebugPanel, setShowDebugPanel] = useState(false)
  const { isOpen: showCommandPalette, close: closeCommandPalette } = useCommandPalette()

  // Apply theme class to document
  useEffect(() => {
    document.documentElement.classList.remove('light', 'dark')
    document.documentElement.classList.add(theme)
  }, [theme])

  // Keyboard shortcut for debug panel (Ctrl+Shift+D)
  const handleKeyDown = useCallback((e: KeyboardEvent) => {
    if (e.ctrlKey && e.shiftKey && e.key === 'D') {
      e.preventDefault()
      setShowDebugPanel((prev) => !prev)
    }
  }, [])

  useEffect(() => {
    window.addEventListener('keydown', handleKeyDown)
    return () => window.removeEventListener('keydown', handleKeyDown)
  }, [handleKeyDown])

  // Log app initialization
  useEffect(() => {
    logger.info('App', 'VLTK Frontend initialized', {
      theme,
      userAgent: navigator.userAgent,
      url: window.location.href,
    })
  }, [])

  return (
    <ErrorBoundary>
      <Routes>
        <Route path="/" element={<Layout />}>
          <Route index element={<Dashboard />} />
          <Route path="extract" element={<Extract />} />
          <Route path="viewer" element={<Viewer />} />
          {/* Analysis routes with nested layout */}
          <Route path="analysis" element={<AnalysisLayout />}>
            <Route index element={<AnalysisHub />} />
            <Route path="vocabulary" element={<Vocabulary />} />
            <Route path="concordance" element={<Concordance />} />
            <Route path="ngrams" element={<Ngrams />} />
            <Route path="cooccurrence" element={<Cooccurrence />} />
            <Route path="quality" element={<Quality />} />
            {/* Redirect missing analysis pages to hub */}
            <Route path="durations" element={<Navigate to="/analysis?tool=duration" replace />} />
            <Route path="duration" element={<Navigate to="/analysis?tool=duration" replace />} />
            <Route path="minimal-pairs" element={<Navigate to="/analysis?tool=minimal-pairs" replace />} />
          </Route>
          {/* Legacy route for backward compatibility */}
          <Route path="analysis-old" element={<Analysis />} />
          <Route path="datasets" element={<Datasets />} />
          <Route path="datasets/:datasetName" element={<Datasets />} />
          <Route path="jobs" element={<Jobs />} />
          <Route path="jobs/:jobId" element={<Jobs />} />
          {/* Redirect /extract/jobs to /jobs */}
          <Route path="extract/jobs" element={<Navigate to="/jobs" replace />} />
          <Route path="settings" element={<Settings />} />
          <Route path="data" element={<Data />} />
          {/* Redirect export to extract page */}
          <Route path="export" element={<Extract />} />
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
