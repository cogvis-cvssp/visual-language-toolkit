import { useState, useEffect, useRef, useCallback } from 'react'
import { useQuery } from '@tanstack/react-query'
import {
  Terminal,
  X,
  Maximize2,
  Minimize2,
  Download,
  Pause,
  Play,
  ChevronUp,
  ChevronDown,
  AlertCircle,
  CheckCircle,
  Info,
  AlertTriangle,
  RefreshCw,
} from 'lucide-react'
import { Button } from '@/components/ui/Button'
import { cn } from '@/lib/utils'
import * as api from '@/api'

interface ServerLog {
  timestamp: string
  level: 'DEBUG' | 'INFO' | 'WARNING' | 'ERROR'
  message: string
  source?: string
}

interface ServerTerminalProps {
  className?: string
}

export function ServerTerminal({ className }: ServerTerminalProps) {
  const [isExpanded, setIsExpanded] = useState(false)
  const [isMaximized, setIsMaximized] = useState(false)
  const [isPaused, setIsPaused] = useState(false)
  const [filter, setFilter] = useState<'all' | 'error' | 'warning' | 'info'>('all')
  const consoleRef = useRef<HTMLDivElement>(null)
  const [autoScroll, setAutoScroll] = useState(true)

  // Fetch server logs - only poll when terminal is expanded and not paused
  const { data: logsData, isLoading, refetch } = useQuery({
    queryKey: ['server-logs'],
    queryFn: () => api.getServerLogs(100),
    refetchInterval: isExpanded && !isPaused ? 3000 : false,
    enabled: isExpanded, // Only fetch when expanded
    retry: false,
    staleTime: 2000,
  })

  // Auto-scroll to bottom
  useEffect(() => {
    if (autoScroll && consoleRef.current && !isPaused) {
      consoleRef.current.scrollTop = consoleRef.current.scrollHeight
    }
  }, [logsData, autoScroll, isPaused])

  // Filter logs
  const filteredLogs = (logsData?.logs || []).filter((log: ServerLog) => {
    if (filter === 'all') return true
    return log.level.toLowerCase() === filter
  })

  const getLogIcon = (level: string) => {
    switch (level.toUpperCase()) {
      case 'ERROR':
        return <AlertCircle className="w-3 h-3 text-red-500" />
      case 'WARNING':
        return <AlertTriangle className="w-3 h-3 text-yellow-500" />
      case 'INFO':
        return <Info className="w-3 h-3 text-blue-500" />
      default:
        return <CheckCircle className="w-3 h-3 text-gray-500" />
    }
  }

  const getLogStyle = (level: string) => {
    switch (level.toUpperCase()) {
      case 'ERROR':
        return 'text-red-400 bg-red-500/10'
      case 'WARNING':
        return 'text-yellow-400 bg-yellow-500/10'
      case 'INFO':
        return 'text-blue-400'
      default:
        return 'text-gray-400'
    }
  }

  const handleDownloadLogs = useCallback(() => {
    const content = filteredLogs
      .map((log: ServerLog) => `[${log.timestamp}] [${log.level}] ${log.message}`)
      .join('\n')
    const blob = new Blob([content], { type: 'text/plain' })
    const url = URL.createObjectURL(blob)
    const a = document.createElement('a')
    a.href = url
    a.download = `server-logs-${new Date().toISOString().split('T')[0]}.txt`
    a.click()
    URL.revokeObjectURL(url)
  }, [filteredLogs])

  const errorCount = (logsData?.logs || []).filter((l: ServerLog) => l.level === 'ERROR').length
  const warningCount = (logsData?.logs || []).filter((l: ServerLog) => l.level === 'WARNING').length

  // Collapsed view
  if (!isExpanded) {
    return (
      <div className={cn('border-t bg-zinc-900', className)}>
        <button
          className="w-full px-4 py-1.5 flex items-center justify-between hover:bg-zinc-800 transition-colors"
          onClick={() => setIsExpanded(true)}
        >
          <div className="flex items-center gap-2">
            <Terminal className="w-4 h-4 text-gray-400" />
            <span className="text-xs font-mono text-gray-400">SERVER_LOGS</span>
            {errorCount > 0 && (
              <span className="px-1.5 py-0.5 text-[10px] font-mono bg-red-500/20 text-red-400 border border-red-500/30">
                {errorCount} errors
              </span>
            )}
            {warningCount > 0 && (
              <span className="px-1.5 py-0.5 text-[10px] font-mono bg-yellow-500/20 text-yellow-400 border border-yellow-500/30">
                {warningCount} warnings
              </span>
            )}
          </div>
          <ChevronUp className="w-4 h-4 text-gray-500" />
        </button>
      </div>
    )
  }

  // Expanded view
  return (
    <div
      className={cn(
        'border-t bg-zinc-900 flex flex-col',
        isMaximized ? 'fixed inset-0 z-50' : 'h-64',
        className
      )}
    >
      {/* Header */}
      <div className="flex items-center justify-between px-3 py-1.5 border-b border-zinc-800 bg-zinc-950">
        <div className="flex items-center gap-3">
          <Terminal className="w-4 h-4 text-gray-400" />
          <span className="text-xs font-mono text-gray-300">SERVER_LOGS</span>
          <div className="flex items-center gap-1">
            <button
              onClick={() => setFilter('all')}
              className={cn(
                'px-2 py-0.5 text-[10px] font-mono transition-colors',
                filter === 'all' ? 'bg-zinc-700 text-white' : 'text-gray-500 hover:text-gray-300'
              )}
            >
              ALL
            </button>
            <button
              onClick={() => setFilter('error')}
              className={cn(
                'px-2 py-0.5 text-[10px] font-mono transition-colors',
                filter === 'error' ? 'bg-red-500/30 text-red-400' : 'text-gray-500 hover:text-gray-300'
              )}
            >
              ERROR ({errorCount})
            </button>
            <button
              onClick={() => setFilter('warning')}
              className={cn(
                'px-2 py-0.5 text-[10px] font-mono transition-colors',
                filter === 'warning' ? 'bg-yellow-500/30 text-yellow-400' : 'text-gray-500 hover:text-gray-300'
              )}
            >
              WARN ({warningCount})
            </button>
            <button
              onClick={() => setFilter('info')}
              className={cn(
                'px-2 py-0.5 text-[10px] font-mono transition-colors',
                filter === 'info' ? 'bg-blue-500/30 text-blue-400' : 'text-gray-500 hover:text-gray-300'
              )}
            >
              INFO
            </button>
          </div>
        </div>

        <div className="flex items-center gap-1">
          <Button
            variant="ghost"
            size="icon"
            className="h-6 w-6 text-gray-500 hover:text-gray-300"
            onClick={() => refetch()}
            title="Refresh"
          >
            <RefreshCw className={cn('w-3 h-3', isLoading && 'animate-spin')} />
          </Button>
          <Button
            variant="ghost"
            size="icon"
            className="h-6 w-6 text-gray-500 hover:text-gray-300"
            onClick={() => setIsPaused(!isPaused)}
            title={isPaused ? 'Resume' : 'Pause'}
          >
            {isPaused ? <Play className="w-3 h-3" /> : <Pause className="w-3 h-3" />}
          </Button>
          <Button
            variant="ghost"
            size="icon"
            className="h-6 w-6 text-gray-500 hover:text-gray-300"
            onClick={handleDownloadLogs}
            title="Download logs"
          >
            <Download className="w-3 h-3" />
          </Button>
          <Button
            variant="ghost"
            size="icon"
            className="h-6 w-6 text-gray-500 hover:text-gray-300"
            onClick={() => setIsMaximized(!isMaximized)}
            title={isMaximized ? 'Minimize' : 'Maximize'}
          >
            {isMaximized ? <Minimize2 className="w-3 h-3" /> : <Maximize2 className="w-3 h-3" />}
          </Button>
          <Button
            variant="ghost"
            size="icon"
            className="h-6 w-6 text-gray-500 hover:text-gray-300"
            onClick={() => setIsExpanded(false)}
            title="Close"
          >
            {isMaximized ? <X className="w-3 h-3" /> : <ChevronDown className="w-3 h-3" />}
          </Button>
        </div>
      </div>

      {/* Log Content */}
      <div
        ref={consoleRef}
        className="flex-1 overflow-auto p-2 font-mono text-xs leading-relaxed"
      >
        {filteredLogs.length === 0 ? (
          <div className="flex items-center justify-center h-full text-gray-500">
            <div className="text-center">
              <Terminal className="w-8 h-8 mx-auto mb-2 opacity-30" />
              <p>No logs available</p>
              {isPaused && <p className="text-[10px] mt-1">Paused - click play to resume</p>}
            </div>
          </div>
        ) : (
          <div className="space-y-0.5">
            {filteredLogs.map((log: ServerLog, i: number) => (
              <div
                key={i}
                className={cn(
                  'px-2 py-0.5 flex items-start gap-2',
                  getLogStyle(log.level)
                )}
              >
                {getLogIcon(log.level)}
                <span className="text-gray-500 shrink-0">
                  {new Date(log.timestamp).toLocaleTimeString()}
                </span>
                {log.source && (
                  <span className="text-gray-600 shrink-0">[{log.source}]</span>
                )}
                <span className="break-all">{log.message}</span>
              </div>
            ))}
          </div>
        )}
      </div>

      {/* Footer */}
      <div className="shrink-0 px-3 py-1 border-t border-zinc-800 flex items-center justify-between text-[10px] text-gray-500">
        <span>
          {filteredLogs.length} entries
          {isPaused && ' (paused)'}
        </span>
        <label className="flex items-center gap-1 cursor-pointer">
          <input
            type="checkbox"
            checked={autoScroll}
            onChange={(e) => setAutoScroll(e.target.checked)}
            className="w-3 h-3"
          />
          Auto-scroll
        </label>
      </div>
    </div>
  )
}
