import { useState, useEffect, useMemo } from 'react'
import {
  Bug,
  X,
  Download,
  Trash2,
  ChevronDown,
  ChevronUp,
  AlertCircle,
  AlertTriangle,
  Info,
  Code,
} from 'lucide-react'
import { Button } from '@/components/ui/Button'
import { Card, CardContent, CardHeader, CardTitle } from '@/components/ui/Card'
import { logger, type LogEntry, type LogLevel } from '@/lib/logger'
import { cn } from '@/lib/utils'

interface DebugPanelProps {
  isOpen: boolean
  onClose: () => void
}

export function DebugPanel({ isOpen, onClose }: DebugPanelProps) {
  const [entries, setEntries] = useState<LogEntry[]>([])
  const [filter, setFilter] = useState<LogLevel | 'all'>('all')
  const [categoryFilter, setCategoryFilter] = useState<string>('all')
  const [expandedEntries, setExpandedEntries] = useState<Set<number>>(new Set())

  // Load entries and subscribe to new ones
  useEffect(() => {
    setEntries(logger.getEntries())

    const unsubscribe = logger.subscribe((entry) => {
      setEntries((prev) => [...prev.slice(-499), entry])
    })

    return unsubscribe
  }, [])

  // Get unique categories
  const categories = useMemo(() => {
    const cats = new Set(entries.map((e) => e.category))
    return ['all', ...Array.from(cats).sort()]
  }, [entries])

  // Filter entries
  const filteredEntries = useMemo(() => {
    return entries.filter((e) => {
      if (filter !== 'all' && e.level !== filter) return false
      if (categoryFilter !== 'all' && e.category !== categoryFilter) return false
      return true
    })
  }, [entries, filter, categoryFilter])

  // Count by level
  const counts = useMemo(() => {
    return {
      debug: entries.filter((e) => e.level === 'debug').length,
      info: entries.filter((e) => e.level === 'info').length,
      warn: entries.filter((e) => e.level === 'warn').length,
      error: entries.filter((e) => e.level === 'error').length,
    }
  }, [entries])

  const toggleExpanded = (index: number) => {
    setExpandedEntries((prev) => {
      const next = new Set(prev)
      if (next.has(index)) {
        next.delete(index)
      } else {
        next.add(index)
      }
      return next
    })
  }

  const handleClear = () => {
    logger.clear()
    setEntries([])
  }

  const handleDownload = () => {
    logger.download()
  }

  const getLevelIcon = (level: LogLevel) => {
    switch (level) {
      case 'error':
        return <AlertCircle className="w-4 h-4 text-red-500" />
      case 'warn':
        return <AlertTriangle className="w-4 h-4 text-yellow-500" />
      case 'info':
        return <Info className="w-4 h-4 text-blue-500" />
      case 'debug':
        return <Code className="w-4 h-4 text-muted-foreground" />
    }
  }

  const getLevelColor = (level: LogLevel) => {
    switch (level) {
      case 'error':
        return 'bg-red-500/10 border-red-500/20 text-red-600'
      case 'warn':
        return 'bg-yellow-500/10 border-yellow-500/20 text-yellow-600'
      case 'info':
        return 'bg-blue-500/10 border-blue-500/20 text-blue-600'
      case 'debug':
        return 'bg-muted border-border text-muted-foreground'
    }
  }

  const formatTimestamp = (timestamp: string) => {
    const date = new Date(timestamp)
    const timeStr = date.toLocaleTimeString('en-US', {
      hour12: false,
      hour: '2-digit',
      minute: '2-digit',
      second: '2-digit',
    })
    // Add milliseconds manually
    const ms = date.getMilliseconds().toString().padStart(3, '0')
    return `${timeStr}.${ms}`
  }

  if (!isOpen) return null

  return (
    <div className="fixed inset-0 z-50 flex items-end justify-center sm:items-center">
      {/* Backdrop */}
      <div className="fixed inset-0 bg-black/50" onClick={onClose} />

      {/* Panel */}
      <Card className="relative z-50 w-full max-w-4xl max-h-[80vh] m-4 flex flex-col">
        <CardHeader className="flex flex-row items-center justify-between pb-2">
          <CardTitle className="flex items-center gap-2">
            <Bug className="w-5 h-5" />
            Debug Console
            <span className="text-sm font-normal text-muted-foreground">
              ({entries.length} entries)
            </span>
          </CardTitle>
          <div className="flex items-center gap-2">
            <Button variant="outline" size="sm" onClick={handleDownload}>
              <Download className="w-4 h-4 mr-2" />
              Export
            </Button>
            <Button variant="outline" size="sm" onClick={handleClear}>
              <Trash2 className="w-4 h-4 mr-2" />
              Clear
            </Button>
            <Button variant="ghost" size="icon" onClick={onClose}>
              <X className="w-4 h-4" />
            </Button>
          </div>
        </CardHeader>

        <CardContent className="flex-1 overflow-hidden flex flex-col">
          {/* Filters */}
          <div className="flex flex-wrap gap-2 mb-4">
            {/* Level filters */}
            <div className="flex gap-1">
              <Button
                variant={filter === 'all' ? 'default' : 'outline'}
                size="sm"
                onClick={() => setFilter('all')}
              >
                All
              </Button>
              <Button
                variant={filter === 'error' ? 'default' : 'outline'}
                size="sm"
                onClick={() => setFilter('error')}
                className={filter !== 'error' && counts.error > 0 ? 'border-red-500/50' : ''}
              >
                Errors ({counts.error})
              </Button>
              <Button
                variant={filter === 'warn' ? 'default' : 'outline'}
                size="sm"
                onClick={() => setFilter('warn')}
                className={filter !== 'warn' && counts.warn > 0 ? 'border-yellow-500/50' : ''}
              >
                Warnings ({counts.warn})
              </Button>
              <Button
                variant={filter === 'info' ? 'default' : 'outline'}
                size="sm"
                onClick={() => setFilter('info')}
              >
                Info ({counts.info})
              </Button>
              <Button
                variant={filter === 'debug' ? 'default' : 'outline'}
                size="sm"
                onClick={() => setFilter('debug')}
              >
                Debug ({counts.debug})
              </Button>
            </div>

            {/* Category filter */}
            <select
              value={categoryFilter}
              onChange={(e) => setCategoryFilter(e.target.value)}
              className="h-9 px-3 rounded-sm border bg-background text-sm"
            >
              {categories.map((cat) => (
                <option key={cat} value={cat}>
                  {cat === 'all' ? 'All Categories' : cat}
                </option>
              ))}
            </select>
          </div>

          {/* Log entries */}
          <div className="flex-1 overflow-auto border rounded-sm bg-muted/30">
            {filteredEntries.length === 0 ? (
              <div className="flex items-center justify-center h-32 text-muted-foreground">
                No log entries
              </div>
            ) : (
              <div className="divide-y">
                {filteredEntries.map((entry, index) => {
                  const isExpanded = expandedEntries.has(index)
                  const hasData = entry.data && Object.keys(entry.data).length > 0

                  return (
                    <div
                      key={index}
                      className={cn(
                        'px-3 py-2 text-sm hover:bg-muted/50 transition-colors',
                        entry.level === 'error' && 'bg-red-500/5'
                      )}
                    >
                      <div
                        className="flex items-start gap-2 cursor-pointer"
                        onClick={() => hasData && toggleExpanded(index)}
                      >
                        {getLevelIcon(entry.level)}
                        <span className="text-xs text-muted-foreground font-mono whitespace-nowrap">
                          {formatTimestamp(entry.timestamp)}
                        </span>
                        <span
                          className={cn(
                            'text-xs px-1.5 py-0.5 rounded border',
                            getLevelColor(entry.level)
                          )}
                        >
                          {entry.category}
                        </span>
                        <span className="flex-1 font-mono text-xs">{entry.message}</span>
                        {hasData && (
                          <span className="text-muted-foreground">
                            {isExpanded ? (
                              <ChevronUp className="w-4 h-4" />
                            ) : (
                              <ChevronDown className="w-4 h-4" />
                            )}
                          </span>
                        )}
                      </div>

                      {isExpanded && hasData && (
                        <pre className="mt-2 ml-6 p-2 text-xs bg-muted rounded overflow-auto max-h-48">
                          {JSON.stringify(entry.data, null, 2)}
                        </pre>
                      )}

                      {isExpanded && entry.stack && (
                        <pre className="mt-2 ml-6 p-2 text-xs bg-red-500/10 text-red-600 rounded overflow-auto max-h-48">
                          {entry.stack}
                        </pre>
                      )}
                    </div>
                  )
                })}
              </div>
            )}
          </div>

          {/* Footer */}
          <div className="mt-2 text-xs text-muted-foreground">
            Tip: Press <kbd className="px-1 py-0.5 bg-muted rounded">Ctrl+Shift+D</kbd> to toggle
            debug panel. Logs are persisted across sessions.
          </div>
        </CardContent>
      </Card>
    </div>
  )
}

export default DebugPanel
