/**
 * Comprehensive logging system for SLTK Frontend
 *
 * Provides structured logging with different levels, context, and optional
 * persistence to help with debugging and development.
 */

export type LogLevel = 'debug' | 'info' | 'warn' | 'error'

export interface LogEntry {
  timestamp: string
  level: LogLevel
  category: string
  message: string
  data?: Record<string, unknown>
  stack?: string
}

export interface LoggerConfig {
  /** Minimum level to log (default: 'info' in production, 'debug' in development) */
  minLevel: LogLevel
  /** Maximum entries to keep in memory (default: 500) */
  maxEntries: number
  /** Whether to persist logs to localStorage (default: true) */
  persist: boolean
  /** Whether to output to console (default: true) */
  consoleOutput: boolean
  /** Storage key for persisted logs */
  storageKey: string
}

const LOG_LEVELS: Record<LogLevel, number> = {
  debug: 0,
  info: 1,
  warn: 2,
  error: 3,
}

// Check if we're in development mode (Vite sets this)
// eslint-disable-next-line @typescript-eslint/no-explicit-any
const isDev = typeof import.meta !== 'undefined' && (import.meta as any).env?.DEV === true

const DEFAULT_CONFIG: LoggerConfig = {
  minLevel: isDev ? 'debug' : 'info',
  maxEntries: 500,
  persist: true,
  consoleOutput: true,
  storageKey: 'sltk_logs',
}

class Logger {
  private config: LoggerConfig
  private entries: LogEntry[] = []
  private listeners: Set<(entry: LogEntry) => void> = new Set()

  constructor(config: Partial<LoggerConfig> = {}) {
    this.config = { ...DEFAULT_CONFIG, ...config }
    this.loadFromStorage()
  }

  private loadFromStorage() {
    if (!this.config.persist) return

    try {
      const stored = localStorage.getItem(this.config.storageKey)
      if (stored) {
        const parsed = JSON.parse(stored)
        if (Array.isArray(parsed)) {
          // Only keep recent entries on load
          this.entries = parsed.slice(-100)
        }
      }
    } catch {
      // Ignore storage errors
    }
  }

  private saveToStorage() {
    if (!this.config.persist) return

    try {
      // Only persist last 100 entries
      const toStore = this.entries.slice(-100)
      localStorage.setItem(this.config.storageKey, JSON.stringify(toStore))
    } catch {
      // Ignore storage errors
    }
  }

  private shouldLog(level: LogLevel): boolean {
    return LOG_LEVELS[level] >= LOG_LEVELS[this.config.minLevel]
  }

  private formatForConsole(entry: LogEntry): string {
    const prefix = `[${entry.timestamp}] [${entry.level.toUpperCase()}] [${entry.category}]`
    return `${prefix} ${entry.message}`
  }

  private log(level: LogLevel, category: string, message: string, data?: Record<string, unknown>) {
    if (!this.shouldLog(level)) return

    const entry: LogEntry = {
      timestamp: new Date().toISOString(),
      level,
      category,
      message,
      data,
    }

    // Capture stack trace for errors
    if (level === 'error' && data?.error instanceof Error) {
      entry.stack = data.error.stack
    }

    // Add to entries
    this.entries.push(entry)

    // Trim if exceeds max
    if (this.entries.length > this.config.maxEntries) {
      this.entries = this.entries.slice(-this.config.maxEntries)
    }

    // Console output
    if (this.config.consoleOutput) {
      const formatted = this.formatForConsole(entry)
      const consoleMethod = level === 'error' ? console.error :
                           level === 'warn' ? console.warn :
                           level === 'debug' ? console.debug :
                           console.log

      if (data && Object.keys(data).length > 0) {
        consoleMethod(formatted, data)
      } else {
        consoleMethod(formatted)
      }
    }

    // Persist
    this.saveToStorage()

    // Notify listeners
    this.listeners.forEach(listener => {
      try {
        listener(entry)
      } catch {
        // Ignore listener errors
      }
    })
  }

  /**
   * Log a debug message (development only by default)
   */
  debug(category: string, message: string, data?: Record<string, unknown>) {
    this.log('debug', category, message, data)
  }

  /**
   * Log an info message
   */
  info(category: string, message: string, data?: Record<string, unknown>) {
    this.log('info', category, message, data)
  }

  /**
   * Log a warning message
   */
  warn(category: string, message: string, data?: Record<string, unknown>) {
    this.log('warn', category, message, data)
  }

  /**
   * Log an error message
   */
  error(category: string, message: string, data?: Record<string, unknown>) {
    this.log('error', category, message, data)
  }

  /**
   * Get all log entries
   */
  getEntries(): LogEntry[] {
    return [...this.entries]
  }

  /**
   * Get entries filtered by level
   */
  getEntriesByLevel(level: LogLevel): LogEntry[] {
    return this.entries.filter(e => e.level === level)
  }

  /**
   * Get entries filtered by category
   */
  getEntriesByCategory(category: string): LogEntry[] {
    return this.entries.filter(e => e.category === category)
  }

  /**
   * Clear all log entries
   */
  clear() {
    this.entries = []
    if (this.config.persist) {
      localStorage.removeItem(this.config.storageKey)
    }
  }

  /**
   * Subscribe to new log entries
   */
  subscribe(listener: (entry: LogEntry) => void): () => void {
    this.listeners.add(listener)
    return () => this.listeners.delete(listener)
  }

  /**
   * Export logs as JSON string
   */
  export(): string {
    return JSON.stringify(this.entries, null, 2)
  }

  /**
   * Download logs as a JSON file
   */
  download() {
    const blob = new Blob([this.export()], { type: 'application/json' })
    const url = URL.createObjectURL(blob)
    const a = document.createElement('a')
    a.href = url
    a.download = `sltk_logs_${new Date().toISOString().split('T')[0]}.json`
    a.click()
    URL.revokeObjectURL(url)
  }

  /**
   * Update logger configuration
   */
  configure(config: Partial<LoggerConfig>) {
    this.config = { ...this.config, ...config }
  }
}

// Create singleton logger instance
export const logger = new Logger()

// Convenience category-specific loggers
export const apiLogger = {
  request: (endpoint: string, method: string, data?: Record<string, unknown>) =>
    logger.debug('API', `${method} ${endpoint}`, data),
  response: (endpoint: string, status: number, data?: Record<string, unknown>) =>
    logger.debug('API', `Response ${status} from ${endpoint}`, data),
  error: (endpoint: string, error: Error, data?: Record<string, unknown>) =>
    logger.error('API', `Failed: ${endpoint} - ${error.message}`, { ...data, error }),
}

export const viewerLogger = {
  load: (source: string, data?: Record<string, unknown>) =>
    logger.info('Viewer', `Loading: ${source}`, data),
  playback: (event: string, data?: Record<string, unknown>) =>
    logger.debug('Viewer', `Playback: ${event}`, data),
  error: (message: string, error?: Error) =>
    logger.error('Viewer', message, error ? { error } : undefined),
}

export const analysisLogger = {
  start: (type: string, params: Record<string, unknown>) =>
    logger.info('Analysis', `Starting ${type} analysis`, params),
  complete: (type: string, results: Record<string, unknown>) =>
    logger.info('Analysis', `Completed ${type} analysis`, results),
  error: (type: string, error: Error) =>
    logger.error('Analysis', `Failed ${type} analysis: ${error.message}`, { error }),
}

export const extractionLogger = {
  start: (jobId: string, config: Record<string, unknown>) =>
    logger.info('Extraction', `Starting job ${jobId}`, config),
  progress: (jobId: string, progress: number, stage?: string) =>
    logger.debug('Extraction', `Job ${jobId}: ${progress}% - ${stage || 'processing'}`, { progress, stage }),
  complete: (jobId: string, results: Record<string, unknown>) =>
    logger.info('Extraction', `Completed job ${jobId}`, results),
  error: (jobId: string, error: Error) =>
    logger.error('Extraction', `Failed job ${jobId}: ${error.message}`, { error }),
}

export const navigationLogger = {
  navigate: (path: string, data?: Record<string, unknown>) =>
    logger.debug('Navigation', `Navigating to ${path}`, data),
  search: (params: Record<string, unknown>) =>
    logger.debug('Navigation', 'Search params changed', params),
}

// Add to window for debugging in development
if (isDev) {
  (window as Window & { sltkLogger?: Logger }).sltkLogger = logger
}

export default logger
