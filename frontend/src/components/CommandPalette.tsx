import { useState, useEffect, useCallback, useRef, useMemo } from 'react'
import { useNavigate } from 'react-router-dom'
import {
  Home,
  Upload,
  Eye,
  BarChart3,
  Database,
  Settings,
  Search,
  Play,
  Download,
  Moon,
  Sun,
  BookOpen,
  Hash,
  GitBranch,
  Clock,
  FileText,
  Zap,
  Command,
  ArrowRight,
  X,
  Wrench,
  Scissors,
} from 'lucide-react'
import { useAppStore } from '@/stores/appStore'
import { cn } from '@/lib/utils'

// ============================================================================
// Types
// ============================================================================

type CommandCategory =
  | 'navigate'
  | 'actions'
  | 'tools'
  | 'recent'
  | 'settings'

interface CommandItem {
  id: string
  label: string
  description?: string
  category: CommandCategory
  icon: React.ComponentType<{ className?: string }>
  shortcut?: string
  keywords?: string[]
  action: () => void
  chainable?: {
    placeholder: string
    execute: (input: string) => void
  }
}

interface RecentItem {
  id: string
  type: 'dataset' | 'sample' | 'video'
  name: string
  path?: string
  timestamp: number
}

// ============================================================================
// Fuzzy Search
// ============================================================================

function fuzzyMatch(query: string, text: string): { match: boolean; score: number } {
  const queryLower = query.toLowerCase()
  const textLower = text.toLowerCase()

  // Exact match gets highest score
  if (textLower === queryLower) return { match: true, score: 100 }

  // Contains match
  if (textLower.includes(queryLower)) {
    const startBonus = textLower.startsWith(queryLower) ? 20 : 0
    return { match: true, score: 80 + startBonus }
  }

  // Fuzzy match - characters in order
  let queryIndex = 0
  let score = 0
  let lastMatchIndex = -1

  for (let i = 0; i < textLower.length && queryIndex < queryLower.length; i++) {
    if (textLower[i] === queryLower[queryIndex]) {
      // Bonus for consecutive matches
      if (lastMatchIndex === i - 1) {
        score += 10
      } else {
        score += 5
      }
      // Bonus for matching at word boundaries
      if (i === 0 || textLower[i - 1] === ' ' || textLower[i - 1] === '-' || textLower[i - 1] === '_') {
        score += 5
      }
      lastMatchIndex = i
      queryIndex++
    }
  }

  if (queryIndex === queryLower.length) {
    return { match: true, score }
  }

  return { match: false, score: 0 }
}

function searchCommands(commands: CommandItem[], query: string): CommandItem[] {
  if (!query.trim()) return commands

  const results: { command: CommandItem; score: number }[] = []

  for (const command of commands) {
    // Search label
    const labelMatch = fuzzyMatch(query, command.label)
    if (labelMatch.match) {
      results.push({ command, score: labelMatch.score + 10 })
      continue
    }

    // Search description
    if (command.description) {
      const descMatch = fuzzyMatch(query, command.description)
      if (descMatch.match) {
        results.push({ command, score: descMatch.score })
        continue
      }
    }

    // Search keywords
    if (command.keywords) {
      for (const keyword of command.keywords) {
        const keywordMatch = fuzzyMatch(query, keyword)
        if (keywordMatch.match) {
          results.push({ command, score: keywordMatch.score - 5 })
          break
        }
      }
    }
  }

  // Sort by score descending
  results.sort((a, b) => b.score - a.score)

  return results.map(r => r.command)
}

// ============================================================================
// Category Labels
// ============================================================================

const categoryLabels: Record<CommandCategory, string> = {
  navigate: 'Navigate',
  actions: 'Actions',
  tools: 'Tools',
  recent: 'Recent',
  settings: 'Settings',
}

const categoryOrder: CommandCategory[] = ['navigate', 'actions', 'tools', 'recent', 'settings']

// ============================================================================
// Command Palette Component
// ============================================================================

interface CommandPaletteProps {
  isOpen: boolean
  onClose: () => void
}

export function CommandPalette({ isOpen, onClose }: CommandPaletteProps) {
  const navigate = useNavigate()
  const {
    theme,
    toggleTheme,
    dataSource,
    selectedVideoFiles,
    setSelectedAnalysisDataset,
  } = useAppStore()

  const [query, setQuery] = useState('')
  const [selectedIndex, setSelectedIndex] = useState(0)
  const [chainMode, setChainMode] = useState<CommandItem | null>(null)
  const [chainInput, setChainInput] = useState('')

  const inputRef = useRef<HTMLInputElement>(null)
  const listRef = useRef<HTMLDivElement>(null)

  // Build recent items from store
  const recentItems = useMemo<RecentItem[]>(() => {
    const items: RecentItem[] = []

    // Add current dataset if set
    if (dataSource.type === 'dataset' && dataSource.datasetName) {
      items.push({
        id: `dataset-${dataSource.datasetId}`,
        type: 'dataset',
        name: dataSource.datasetName,
        timestamp: Date.now(),
      })
    }

    // Add selected videos
    selectedVideoFiles.slice(0, 3).forEach((video, index) => {
      items.push({
        id: `video-${index}`,
        type: 'video',
        name: video.name,
        path: video.path,
        timestamp: Date.now() - index * 1000,
      })
    })

    return items
  }, [dataSource, selectedVideoFiles])

  // Build commands list
  const commands = useMemo<CommandItem[]>(() => {
    const cmds: CommandItem[] = [
      // Navigate
      {
        id: 'nav-dashboard',
        label: 'Go to Dashboard',
        description: 'View overview and statistics',
        category: 'navigate',
        icon: Home,
        shortcut: 'G D',
        keywords: ['home', 'main', 'overview'],
        action: () => navigate('/'),
      },
      {
        id: 'nav-extract',
        label: 'Go to Extract',
        description: 'Extract pose features from videos',
        category: 'navigate',
        icon: Upload,
        shortcut: 'G E',
        keywords: ['pose', 'features', 'upload'],
        action: () => navigate('/extract'),
      },
      {
        id: 'nav-viewer',
        label: 'Go to Viewer',
        description: 'View and analyze pose data',
        category: 'navigate',
        icon: Eye,
        shortcut: 'G V',
        keywords: ['watch', 'see', 'video', 'pose'],
        action: () => navigate('/viewer'),
      },
      {
        id: 'nav-analysis',
        label: 'Go to Analysis',
        description: 'Linguistic analysis tools',
        category: 'navigate',
        icon: BarChart3,
        shortcut: 'G A',
        keywords: ['statistics', 'charts', 'metrics'],
        action: () => navigate('/analysis'),
      },
      {
        id: 'nav-datasets',
        label: 'Go to Datasets',
        description: 'Browse and manage datasets',
        category: 'navigate',
        icon: Database,
        shortcut: 'G B',
        keywords: ['data', 'browse', 'files'],
        action: () => navigate('/datasets'),
      },
      {
        id: 'nav-settings',
        label: 'Go to Settings',
        description: 'Configure application settings',
        category: 'navigate',
        icon: Settings,
        shortcut: 'G S',
        keywords: ['config', 'preferences', 'options'],
        action: () => navigate('/settings'),
      },
      {
        id: 'nav-tools',
        label: 'Go to Tools',
        description: 'Browse available tools',
        category: 'navigate',
        icon: Wrench,
        shortcut: 'G T',
        keywords: ['tools', 'utilities'],
        action: () => navigate('/tools'),
      },
      {
        id: 'nav-segmenter',
        label: 'Go to Segmenter',
        description: 'Segment videos and compare predictions',
        category: 'navigate',
        icon: Scissors,
        shortcut: 'T',
        keywords: ['segment', 'segmentation', 'boundaries', 'elan', 'annotation'],
        action: () => navigate('/segmenter'),
      },

      // Actions
      {
        id: 'action-extract',
        label: 'Start Extraction',
        description: 'Begin pose extraction on selected videos',
        category: 'actions',
        icon: Play,
        keywords: ['run', 'process', 'extract'],
        action: () => navigate('/extract'),
      },
      {
        id: 'action-search-similarity',
        label: 'Search Similarity',
        description: 'Find similar signs or poses',
        category: 'actions',
        icon: Search,
        keywords: ['find', 'similar', 'match'],
        action: () => navigate('/analysis'),
        chainable: {
          placeholder: 'Enter gloss to search...',
          execute: (input) => {
            // Navigate to analysis with pre-filled search
            navigate(`/analysis?search=${encodeURIComponent(input)}`)
          },
        },
      },
      {
        id: 'action-export',
        label: 'Export Data',
        description: 'Export current data to file',
        category: 'actions',
        icon: Download,
        keywords: ['save', 'download', 'export'],
        action: () => navigate('/data'),
      },
      {
        id: 'action-run-analysis',
        label: 'Run Analysis',
        description: 'Analyze current dataset',
        category: 'actions',
        icon: Zap,
        keywords: ['analyze', 'compute', 'process'],
        action: () => navigate('/analysis'),
      },

      // Tools
      {
        id: 'tool-concordance',
        label: 'Concordance',
        description: 'Search glosses in context',
        category: 'tools',
        icon: BookOpen,
        keywords: ['kwic', 'context', 'search'],
        action: () => navigate('/analysis/concordance'),
        chainable: {
          placeholder: 'Enter gloss to search in concordance...',
          execute: (input) => {
            navigate(`/analysis/concordance?gloss=${encodeURIComponent(input)}`)
          },
        },
      },
      {
        id: 'tool-ngrams',
        label: 'N-grams',
        description: 'Analyze sequential patterns',
        category: 'tools',
        icon: Hash,
        keywords: ['bigrams', 'trigrams', 'sequences', 'patterns'],
        action: () => navigate('/analysis/ngrams'),
      },
      {
        id: 'tool-cooccurrence',
        label: 'Co-occurrence',
        description: 'Analyze sign co-occurrence patterns',
        category: 'tools',
        icon: GitBranch,
        keywords: ['collocations', 'pairs', 'association'],
        action: () => navigate('/analysis/cooccurrence'),
      },
      {
        id: 'tool-vocabulary',
        label: 'Vocabulary',
        description: 'View vocabulary statistics',
        category: 'tools',
        icon: FileText,
        keywords: ['words', 'glosses', 'frequency'],
        action: () => navigate('/analysis/vocabulary'),
      },
      {
        id: 'tool-quality',
        label: 'Quality Metrics',
        description: 'Check pose extraction quality',
        category: 'tools',
        icon: BarChart3,
        keywords: ['confidence', 'detection', 'metrics'],
        action: () => navigate('/analysis/quality'),
      },

      // Settings
      {
        id: 'settings-theme',
        label: theme === 'dark' ? 'Switch to Light Mode' : 'Switch to Dark Mode',
        description: 'Toggle between light and dark theme',
        category: 'settings',
        icon: theme === 'dark' ? Sun : Moon,
        shortcut: 'T',
        keywords: ['dark', 'light', 'mode', 'appearance'],
        action: () => toggleTheme(),
      },
      {
        id: 'settings-open',
        label: 'Open Settings',
        description: 'Open settings page',
        category: 'settings',
        icon: Settings,
        shortcut: ',',
        keywords: ['configure', 'preferences'],
        action: () => navigate('/settings'),
      },
    ]

    // Add recent items as commands
    recentItems.forEach((item) => {
      cmds.push({
        id: `recent-${item.id}`,
        label: item.name,
        description: item.type === 'dataset'
          ? 'Recent dataset'
          : item.type === 'video'
            ? 'Recent video'
            : 'Recent sample',
        category: 'recent',
        icon: Clock,
        keywords: [item.type],
        action: () => {
          if (item.type === 'dataset') {
            setSelectedAnalysisDataset(item.name)
            navigate('/analysis')
          } else if (item.type === 'video') {
            navigate('/viewer')
          }
        },
      })
    })

    return cmds
  }, [navigate, theme, toggleTheme, recentItems, setSelectedAnalysisDataset])

  // Filter commands based on query
  const filteredCommands = useMemo(() => {
    return searchCommands(commands, query)
  }, [commands, query])

  // Group commands by category
  const groupedCommands = useMemo(() => {
    const groups: Record<CommandCategory, CommandItem[]> = {
      navigate: [],
      actions: [],
      tools: [],
      recent: [],
      settings: [],
    }

    filteredCommands.forEach((cmd) => {
      groups[cmd.category].push(cmd)
    })

    return groups
  }, [filteredCommands])

  // Flatten for keyboard navigation
  const flattenedCommands = useMemo(() => {
    const flattened: CommandItem[] = []
    categoryOrder.forEach((category) => {
      flattened.push(...groupedCommands[category])
    })
    return flattened
  }, [groupedCommands])

  // Reset state when closing
  useEffect(() => {
    if (!isOpen) {
      setQuery('')
      setSelectedIndex(0)
      setChainMode(null)
      setChainInput('')
    }
  }, [isOpen])

  // Focus input when opening
  useEffect(() => {
    if (isOpen && inputRef.current) {
      inputRef.current.focus()
    }
  }, [isOpen, chainMode])

  // Reset selection when query changes
  useEffect(() => {
    setSelectedIndex(0)
  }, [query])

  // Scroll selected item into view
  useEffect(() => {
    if (listRef.current && flattenedCommands.length > 0) {
      const selectedElement = listRef.current.querySelector(`[data-index="${selectedIndex}"]`)
      if (selectedElement) {
        selectedElement.scrollIntoView({ block: 'nearest' })
      }
    }
  }, [selectedIndex, flattenedCommands.length])

  // Execute selected command
  const executeCommand = useCallback((command: CommandItem) => {
    if (command.chainable) {
      setChainMode(command)
      setChainInput('')
    } else {
      command.action()
      onClose()
    }
  }, [onClose])

  // Execute chained command
  const executeChain = useCallback(() => {
    if (chainMode?.chainable && chainInput.trim()) {
      chainMode.chainable.execute(chainInput.trim())
      onClose()
    }
  }, [chainMode, chainInput, onClose])

  // Handle keyboard navigation
  const handleKeyDown = useCallback((e: React.KeyboardEvent) => {
    if (chainMode) {
      if (e.key === 'Escape') {
        e.preventDefault()
        setChainMode(null)
        setChainInput('')
      } else if (e.key === 'Enter' && chainInput.trim()) {
        e.preventDefault()
        executeChain()
      }
      return
    }

    switch (e.key) {
      case 'ArrowDown':
        e.preventDefault()
        setSelectedIndex((prev) =>
          prev < flattenedCommands.length - 1 ? prev + 1 : prev
        )
        break
      case 'ArrowUp':
        e.preventDefault()
        setSelectedIndex((prev) => (prev > 0 ? prev - 1 : prev))
        break
      case 'Enter':
        e.preventDefault()
        if (flattenedCommands[selectedIndex]) {
          executeCommand(flattenedCommands[selectedIndex])
        }
        break
      case 'Escape':
        e.preventDefault()
        onClose()
        break
      case 'Tab':
        e.preventDefault()
        if (e.shiftKey) {
          setSelectedIndex((prev) => (prev > 0 ? prev - 1 : prev))
        } else {
          setSelectedIndex((prev) =>
            prev < flattenedCommands.length - 1 ? prev + 1 : prev
          )
        }
        break
    }
  }, [flattenedCommands, selectedIndex, executeCommand, onClose, chainMode, chainInput, executeChain])

  if (!isOpen) return null

  // Calculate index within flattened array for each command
  let currentIndex = 0

  return (
    <div
      className="fixed inset-0 z-50 flex items-start justify-center pt-[15vh]"
      onClick={onClose}
    >
      {/* Backdrop */}
      <div className="absolute inset-0 bg-black/50 backdrop-blur-sm" />

      {/* Modal */}
      <div
        className={cn(
          'relative w-full max-w-xl bg-card border shadow-2xl',
          'rounded-sm overflow-hidden'
        )}
        onClick={(e) => e.stopPropagation()}
      >
        {/* Search input */}
        <div className="flex items-center gap-3 px-4 py-3 border-b">
          {chainMode ? (
            <>
              <ArrowRight className="w-5 h-5 text-muted-foreground" />
              <div className="flex items-center gap-2 text-sm text-muted-foreground">
                <chainMode.icon className="w-4 h-4" />
                <span>{chainMode.label}</span>
              </div>
              <input
                ref={inputRef}
                type="text"
                className={cn(
                  'flex-1 bg-transparent outline-none text-sm',
                  'placeholder:text-muted-foreground'
                )}
                placeholder={chainMode.chainable?.placeholder}
                value={chainInput}
                onChange={(e) => setChainInput(e.target.value)}
                onKeyDown={handleKeyDown}
              />
              <button
                className="p-1 hover:bg-muted rounded-sm"
                onClick={() => {
                  setChainMode(null)
                  setChainInput('')
                }}
              >
                <X className="w-4 h-4" />
              </button>
            </>
          ) : (
            <>
              <Command className="w-5 h-5 text-muted-foreground" />
              <input
                ref={inputRef}
                type="text"
                className={cn(
                  'flex-1 bg-transparent outline-none text-sm',
                  'placeholder:text-muted-foreground'
                )}
                placeholder="Type a command or search..."
                value={query}
                onChange={(e) => setQuery(e.target.value)}
                onKeyDown={handleKeyDown}
              />
              {query && (
                <button
                  className="p-1 hover:bg-muted rounded-sm"
                  onClick={() => setQuery('')}
                >
                  <X className="w-4 h-4" />
                </button>
              )}
            </>
          )}
        </div>

        {/* Results */}
        {!chainMode && (
          <div
            ref={listRef}
            className="max-h-[400px] overflow-y-auto py-2"
          >
            {flattenedCommands.length === 0 ? (
              <div className="px-4 py-8 text-center text-sm text-muted-foreground">
                No commands found
              </div>
            ) : (
              categoryOrder.map((category) => {
                const categoryCommands = groupedCommands[category]
                if (categoryCommands.length === 0) return null

                return (
                  <div key={category}>
                    {/* Category header */}
                    <div className="px-4 py-1.5 text-xs font-medium text-muted-foreground uppercase tracking-wider">
                      {categoryLabels[category]}
                    </div>

                    {/* Commands */}
                    {categoryCommands.map((command) => {
                      const index = currentIndex++
                      const isSelected = index === selectedIndex

                      return (
                        <button
                          key={command.id}
                          data-index={index}
                          className={cn(
                            'w-full flex items-center gap-3 px-4 py-2 text-left',
                            'transition-colors',
                            isSelected
                              ? 'bg-primary text-primary-foreground'
                              : 'hover:bg-muted'
                          )}
                          onClick={() => executeCommand(command)}
                          onMouseEnter={() => setSelectedIndex(index)}
                        >
                          <command.icon className={cn(
                            'w-4 h-4 flex-shrink-0',
                            isSelected ? '' : 'text-muted-foreground'
                          )} />

                          <div className="flex-1 min-w-0">
                            <div className="text-sm font-medium truncate">
                              {command.label}
                            </div>
                            {command.description && (
                              <div className={cn(
                                'text-xs truncate',
                                isSelected
                                  ? 'text-primary-foreground/70'
                                  : 'text-muted-foreground'
                              )}>
                                {command.description}
                              </div>
                            )}
                          </div>

                          {command.chainable && (
                            <ArrowRight className={cn(
                              'w-3 h-3 flex-shrink-0',
                              isSelected ? '' : 'text-muted-foreground'
                            )} />
                          )}

                          {command.shortcut && (
                            <kbd className={cn(
                              'flex items-center gap-1 px-1.5 py-0.5 text-xs font-mono rounded-sm',
                              isSelected
                                ? 'bg-primary-foreground/20'
                                : 'bg-muted text-muted-foreground'
                            )}>
                              {command.shortcut}
                            </kbd>
                          )}
                        </button>
                      )
                    })}
                  </div>
                )
              })
            )}
          </div>
        )}

        {/* Footer */}
        <div className="flex items-center justify-between px-4 py-2 border-t text-xs text-muted-foreground">
          <div className="flex items-center gap-4">
            <span className="flex items-center gap-1">
              <kbd className="px-1 py-0.5 bg-muted rounded-sm font-mono">Up</kbd>
              <kbd className="px-1 py-0.5 bg-muted rounded-sm font-mono">Down</kbd>
              to navigate
            </span>
            <span className="flex items-center gap-1">
              <kbd className="px-1 py-0.5 bg-muted rounded-sm font-mono">Enter</kbd>
              to select
            </span>
            <span className="flex items-center gap-1">
              <kbd className="px-1 py-0.5 bg-muted rounded-sm font-mono">Esc</kbd>
              to close
            </span>
          </div>
        </div>
      </div>
    </div>
  )
}

// ============================================================================
// Hook for opening command palette
// ============================================================================

export function useCommandPalette() {
  const [isOpen, setIsOpen] = useState(false)

  const open = useCallback(() => setIsOpen(true), [])
  const close = useCallback(() => setIsOpen(false), [])
  const toggle = useCallback(() => setIsOpen((prev) => !prev), [])

  // Global keyboard shortcut: Ctrl+K
  useEffect(() => {
    const handleKeyDown = (e: KeyboardEvent) => {
      if ((e.ctrlKey || e.metaKey) && e.key === 'k') {
        e.preventDefault()
        toggle()
      }
    }

    window.addEventListener('keydown', handleKeyDown)
    return () => window.removeEventListener('keydown', handleKeyDown)
  }, [toggle])

  return { isOpen, open, close, toggle }
}

export default CommandPalette
