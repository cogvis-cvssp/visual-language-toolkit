import { useState, useEffect, useCallback } from 'react'
import { NavLink, Outlet, useLocation, useNavigate } from 'react-router-dom'
import { useQuery } from '@tanstack/react-query'
import {
  Home,
  FolderOpen,
  Upload,
  Workflow,
  ListChecks,
  ShieldCheck,
  Eye,
  BarChart3,
  BookOpen,
  FileSearch,
  Hash,
  Link2,
  Clock,
  GitCompare,
  Settings,
  ChevronLeft,
  ChevronRight,
  ChevronDown,
  ChevronUp,
  Moon,
  Sun,
  Command,
  Activity,
  AlertCircle,
  CheckCircle,
  X,
  Loader2,
  Layers,
  WifiOff,
  ServerOff,
  Users,
  Hand,
  Wrench,
  Scissors,
  type LucideIcon,
} from 'lucide-react'
import { useAppStore } from '@/stores/appStore'
import { useWorkspaceStore } from '@/stores/workspaceStore'
import { cn } from '@/lib/utils'
import { Tooltip } from './ui/Tooltip'
import { ServerTerminal } from './common/ServerTerminal'
import { NotificationHistory } from './notifications/NotificationHistory'
import { useOnlineStatus, useServerStatus } from '@/hooks'
import * as api from '@/api'

// ============================================================================
// Types
// ============================================================================

interface NavItem {
  to: string
  icon: LucideIcon
  label: string
  shortcut?: string
  badge?: number | string
}

interface NavSection {
  id: string
  label: string
  icon: LucideIcon
  items: NavItem[]
  defaultOpen?: boolean
}

// ============================================================================
// Navigation Configuration
// ============================================================================

const navSections: NavSection[] = [
  {
    id: 'browse',
    label: 'Browse',
    icon: FolderOpen,
    defaultOpen: true,
    items: [
      { to: '/datasets', icon: FolderOpen, label: 'Workspace', shortcut: 'W' },
      { to: '/viewer', icon: Eye, label: 'Sample Viewer', shortcut: 'V' },
    ],
  },
  {
    id: 'process',
    label: 'Process',
    icon: Upload,
    defaultOpen: true,
    items: [
      { to: '/extract', icon: Workflow, label: 'Extract Features', shortcut: 'E' },
      { to: '/jobs', icon: ListChecks, label: 'Jobs' },
      { to: '/data', icon: FolderOpen, label: 'Local Files' },
    ],
  },
  {
    id: 'tools',
    label: 'Tools',
    icon: Wrench,
    defaultOpen: true,
    items: [
      { to: '/tools', icon: Wrench, label: 'All Tools' },
      { to: '/segmenter', icon: Scissors, label: 'Segmenter', shortcut: 'T', badge: 'Beta' },
    ],
  },
  {
    id: 'analyze',
    label: 'Analyze',
    icon: BarChart3,
    defaultOpen: false, // Collapsed by default to reduce cognitive load
    items: [
      { to: '/analysis/vocabulary', icon: BookOpen, label: 'Vocabulary' },
      { to: '/analysis/concordance', icon: FileSearch, label: 'Concordance' },
      { to: '/analysis/ngrams', icon: Hash, label: 'N-grams' },
      { to: '/analysis/cooccurrence', icon: Link2, label: 'Collocations' },
      { to: '/analysis?tool=duration', icon: Clock, label: 'Durations' },
      { to: '/analysis?tool=minimal-pairs', icon: GitCompare, label: 'Minimal Pairs' },
      { to: '/analysis/quality', icon: ShieldCheck, label: 'Quality' },
      { to: '/analysis/embeddings', icon: Activity, label: 'Embeddings', badge: 'Beta' },
      { to: '/analysis/cross-dataset', icon: Layers, label: 'Cross-Dataset', badge: 'Beta' },
      { to: '/analysis/reliability', icon: Users, label: 'Reliability', badge: 'Soon' },
      { to: '/analysis/non-manual', icon: Eye, label: 'Non-Manual', badge: 'Soon' },
      { to: '/analysis/phonology', icon: Hand, label: 'Phonology', badge: 'Soon' },
    ],
  },
]

// ============================================================================
// Breadcrumb Mapping
// ============================================================================

const pathLabels: Record<string, string> = {
  '': 'Dashboard',
  'datasets': 'Workspace',
  'annotations': 'Annotations',
  'data': 'Local Files',
  'extract': 'Extract Features',
  'jobs': 'Jobs',
  'viewer': 'Viewer',
  'tools': 'Tools',
  'segmenter': 'Segmenter',
  'analysis': 'Analysis',
  'vocabulary': 'Vocabulary',
  'concordance': 'Concordance',
  'ngrams': 'N-grams',
  'cooccurrence': 'Collocations',
  'embeddings': 'Embeddings',
  'quality': 'Quality',
  'durations': 'Durations',
  'minimal-pairs': 'Minimal Pairs',
  'cross-dataset': 'Cross-Dataset',
  'reliability': 'Reliability',
  'non-manual': 'Non-Manual',
  'phonology': 'Phonology',
  'settings': 'Settings',
}

// ============================================================================
// Sub-components
// ============================================================================

function ApiStatusIndicator() {
  const { data: health, isLoading, isError } = useQuery({
    queryKey: ['api-health-layout'],
    queryFn: api.healthCheck,
    refetchInterval: 60000, // Check every 60 seconds (reduced from 30s)
    staleTime: 55000,
    retry: 2,
    refetchOnWindowFocus: false, // Don't refetch when window regains focus
  })

  const isHealthy = !isError && health?.status === 'healthy'
  const statusText = isLoading
    ? 'Checking API...'
    : isHealthy
    ? 'API Connected'
    : 'API Disconnected'

  return (
    <Tooltip content={statusText} side="bottom">
      <div
        className="flex items-center gap-1.5 px-2 py-1 text-xs font-mono"
        role="status"
        aria-live="polite"
        aria-label={statusText}
      >
        {isLoading ? (
          <>
            <Loader2 className="w-3.5 h-3.5 text-muted-foreground animate-spin" aria-hidden="true" />
            <span className="text-muted-foreground hidden sm:inline">Checking...</span>
          </>
        ) : isHealthy ? (
          <>
            <CheckCircle className="w-3.5 h-3.5 text-green-500" aria-hidden="true" />
            <span className="text-muted-foreground hidden sm:inline">Connected</span>
          </>
        ) : (
          <>
            <AlertCircle className="w-3.5 h-3.5 text-red-500" aria-hidden="true" />
            <span className="text-muted-foreground hidden sm:inline">Disconnected</span>
          </>
        )}
      </div>
    </Tooltip>
  )
}

/**
 * Connection status indicator showing offline/server unavailable states
 * Only displays when there's a connection issue
 */
function ConnectionStatus() {
  const isOnline = useOnlineStatus()
  const { isServerUp } = useServerStatus()

  if (!isOnline) {
    return (
      <Tooltip content="No internet connection" side="bottom">
        <div
          className="flex items-center gap-2 px-3 py-1.5 text-xs bg-destructive/10 border border-destructive/30"
          role="alert"
          aria-live="assertive"
        >
          <WifiOff className="w-4 h-4 text-destructive" aria-hidden="true" />
          <span className="text-destructive font-medium">Offline</span>
        </div>
      </Tooltip>
    )
  }

  if (!isServerUp) {
    return (
      <Tooltip content="Cannot connect to backend server" side="bottom">
        <div
          className="flex items-center gap-2 px-3 py-1.5 text-xs bg-yellow-500/10 border border-yellow-500/30"
          role="alert"
          aria-live="polite"
        >
          <ServerOff className="w-4 h-4 text-yellow-600" aria-hidden="true" />
          <span className="text-yellow-600 font-medium">Server unavailable</span>
        </div>
      </Tooltip>
    )
  }

  // Don't show anything when connection is healthy
  return null
}

function CommandPaletteTrigger() {
  return (
    <Tooltip content="Command Palette" side="bottom">
      <button
        className={cn(
          'flex items-center gap-1.5 px-2 py-1 text-xs',
          'bg-muted/50 border border-border',
          'text-muted-foreground hover:text-foreground hover:bg-muted',
          'transition-colors focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-ring'
        )}
        onClick={() => {
          // Trigger command palette - dispatch custom event
          window.dispatchEvent(new KeyboardEvent('keydown', { key: 'k', ctrlKey: true }))
        }}
        aria-label="Open command palette (Ctrl+K)"
        aria-keyshortcuts="Control+k"
      >
        <Command className="w-3.5 h-3.5" aria-hidden="true" />
        <span className="hidden sm:inline">Search</span>
        <kbd className="ml-1 px-1 py-0.5 text-[10px] bg-background border border-border font-mono" aria-hidden="true">
          Ctrl+K
        </kbd>
      </button>
    </Tooltip>
  )
}

// Workspace Context Indicator - shows what dataset/directory user is working with
function WorkspaceContextIndicator() {
  const { workspaceContext, dataSource, clearDataSource } = useAppStore()
  const workspaceState = useWorkspaceStore()
  const navigate = useNavigate()

  // Prefer workspace store path over old dataSource context
  const hasWorkspace = !!workspaceState.sourcePath
  const hasLegacyContext = workspaceContext.type !== 'none' || dataSource.type !== 'none'
  const hasContext = hasWorkspace || hasLegacyContext

  // Derive display name: workspace store takes priority
  const contextName = hasWorkspace
    ? workspaceState.sourcePath!.split('/').pop() || 'Workspace'
    : workspaceContext.name || dataSource.datasetName || dataSource.rootPath?.split('/').pop() || ''

  if (!hasContext) {
    return null
  }

  const handleClick = () => {
    navigate('/datasets')
  }

  const handleClear = (e: React.MouseEvent) => {
    e.stopPropagation()
    if (hasWorkspace) {
      // Clear workspace store
      useWorkspaceStore.getState().clearWorkspace()
    }
    clearDataSource()
  }

  return (
    <div className="flex items-center gap-1.5" role="region" aria-label="Current workspace">
      <button
        onClick={handleClick}
        className={cn(
          'flex items-center gap-1.5 px-2 py-1 text-xs',
          'bg-primary/10 border border-primary/30',
          'text-primary hover:bg-primary/20',
          'transition-colors max-w-40 focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-ring'
        )}
        aria-label={`Current workspace: ${contextName}. Click to view details.`}
      >
        <FolderOpen className="w-3.5 h-3.5 flex-shrink-0" aria-hidden="true" />
        <span className="truncate font-medium">{contextName}</span>
        {hasWorkspace && workspaceState.counts.videos > 0 && (
          <span className="text-[10px] text-primary/70 font-mono">{workspaceState.counts.videos}</span>
        )}
      </button>
      <Tooltip content="Clear workspace">
        <button
          onClick={handleClear}
          className="p-1 text-muted-foreground hover:text-foreground transition-colors focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-ring"
          aria-label="Clear current workspace"
        >
          <X className="w-3 h-3" aria-hidden="true" />
        </button>
      </Tooltip>
    </div>
  )
}


function Breadcrumbs() {
  const location = useLocation()
  const pathSegments = location.pathname.split('/').filter(Boolean)

  if (pathSegments.length === 0) {
    return (
      <ol className="flex items-center gap-1 text-xs text-muted-foreground list-none m-0 p-0">
        <li className="flex items-center gap-1">
          <Home className="w-3.5 h-3.5" aria-hidden="true" />
          <span aria-hidden="true">/</span>
          <span className="text-foreground" aria-current="page">Dashboard</span>
        </li>
      </ol>
    )
  }

  return (
    <ol className="flex items-center gap-1 text-xs text-muted-foreground list-none m-0 p-0">
      <li className="flex items-center">
        <NavLink
          to="/"
          className="hover:text-foreground transition-colors focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-ring"
          aria-label="Home"
        >
          <Home className="w-3.5 h-3.5" aria-hidden="true" />
        </NavLink>
      </li>
      {pathSegments.map((segment, index) => {
        const path = '/' + pathSegments.slice(0, index + 1).join('/')
        const isLast = index === pathSegments.length - 1
        const label = pathLabels[segment] || segment

        return (
          <li key={path} className="flex items-center gap-1">
            <span aria-hidden="true">/</span>
            {isLast ? (
              <span className="text-foreground" aria-current="page">{label}</span>
            ) : (
              <NavLink
                to={path}
                className="hover:text-foreground transition-colors focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-ring"
              >
                {label}
              </NavLink>
            )}
          </li>
        )
      })}
    </ol>
  )
}

interface NavSectionComponentProps {
  section: NavSection
  collapsed: boolean
  isOpen: boolean
  onToggle: () => void
  runningJobs: number
}

function NavSectionComponent({
  section,
  collapsed,
  isOpen,
  onToggle,
  runningJobs
}: NavSectionComponentProps) {
  const location = useLocation()
  const isActive = section.items.some(item =>
    location.pathname === item.to || location.pathname.startsWith(item.to + '/')
  )
  const sectionId = `nav-section-${section.id}`

  if (collapsed) {
    // In collapsed mode, show section icon that links to first item
    const firstItem = section.items[0]
    return (
      <div className="px-2 mb-1">
        <Tooltip content={section.label} side="right">
          <NavLink
            to={firstItem.to}
            className={({ isActive: linkActive }) =>
              cn(
                'flex items-center justify-center w-10 h-10 transition-colors focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-ring',
                linkActive || isActive
                  ? 'bg-primary text-primary-foreground'
                  : 'text-muted-foreground hover:bg-muted hover:text-foreground'
              )
            }
            aria-label={section.label}
            aria-current={isActive ? 'true' : undefined}
          >
            <section.icon className="w-5 h-5" aria-hidden="true" />
          </NavLink>
        </Tooltip>
      </div>
    )
  }

  return (
    <div className="mb-1">
      {/* Section header */}
      <button
        onClick={onToggle}
        className={cn(
          'flex items-center w-full px-3 py-2 text-xs font-medium uppercase tracking-wider',
          'text-muted-foreground hover:text-foreground transition-colors focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-ring',
          isActive && 'text-foreground'
        )}
        aria-expanded={isOpen}
        aria-controls={sectionId}
      >
        <section.icon className="w-4 h-4 mr-2" aria-hidden="true" />
        <span className="flex-1 text-left">{section.label}</span>
        {isOpen ? (
          <ChevronUp className="w-3.5 h-3.5" aria-hidden="true" />
        ) : (
          <ChevronDown className="w-3.5 h-3.5" aria-hidden="true" />
        )}
      </button>

      {/* Section items */}
      {isOpen && (
        <ul id={sectionId} className="mt-1 space-y-0.5" role="list">
          {section.items.map((item) => {
            const isItemActive = location.pathname === item.to || location.pathname.startsWith(item.to + '/')
            return (
              <li key={item.to}>
                <NavLink
                  to={item.to}
                  className={({ isActive }) =>
                    cn(
                      'flex items-center gap-2 px-3 py-2 ml-4 text-sm transition-colors focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-ring',
                      'border-l-2',
                      isActive
                        ? 'border-primary bg-primary/10 text-foreground'
                        : 'border-transparent text-muted-foreground hover:bg-muted hover:text-foreground hover:border-muted-foreground/30'
                    )
                  }
                  aria-current={isItemActive ? 'page' : undefined}
                >
                  <item.icon className="w-4 h-4 flex-shrink-0" aria-hidden="true" />
                  <span className="flex-1">{item.label}</span>
                  {item.badge && (
                    <span
                      className={cn(
                        'px-1.5 py-0.5 text-[10px] font-medium',
                        item.badge === 'Beta' && 'bg-amber-500/20 text-amber-500',
                        item.badge === 'Soon' && 'bg-muted text-muted-foreground',
                        typeof item.badge === 'number' && 'bg-orange-500 text-white'
                      )}
                    >
                      {item.badge}
                    </span>
                  )}
                  {item.shortcut && !item.badge && (
                    <kbd className="px-1 py-0.5 text-[10px] bg-muted border border-border font-mono" aria-hidden="true">
                      {item.shortcut}
                    </kbd>
                  )}
                  {item.to === '/extract' && runningJobs > 0 && !item.badge && (
                    <span
                      className="px-1.5 py-0.5 text-[10px] font-medium bg-orange-500 text-white"
                      aria-label={`${runningJobs} running jobs`}
                    >
                      {runningJobs}
                    </span>
                  )}
                </NavLink>
              </li>
            )
          })}
        </ul>
      )}
    </div>
  )
}

// Sidebar workspace info - shows current context in sidebar
function SidebarWorkspaceInfo({ collapsed }: { collapsed: boolean }) {
  const { recentItems, activeExtractionJobs } = useAppStore()
  const workspaceState = useWorkspaceStore()
  const navigate = useNavigate()

  const hasWorkspace = !!workspaceState.sourcePath
  const completedJobs = activeExtractionJobs.filter(j => j.status === 'completed')
  const recentVideos = recentItems.filter(i => i.type === 'video').slice(0, 3)

  if (collapsed) {
    // Collapsed view - just show indicator
    if (!hasWorkspace && recentVideos.length === 0) return null

    return (
      <div className="border-t border-border p-2 space-y-1">
        {hasWorkspace && (
          <Tooltip content={workspaceState.sourcePath!.split('/').pop() || 'Workspace'} side="right">
            <button
              onClick={() => navigate('/datasets')}
              className="flex items-center justify-center w-10 h-10 text-primary hover:bg-muted transition-colors"
            >
              <FolderOpen className="w-5 h-5" />
            </button>
          </Tooltip>
        )}
      </div>
    )
  }

  // Full view
  if (!hasWorkspace && recentVideos.length === 0 && completedJobs.length === 0) return null

  return (
    <div className="border-t border-border p-3 space-y-3">
      {/* Current workspace */}
      {hasWorkspace && (
        <div>
          <div className="text-xs font-medium text-muted-foreground uppercase tracking-wide mb-2">
            Workspace
          </div>
          <button
            onClick={() => navigate('/datasets')}
            className="flex items-center gap-2 w-full p-2 bg-primary/5 border border-primary/20 hover:bg-primary/10 transition-colors text-left"
          >
            <FolderOpen className="w-4 h-4 text-primary flex-shrink-0" />
            <div className="flex-1 min-w-0">
              <p className="text-sm font-medium truncate">
                {workspaceState.sourcePath!.split('/').pop()}
              </p>
              <p className="text-xs text-muted-foreground">
                {workspaceState.counts.videos || 0} videos · {workspaceState.counts.matched || 0} matched
              </p>
            </div>
          </button>
          {/* Rescan button */}
          {workspaceState.sourcePath && (
            <button
              onClick={() => {
                useWorkspaceStore.getState().rescan()
              }}
              className="flex items-center gap-1.5 w-full mt-1.5 px-2 py-1.5 text-xs text-muted-foreground hover:text-foreground hover:bg-muted transition-colors text-left"
              disabled={workspaceState.isScanning}
            >
              <Loader2 className={cn('w-3 h-3', workspaceState.isScanning && 'animate-spin')} />
              <span>{workspaceState.isScanning ? 'Scanning...' : 'Rescan'}</span>
            </button>
          )}
        </div>
      )}

      {/* Recent extractions ready to view */}
      {completedJobs.length > 0 && (
        <div>
          <div className="text-xs font-medium text-muted-foreground uppercase tracking-wide mb-2">
            Ready to View
          </div>
          <div className="space-y-1">
            {completedJobs.slice(0, 2).map((job) => (
              <button
                key={job.job_id}
                onClick={() => navigate(`/jobs/${job.job_id}`)}
                className="flex items-center gap-2 w-full p-2 bg-green-500/5 border border-green-500/20 hover:bg-green-500/10 transition-colors text-left"
              >
                <CheckCircle className="w-4 h-4 text-green-500 flex-shrink-0" />
                <div className="flex-1 min-w-0">
                  <p className="text-xs font-medium truncate">
                    {job.job_id.slice(0, 8)}
                  </p>
                  <p className="text-xs text-muted-foreground">
                    {job.successful.length} videos
                  </p>
                </div>
              </button>
            ))}
          </div>
        </div>
      )}

      {/* Recent videos */}
      {recentVideos.length > 0 && !hasWorkspace && (
        <div>
          <div className="text-xs font-medium text-muted-foreground uppercase tracking-wide mb-2">
            Recent
          </div>
          <div className="space-y-1">
            {recentVideos.map((item) => (
              <button
                key={item.path}
                onClick={() => navigate('/viewer')}
                className="flex items-center gap-2 w-full p-1.5 hover:bg-muted transition-colors text-left"
              >
                <Eye className="w-3.5 h-3.5 text-muted-foreground flex-shrink-0" />
                <span className="text-xs truncate">{item.name}</span>
              </button>
            ))}
          </div>
        </div>
      )}
    </div>
  )
}

// ============================================================================
// Main Layout Component
// ============================================================================

export function Layout() {
  const {
    sidebarCollapsed,
    setSidebarCollapsed,
    theme,
    toggleTheme,
    activeExtractionJobs,
  } = useAppStore()

  const runningJobs = activeExtractionJobs.filter(j => j.status === 'running').length

  // Track which sections are open
  const [openSections, setOpenSections] = useState<Record<string, boolean>>(() => {
    const initial: Record<string, boolean> = {}
    navSections.forEach(section => {
      initial[section.id] = section.defaultOpen ?? false
    })
    return initial
  })

  const toggleSection = useCallback((sectionId: string) => {
    setOpenSections(prev => ({
      ...prev,
      [sectionId]: !prev[sectionId]
    }))
  }, [])

  // Keyboard shortcuts
  useEffect(() => {
    const handleKeyDown = (e: KeyboardEvent) => {
      // Toggle sidebar with Ctrl+B
      if (e.ctrlKey && e.key === 'b') {
        e.preventDefault()
        setSidebarCollapsed(!sidebarCollapsed)
      }
    }

    window.addEventListener('keydown', handleKeyDown)
    return () => window.removeEventListener('keydown', handleKeyDown)
  }, [sidebarCollapsed, setSidebarCollapsed])

  return (
    <div className={cn('flex h-screen bg-background', theme)}>
      {/* Sidebar */}
      <aside
        className={cn(
          'flex flex-col bg-card border-r border-border transition-all duration-200',
          sidebarCollapsed ? 'w-16' : 'w-64'
        )}
        role="complementary"
        aria-label="Sidebar navigation"
      >
        {/* Logo */}
        <div className="flex items-center h-12 px-3 border-b border-border">
          <div className="flex items-center gap-2">
            <div className="w-8 h-8 bg-primary flex items-center justify-center text-primary-foreground font-bold text-sm">
              VL
            </div>
            {!sidebarCollapsed && (
              <div className="flex flex-col">
                <span className="font-semibold text-sm leading-tight">VLTK</span>
                <span className="text-[10px] text-muted-foreground leading-tight">Research Toolkit</span>
              </div>
            )}
          </div>
        </div>

        {/* Dashboard link */}
        <div className="p-2 border-b border-border">
          {sidebarCollapsed ? (
            <Tooltip content="Dashboard (H)" side="right">
              <NavLink
                to="/"
                className={({ isActive }) =>
                  cn(
                    'flex items-center justify-center w-10 h-10 transition-colors',
                    isActive
                      ? 'bg-primary text-primary-foreground'
                      : 'text-muted-foreground hover:bg-muted hover:text-foreground'
                  )
                }
              >
                <Home className="w-5 h-5" />
              </NavLink>
            </Tooltip>
          ) : (
            <NavLink
              to="/"
              className={({ isActive }) =>
                cn(
                  'flex items-center gap-2 px-3 py-2 text-sm transition-colors',
                  isActive
                    ? 'bg-primary text-primary-foreground'
                    : 'text-muted-foreground hover:bg-muted hover:text-foreground'
                )
              }
            >
              <Home className="w-4 h-4 flex-shrink-0" />
              <span className="flex-1">Dashboard</span>
              <kbd className="px-1 py-0.5 text-[10px] bg-muted border border-border font-mono">
                H
              </kbd>
            </NavLink>
          )}
        </div>

        {/* Navigation sections */}
        <nav className="flex-1 py-2 overflow-y-auto" role="navigation" aria-label="Main navigation">
          {navSections.map((section) => (
            <NavSectionComponent
              key={section.id}
              section={section}
              collapsed={sidebarCollapsed}
              isOpen={openSections[section.id]}
              onToggle={() => toggleSection(section.id)}
              runningJobs={runningJobs}
            />
          ))}
        </nav>

        {/* Workspace quick info in sidebar */}
        <SidebarWorkspaceInfo collapsed={sidebarCollapsed} />

        {/* Bottom section */}
        <div className="border-t border-border p-2 space-y-1">
          {/* Settings */}
          {sidebarCollapsed ? (
            <Tooltip content="Settings" side="right">
              <NavLink
                to="/settings"
                className={({ isActive }) =>
                  cn(
                    'flex items-center justify-center w-10 h-10 transition-colors',
                    isActive
                      ? 'bg-primary text-primary-foreground'
                      : 'text-muted-foreground hover:bg-muted hover:text-foreground'
                  )
                }
              >
                <Settings className="w-5 h-5" />
              </NavLink>
            </Tooltip>
          ) : (
            <NavLink
              to="/settings"
              className={({ isActive }) =>
                cn(
                  'flex items-center gap-2 px-3 py-2 text-sm transition-colors',
                  isActive
                    ? 'bg-primary text-primary-foreground'
                    : 'text-muted-foreground hover:bg-muted hover:text-foreground'
                )
              }
            >
              <Settings className="w-4 h-4 flex-shrink-0" />
              <span>Settings</span>
            </NavLink>
          )}

          {/* Theme toggle */}
          {sidebarCollapsed ? (
            <Tooltip content={theme === 'dark' ? 'Light Mode' : 'Dark Mode'} side="right">
              <button
                onClick={toggleTheme}
                className="flex items-center justify-center w-10 h-10 text-muted-foreground hover:bg-muted hover:text-foreground transition-colors focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-ring"
                aria-label={theme === 'dark' ? 'Switch to light mode' : 'Switch to dark mode'}
              >
                {theme === 'dark' ? (
                  <Sun className="w-5 h-5" aria-hidden="true" />
                ) : (
                  <Moon className="w-5 h-5" aria-hidden="true" />
                )}
              </button>
            </Tooltip>
          ) : (
            <button
              onClick={toggleTheme}
              className="flex items-center gap-2 w-full px-3 py-2 text-sm text-muted-foreground hover:bg-muted hover:text-foreground transition-colors focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-ring"
              aria-label={theme === 'dark' ? 'Switch to light mode' : 'Switch to dark mode'}
            >
              {theme === 'dark' ? (
                <Sun className="w-4 h-4 flex-shrink-0" aria-hidden="true" />
              ) : (
                <Moon className="w-4 h-4 flex-shrink-0" aria-hidden="true" />
              )}
              <span>{theme === 'dark' ? 'Light Mode' : 'Dark Mode'}</span>
            </button>
          )}

          {/* Collapse toggle */}
          <Tooltip content={sidebarCollapsed ? 'Expand (Ctrl+B)' : 'Collapse (Ctrl+B)'} side="right">
            <button
              onClick={() => setSidebarCollapsed(!sidebarCollapsed)}
              className={cn(
                'flex items-center justify-center w-full h-8',
                'text-muted-foreground hover:bg-muted hover:text-foreground transition-colors focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-ring',
                sidebarCollapsed ? 'w-10' : ''
              )}
              aria-label={sidebarCollapsed ? 'Expand sidebar (Ctrl+B)' : 'Collapse sidebar (Ctrl+B)'}
              aria-expanded={!sidebarCollapsed}
              aria-keyshortcuts="Control+b"
            >
              {sidebarCollapsed ? (
                <ChevronRight className="w-4 h-4" aria-hidden="true" />
              ) : (
                <>
                  <ChevronLeft className="w-4 h-4" aria-hidden="true" />
                  <span className="ml-2 text-xs">Collapse</span>
                </>
              )}
            </button>
          </Tooltip>
        </div>
      </aside>

      {/* Main content area */}
      <div className="flex-1 flex flex-col overflow-hidden">
        {/* Header */}
        <header className="h-14 border-b border-border bg-card flex items-center justify-between px-6">
          <div className="flex items-center gap-4">
            <WorkspaceContextIndicator />
            <Breadcrumbs />
          </div>

          <div className="flex items-center gap-2">
            <ConnectionStatus />
            <CommandPaletteTrigger />
            <div className="w-px h-6 bg-border" />
            <NotificationHistory />
            <div className="w-px h-6 bg-border" />
            <ApiStatusIndicator />
          </div>
        </header>

        {/* Page content */}
        <main className="flex-1 overflow-hidden flex flex-col bg-background" role="main" aria-label="Main content">
          <div className="flex-1 overflow-auto">
            <Outlet />
          </div>
          {/* Server Terminal at bottom */}
          <ServerTerminal />
        </main>
      </div>
    </div>
  )
}
