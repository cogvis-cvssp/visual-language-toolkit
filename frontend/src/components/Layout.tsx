import { useEffect, useCallback, useState } from 'react'
import { NavLink, Outlet, useLocation, useNavigate } from 'react-router-dom'
import { useQuery } from '@tanstack/react-query'
import {
  Home,
  FolderOpen,
  Clapperboard,
  BookOpen,
  FileSearch,
  Hash,
  Link2,
  Clock,
  GitCompare,
  Settings,
  ChevronLeft,
  ChevronRight,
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
  ShieldCheck,
  BarChart3,
  type LucideIcon,
} from 'lucide-react'
import { useAppStore } from '@/stores/appStore'
import { useWorkspaceStore } from '@/stores/workspaceStore'
import { cn } from '@/lib/utils'
import { Tooltip } from './ui/Tooltip'
import { ServerTerminal } from './common/ServerTerminal'
import { NotificationHistory } from './notifications/NotificationHistory'
import { useOnlineStatus, useServerStatus } from '@/hooks'
import { JobDrawer, JobDrawerTrigger, useActiveJobCount } from './JobDrawer'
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

// ============================================================================
// Navigation Configuration - Flat list, no accordions
// ============================================================================

const primaryNav: NavItem[] = [
  { to: '/', icon: Home, label: 'Project', shortcut: 'H' },
  { to: '/annotate', icon: Clapperboard, label: 'Annotate', shortcut: 'A' },
]

const analysisNav: NavItem[] = [
  { to: '/analysis/vocabulary', icon: BookOpen, label: 'Vocabulary' },
  { to: '/analysis/concordance', icon: FileSearch, label: 'Concordance' },
  { to: '/analysis/ngrams', icon: Hash, label: 'N-grams' },
  { to: '/analysis/cooccurrence', icon: Link2, label: 'Collocations' },
  { to: '/analysis?tool=duration', icon: Clock, label: 'Durations' },
  { to: '/analysis?tool=minimal-pairs', icon: GitCompare, label: 'Minimal Pairs' },
  { to: '/analysis/quality', icon: ShieldCheck, label: 'Quality' },
  { to: '/analysis/embeddings', icon: Activity, label: 'Embeddings', badge: 'Beta' },
  { to: '/analysis/cross-dataset', icon: Layers, label: 'Cross-Dataset', badge: 'Beta' },
]

// ============================================================================
// Breadcrumb Mapping
// ============================================================================

const pathLabels: Record<string, string> = {
  '': 'Project',
  'annotate': 'Annotate',
  'analysis': 'Corpus Analysis',
  'vocabulary': 'Vocabulary',
  'concordance': 'Concordance',
  'ngrams': 'N-grams',
  'cooccurrence': 'Collocations',
  'embeddings': 'Embeddings',
  'quality': 'Quality',
  'durations': 'Durations',
  'minimal-pairs': 'Minimal Pairs',
  'cross-dataset': 'Cross-Dataset',
  'settings': 'Settings',
  // Legacy breadcrumb mappings (for redirects in transition)
  'datasets': 'Project',
  'studio': 'Annotate',
  'viewer': 'Annotate',
  'segmenter': 'Annotate',
  'process': 'Project',
  'extract': 'Project',
  'jobs': 'Project',
  'data': 'Project',
  'tools': 'Corpus Analysis',
}

// ============================================================================
// Sub-components
// ============================================================================

function ApiStatusIndicator() {
  const { data: health, isLoading, isError } = useQuery({
    queryKey: ['api-health-layout'],
    queryFn: api.healthCheck,
    refetchInterval: 60000,
    staleTime: 55000,
    retry: 2,
    refetchOnWindowFocus: false,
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

// Workspace Context Indicator - shows what workspace the user is working with
function WorkspaceContextIndicator() {
  const { workspaceContext, dataSource, clearDataSource } = useAppStore()
  const workspaceState = useWorkspaceStore()
  const navigate = useNavigate()

  const hasWorkspace = !!workspaceState.sourcePath
  const hasLegacyContext = workspaceContext.type !== 'none' || dataSource.type !== 'none'
  const hasContext = hasWorkspace || hasLegacyContext

  const contextName = hasWorkspace
    ? workspaceState.activeWorkspaceName || workspaceState.sourcePath!.split('/').pop() || 'Workspace'
    : workspaceContext.name || dataSource.datasetName || dataSource.rootPath?.split('/').pop() || ''

  if (!hasContext) {
    return null
  }

  const handleClick = () => {
    navigate('/')
  }

  const handleClear = (e: React.MouseEvent) => {
    e.stopPropagation()
    if (hasWorkspace) {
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
      <ol className="flex items-center gap-1 text-sm text-muted-foreground list-none m-0 p-0">
        <li className="flex items-center gap-1">
          <Home className="w-4 h-4" aria-hidden="true" />
          <span className="text-primary/40" aria-hidden="true">/</span>
          <span className="text-foreground font-medium" aria-current="page">Project</span>
        </li>
      </ol>
    )
  }

  return (
    <ol className="flex items-center gap-1 text-sm text-muted-foreground list-none m-0 p-0">
      <li className="flex items-center">
        <NavLink
          to="/"
          className="hover:text-foreground transition-colors focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-ring"
          aria-label="Home"
        >
          <Home className="w-4 h-4" aria-hidden="true" />
        </NavLink>
      </li>
      {pathSegments.map((segment, index) => {
        const path = '/' + pathSegments.slice(0, index + 1).join('/')
        const isLast = index === pathSegments.length - 1
        const label = pathLabels[segment] || segment

        return (
          <li key={path} className="flex items-center gap-1">
            <span className="text-primary/40" aria-hidden="true">/</span>
            {isLast ? (
              <span className="text-foreground font-medium" aria-current="page">{label}</span>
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

// Single nav item renderer (used for both primary and analysis items)
function NavItemLink({
  item,
  collapsed,
  indented = false,
}: {
  item: NavItem
  collapsed: boolean
  indented?: boolean
}) {
  const location = useLocation()

  // Check active state: handle query-param routes
  const [itemPath, itemQuery] = item.to.split('?')
  const isItemActive = itemQuery
    ? location.pathname === itemPath && location.search === `?${itemQuery}`
    : item.to === '/'
      ? location.pathname === '/'
      : location.pathname === item.to || location.pathname.startsWith(item.to + '/')

  if (collapsed) {
    return (
      <Tooltip content={item.label} side="right">
        <NavLink
          to={item.to}
          className={() =>
            cn(
              'flex items-center justify-center w-10 h-10 transition-colors focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-ring',
              isItemActive
                ? 'bg-primary text-primary-foreground'
                : 'text-muted-foreground hover:bg-muted hover:text-foreground'
            )
          }
          aria-label={item.label}
          aria-current={isItemActive ? 'page' : undefined}
        >
          <item.icon className="w-5 h-5" aria-hidden="true" />
        </NavLink>
      </Tooltip>
    )
  }

  return (
    <NavLink
      to={item.to}
      end={item.to === '/'}
      className={() =>
        cn(
          'flex items-center gap-3 py-2.5 text-sm transition-colors focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-ring',
          indented ? 'px-4 ml-4 border-l-2' : 'px-4',
          isItemActive
            ? indented
              ? 'border-primary bg-gradient-to-r from-primary/15 to-primary/5 text-foreground shadow-sm'
              : 'bg-gradient-to-r from-primary to-primary/90 text-background shadow-md'
            : indented
              ? 'border-transparent text-muted-foreground hover:bg-muted hover:text-foreground hover:border-muted-foreground/30'
              : 'text-muted-foreground hover:bg-muted hover:text-foreground'
        )
      }
      aria-current={isItemActive ? 'page' : undefined}
    >
      <item.icon className="w-[18px] h-[18px] flex-shrink-0" aria-hidden="true" />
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
    </NavLink>
  )
}

// Sidebar workspace badge - prominent workspace context above navigation
function SidebarWorkspaceBadge({ collapsed }: { collapsed: boolean }) {
  const workspaceState = useWorkspaceStore()
  const navigate = useNavigate()

  const hasWorkspace = !!workspaceState.sourcePath

  if (!hasWorkspace) return null

  const workspaceName = workspaceState.activeWorkspaceName || workspaceState.sourcePath!.split('/').pop() || 'Workspace'
  const videoCount = workspaceState.counts.videos || 0
  const matchedCount = workspaceState.counts.matched || 0

  if (collapsed) {
    return (
      <div className="px-2 py-2 border-b border-border">
        <Tooltip content={`${workspaceName} (${videoCount} videos)`} side="right">
          <button
            onClick={() => navigate('/')}
            className="flex items-center justify-center w-10 h-10 text-primary hover:bg-muted transition-colors"
          >
            <FolderOpen className="w-5 h-5" />
          </button>
        </Tooltip>
      </div>
    )
  }

  return (
    <div className="px-3 py-2 border-b border-border">
      <button
        onClick={() => navigate('/')}
        className="flex items-center gap-2 w-full p-2 bg-gradient-to-r from-primary/10 to-primary/5 border border-primary/25 hover:border-primary/40 shadow-sm transition-colors text-left"
      >
        <FolderOpen className="w-4 h-4 text-primary flex-shrink-0" />
        <div className="flex-1 min-w-0">
          <p className="text-sm font-medium truncate">{workspaceName}</p>
          <p className="text-xs text-muted-foreground">
            {videoCount} videos · {matchedCount} matched
          </p>
        </div>
      </button>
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
  } = useAppStore()

  // Keyboard shortcuts
  useEffect(() => {
    const handleKeyDown = (e: KeyboardEvent) => {
      if (e.ctrlKey && e.key === 'b') {
        e.preventDefault()
        setSidebarCollapsed(!sidebarCollapsed)
      }
    }

    window.addEventListener('keydown', handleKeyDown)
    return () => window.removeEventListener('keydown', handleKeyDown)
  }, [sidebarCollapsed, setSidebarCollapsed])

  const handleCollapse = useCallback(() => {
    setSidebarCollapsed(!sidebarCollapsed)
  }, [sidebarCollapsed, setSidebarCollapsed])

  // Job drawer state
  const [jobDrawerOpen, setJobDrawerOpen] = useState(false)
  const activeJobCount = useActiveJobCount()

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
        <div className="flex items-center h-14 px-3 border-b border-border bg-gradient-to-r from-primary/5 to-transparent">
          <div className="flex items-center gap-2">
            <div className="w-8 h-8 bg-gradient-to-br from-primary to-primary/70 flex items-center justify-center text-primary-foreground font-bold text-sm shadow-glow">
              VL
            </div>
            {!sidebarCollapsed && (
              <div className="flex flex-col">
                <span className="font-semibold text-sm leading-tight">VLTK</span>
                <span className="text-[10px] text-muted-foreground leading-tight">Research Observatory</span>
              </div>
            )}
          </div>
        </div>

        {/* Workspace badge - prominent, above navigation */}
        <SidebarWorkspaceBadge collapsed={sidebarCollapsed} />

        {/* Navigation - flat list */}
        <nav className="flex-1 py-2 overflow-y-auto" role="navigation" aria-label="Main navigation">
          {/* Primary nav items */}
          <div className="space-y-0.5 px-2">
            {primaryNav.map((item) => (
              <NavItemLink
                key={item.to}
                item={item}
                collapsed={sidebarCollapsed}
              />
            ))}
          </div>

          {/* Analysis section header + items */}
          <div className="mt-4">
            {!sidebarCollapsed && (
              <div className="px-4 mb-1">
                <span className="text-sm font-medium uppercase tracking-wider text-muted-foreground">
                  Corpus Analysis
                </span>
              </div>
            )}
            {sidebarCollapsed && (
              <div className="px-2 mb-1">
                <Tooltip content="Corpus Analysis" side="right">
                  <NavLink
                    to="/analysis"
                    className={({ isActive }) =>
                      cn(
                        'flex items-center justify-center w-10 h-10 transition-colors focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-ring',
                        isActive
                          ? 'bg-primary text-primary-foreground'
                          : 'text-muted-foreground hover:bg-muted hover:text-foreground'
                      )
                    }
                    aria-label="Corpus Analysis"
                  >
                    <BarChart3 className="w-5 h-5" aria-hidden="true" />
                  </NavLink>
                </Tooltip>
              </div>
            )}
            {!sidebarCollapsed && (
              <div className="space-y-0.5 px-2">
                {/* "All Tools..." link to the analysis hub */}
                <NavItemLink
                  item={{ to: '/analysis', icon: BarChart3, label: 'All Tools...' }}
                  collapsed={false}
                  indented
                />
                {analysisNav.map((item) => (
                  <NavItemLink
                    key={item.to}
                    item={item}
                    collapsed={false}
                    indented
                  />
                ))}
              </div>
            )}
          </div>
        </nav>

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
              onClick={handleCollapse}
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
        <header className="h-16 border-b border-border bg-gradient-to-b from-card/80 to-card/50 backdrop-blur-sm shadow-sm flex items-center justify-between px-6">
          <div className="flex items-center gap-4">
            <WorkspaceContextIndicator />
            <Breadcrumbs />
          </div>

          <div className="flex items-center gap-2">
            <ConnectionStatus />
            <CommandPaletteTrigger />
            <div className="w-px h-6 bg-border" />
            <JobDrawerTrigger onClick={() => setJobDrawerOpen(true)} activeCount={activeJobCount} />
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

      {/* Job Drawer - slide-out from right */}
      <JobDrawer open={jobDrawerOpen} onClose={() => setJobDrawerOpen(false)} />
    </div>
  )
}
