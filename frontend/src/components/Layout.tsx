import { useState, useEffect, useCallback } from 'react'
import { NavLink, Outlet, useLocation, useNavigate } from 'react-router-dom'
import {
  Home,
  Database,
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
  Search,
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
  Plus,
  Play,
  Download,
  RefreshCw,
  X,
  type LucideIcon,
} from 'lucide-react'
import { useAppStore } from '@/stores/appStore'
import { cn } from '@/lib/utils'
import { Button } from './ui/Button'
import { Tooltip } from './ui/Tooltip'
import { ServerTerminal } from './common/ServerTerminal'
import { NotificationHistory } from './notifications/NotificationHistory'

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
    id: 'data',
    label: 'Data',
    icon: Database,
    defaultOpen: true,
    items: [
      { to: '/datasets', icon: Database, label: 'Datasets', shortcut: 'D' },
      { to: '/data', icon: FolderOpen, label: 'Local Files' },
    ],
  },
  {
    id: 'extract',
    label: 'Extract',
    icon: Upload,
    defaultOpen: true,
    items: [
      { to: '/extract', icon: Workflow, label: 'Pipeline', shortcut: 'E' },
      { to: '/extract/jobs', icon: ListChecks, label: 'Jobs' },
      { to: '/analysis/quality', icon: ShieldCheck, label: 'Quality' },
    ],
  },
  {
    id: 'viewer',
    label: 'Viewer',
    icon: Eye,
    defaultOpen: false,
    items: [
      { to: '/viewer', icon: Eye, label: 'Sample Viewer', shortcut: 'V' },
    ],
  },
  {
    id: 'analysis',
    label: 'Analysis',
    icon: BarChart3,
    defaultOpen: true,
    items: [
      { to: '/analysis/vocabulary', icon: BookOpen, label: 'Vocabulary' },
      { to: '/analysis/concordance', icon: FileSearch, label: 'Concordance' },
      { to: '/analysis/ngrams', icon: Hash, label: 'N-grams' },
      { to: '/analysis/cooccurrence', icon: Link2, label: 'Collocations' },
      { to: '/analysis/durations', icon: Clock, label: 'Durations' },
      { to: '/analysis/minimal-pairs', icon: GitCompare, label: 'Minimal Pairs' },
    ],
  },
  {
    id: 'search',
    label: 'Search',
    icon: Search,
    defaultOpen: false,
    items: [
      { to: '/search/similarity', icon: Search, label: 'Similarity', shortcut: 'S' },
    ],
  },
]

// ============================================================================
// Breadcrumb Mapping
// ============================================================================

const pathLabels: Record<string, string> = {
  '': 'Dashboard',
  'datasets': 'Datasets',
  'data': 'Local Files',
  'extract': 'Extract',
  'jobs': 'Jobs',
  'viewer': 'Viewer',
  'analysis': 'Analysis',
  'vocabulary': 'Vocabulary',
  'concordance': 'Concordance',
  'ngrams': 'N-grams',
  'cooccurrence': 'Collocations',
  'quality': 'Quality',
  'durations': 'Durations',
  'minimal-pairs': 'Minimal Pairs',
  'search': 'Search',
  'similarity': 'Similarity',
  'settings': 'Settings',
}

// ============================================================================
// Sub-components
// ============================================================================

function ApiStatusIndicator() {
  const { apiHealthStatus } = useAppStore()

  const isHealthy = apiHealthStatus?.status === 'healthy'
  const statusText = isHealthy ? 'API Connected' : 'API Disconnected'

  return (
    <Tooltip content={statusText} side="bottom">
      <div className="flex items-center gap-1.5 px-2 py-1 text-xs font-mono">
        {isHealthy ? (
          <>
            <CheckCircle className="w-3.5 h-3.5 text-green-500" />
            <span className="text-muted-foreground hidden sm:inline">Connected</span>
          </>
        ) : (
          <>
            <AlertCircle className="w-3.5 h-3.5 text-red-500" />
            <span className="text-muted-foreground hidden sm:inline">Disconnected</span>
          </>
        )}
      </div>
    </Tooltip>
  )
}

function CommandPaletteTrigger() {
  return (
    <Tooltip content="Command Palette" side="bottom">
      <button
        className={cn(
          'flex items-center gap-1.5 px-2 py-1 text-xs',
          'bg-muted/50 border border-border',
          'text-muted-foreground hover:text-foreground hover:bg-muted',
          'transition-colors'
        )}
        onClick={() => {
          // Trigger command palette - dispatch custom event
          window.dispatchEvent(new KeyboardEvent('keydown', { key: 'k', ctrlKey: true }))
        }}
      >
        <Command className="w-3.5 h-3.5" />
        <span className="hidden sm:inline">Search</span>
        <kbd className="ml-1 px-1 py-0.5 text-[10px] bg-background border border-border font-mono">
          Ctrl+K
        </kbd>
      </button>
    </Tooltip>
  )
}

// Workspace Context Indicator - shows what dataset/directory user is working with
function WorkspaceContextIndicator() {
  const { workspaceContext, dataSource, clearDataSource } = useAppStore()
  const navigate = useNavigate()

  // Determine current context from both workspace and data source
  const hasContext = workspaceContext.type !== 'none' || dataSource.type !== 'none'
  const contextName = workspaceContext.name || dataSource.datasetName || dataSource.rootPath?.split('/').pop() || ''
  const contextType = workspaceContext.type !== 'none' ? workspaceContext.type : dataSource.type === 'dataset' ? 'dataset' : dataSource.type === 'local' ? 'directory' : 'none'

  if (!hasContext) {
    return null
  }

  const handleClick = () => {
    if (contextType === 'dataset' && (workspaceContext.datasetId || dataSource.datasetId)) {
      navigate(`/datasets/${workspaceContext.datasetId || dataSource.datasetId}`)
    } else {
      navigate('/data')
    }
  }

  return (
    <div className="flex items-center gap-1.5">
      <button
        onClick={handleClick}
        className={cn(
          'flex items-center gap-1.5 px-2 py-1 text-xs',
          'bg-primary/10 border border-primary/30',
          'text-primary hover:bg-primary/20',
          'transition-colors max-w-40'
        )}
      >
        {contextType === 'dataset' ? (
          <Database className="w-3.5 h-3.5 flex-shrink-0" />
        ) : (
          <FolderOpen className="w-3.5 h-3.5 flex-shrink-0" />
        )}
        <span className="truncate font-medium">{contextName}</span>
      </button>
      <Tooltip content="Clear workspace">
        <button
          onClick={(e) => {
            e.stopPropagation()
            clearDataSource()
          }}
          className="p-1 text-muted-foreground hover:text-foreground transition-colors"
        >
          <X className="w-3 h-3" />
        </button>
      </Tooltip>
    </div>
  )
}

function QuickActionsToolbar() {
  const { activeExtractionJobs } = useAppStore()
  const runningJobs = activeExtractionJobs.filter(j => j.status === 'running').length

  return (
    <div className="flex items-center gap-1">
      <Tooltip content="New Extraction" side="bottom">
        <Button variant="ghost" size="icon" className="h-8 w-8">
          <Plus className="w-4 h-4" />
        </Button>
      </Tooltip>

      <Tooltip content="Run Pipeline" side="bottom">
        <Button variant="ghost" size="icon" className="h-8 w-8">
          <Play className="w-4 h-4" />
        </Button>
      </Tooltip>

      <Tooltip content="Export Data" side="bottom">
        <Button variant="ghost" size="icon" className="h-8 w-8">
          <Download className="w-4 h-4" />
        </Button>
      </Tooltip>

      <Tooltip content="Refresh" side="bottom">
        <Button variant="ghost" size="icon" className="h-8 w-8">
          <RefreshCw className="w-4 h-4" />
        </Button>
      </Tooltip>

      {runningJobs > 0 && (
        <div className="flex items-center gap-1.5 px-2 py-1 ml-2 bg-orange-500/10 border border-orange-500/20">
          <Activity className="w-3.5 h-3.5 text-orange-500 animate-pulse" />
          <span className="text-xs text-orange-500 font-medium">{runningJobs} running</span>
        </div>
      )}
    </div>
  )
}

function Breadcrumbs() {
  const location = useLocation()
  const pathSegments = location.pathname.split('/').filter(Boolean)

  if (pathSegments.length === 0) {
    return (
      <div className="flex items-center gap-1 text-xs text-muted-foreground">
        <Home className="w-3.5 h-3.5" />
        <span>/</span>
        <span className="text-foreground">Dashboard</span>
      </div>
    )
  }

  return (
    <div className="flex items-center gap-1 text-xs text-muted-foreground">
      <NavLink to="/" className="hover:text-foreground transition-colors">
        <Home className="w-3.5 h-3.5" />
      </NavLink>
      {pathSegments.map((segment, index) => {
        const path = '/' + pathSegments.slice(0, index + 1).join('/')
        const isLast = index === pathSegments.length - 1
        const label = pathLabels[segment] || segment

        return (
          <div key={path} className="flex items-center gap-1">
            <span>/</span>
            {isLast ? (
              <span className="text-foreground">{label}</span>
            ) : (
              <NavLink to={path} className="hover:text-foreground transition-colors">
                {label}
              </NavLink>
            )}
          </div>
        )
      })}
    </div>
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
                'flex items-center justify-center w-10 h-10 transition-colors',
                linkActive || isActive
                  ? 'bg-primary text-primary-foreground'
                  : 'text-muted-foreground hover:bg-muted hover:text-foreground'
              )
            }
          >
            <section.icon className="w-5 h-5" />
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
          'text-muted-foreground hover:text-foreground transition-colors',
          isActive && 'text-foreground'
        )}
      >
        <section.icon className="w-4 h-4 mr-2" />
        <span className="flex-1 text-left">{section.label}</span>
        {isOpen ? (
          <ChevronUp className="w-3.5 h-3.5" />
        ) : (
          <ChevronDown className="w-3.5 h-3.5" />
        )}
      </button>

      {/* Section items */}
      {isOpen && (
        <ul className="mt-1 space-y-0.5">
          {section.items.map((item) => (
            <li key={item.to}>
              <NavLink
                to={item.to}
                className={({ isActive }) =>
                  cn(
                    'flex items-center gap-2 px-3 py-1.5 ml-4 text-sm transition-colors',
                    'border-l-2',
                    isActive
                      ? 'border-primary bg-primary/10 text-foreground'
                      : 'border-transparent text-muted-foreground hover:bg-muted hover:text-foreground hover:border-muted-foreground/30'
                  )
                }
              >
                <item.icon className="w-4 h-4 flex-shrink-0" />
                <span className="flex-1">{item.label}</span>
                {item.shortcut && (
                  <kbd className="px-1 py-0.5 text-[10px] bg-muted border border-border font-mono">
                    {item.shortcut}
                  </kbd>
                )}
                {item.to === '/extract' && runningJobs > 0 && (
                  <span className="px-1.5 py-0.5 text-[10px] font-medium bg-orange-500 text-white">
                    {runningJobs}
                  </span>
                )}
              </NavLink>
            </li>
          ))}
        </ul>
      )}
    </div>
  )
}

// Sidebar workspace info - shows current context in sidebar
function SidebarWorkspaceInfo({ collapsed }: { collapsed: boolean }) {
  const { dataSource, recentItems, activeExtractionJobs } = useAppStore()
  const navigate = useNavigate()

  const hasContext = dataSource.type !== 'none'
  const completedJobs = activeExtractionJobs.filter(j => j.status === 'completed')
  const recentVideos = recentItems.filter(i => i.type === 'video').slice(0, 3)

  if (collapsed) {
    // Collapsed view - just show indicator
    if (!hasContext && recentVideos.length === 0) return null

    return (
      <div className="border-t border-border p-2 space-y-1">
        {hasContext && (
          <Tooltip content={dataSource.datasetName || dataSource.rootPath?.split('/').pop() || 'Current workspace'} side="right">
            <button
              onClick={() => navigate('/data')}
              className="flex items-center justify-center w-10 h-10 text-primary hover:bg-muted transition-colors"
            >
              {dataSource.type === 'dataset' ? (
                <Database className="w-5 h-5" />
              ) : (
                <FolderOpen className="w-5 h-5" />
              )}
            </button>
          </Tooltip>
        )}
      </div>
    )
  }

  // Full view
  if (!hasContext && recentVideos.length === 0 && completedJobs.length === 0) return null

  return (
    <div className="border-t border-border p-3 space-y-3">
      {/* Current workspace */}
      {hasContext && (
        <div>
          <div className="text-xs font-medium text-muted-foreground uppercase tracking-wide mb-2">
            Workspace
          </div>
          <button
            onClick={() => navigate('/data')}
            className="flex items-center gap-2 w-full p-2 bg-primary/5 border border-primary/20 hover:bg-primary/10 transition-colors text-left"
          >
            {dataSource.type === 'dataset' ? (
              <Database className="w-4 h-4 text-primary flex-shrink-0" />
            ) : (
              <FolderOpen className="w-4 h-4 text-primary flex-shrink-0" />
            )}
            <div className="flex-1 min-w-0">
              <p className="text-sm font-medium truncate">
                {dataSource.datasetName || dataSource.rootPath?.split('/').pop()}
              </p>
              <p className="text-xs text-muted-foreground">
                {dataSource.videos.length} videos
              </p>
            </div>
          </button>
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
      {recentVideos.length > 0 && !hasContext && (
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
          sidebarCollapsed ? 'w-14' : 'w-60'
        )}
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
        <nav className="flex-1 py-2 overflow-y-auto">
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
                className="flex items-center justify-center w-10 h-10 text-muted-foreground hover:bg-muted hover:text-foreground transition-colors"
              >
                {theme === 'dark' ? (
                  <Sun className="w-5 h-5" />
                ) : (
                  <Moon className="w-5 h-5" />
                )}
              </button>
            </Tooltip>
          ) : (
            <button
              onClick={toggleTheme}
              className="flex items-center gap-2 w-full px-3 py-2 text-sm text-muted-foreground hover:bg-muted hover:text-foreground transition-colors"
            >
              {theme === 'dark' ? (
                <Sun className="w-4 h-4 flex-shrink-0" />
              ) : (
                <Moon className="w-4 h-4 flex-shrink-0" />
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
                'text-muted-foreground hover:bg-muted hover:text-foreground transition-colors',
                sidebarCollapsed ? 'w-10' : ''
              )}
            >
              {sidebarCollapsed ? (
                <ChevronRight className="w-4 h-4" />
              ) : (
                <>
                  <ChevronLeft className="w-4 h-4" />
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
        <header className="h-12 border-b border-border bg-card flex items-center justify-between px-4">
          <div className="flex items-center gap-4">
            <WorkspaceContextIndicator />
            <div className="w-px h-6 bg-border" />
            <QuickActionsToolbar />
          </div>

          <div className="flex items-center gap-2">
            <CommandPaletteTrigger />
            <div className="w-px h-6 bg-border" />
            <NotificationHistory />
            <div className="w-px h-6 bg-border" />
            <ApiStatusIndicator />
          </div>
        </header>

        {/* Breadcrumb bar */}
        <div className="h-8 border-b border-border bg-muted/30 flex items-center px-4">
          <Breadcrumbs />
        </div>

        {/* Page content */}
        <main className="flex-1 overflow-hidden flex flex-col bg-background">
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
