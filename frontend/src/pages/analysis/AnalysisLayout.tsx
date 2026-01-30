import { Outlet, NavLink, useSearchParams, useLocation } from 'react-router-dom'
import {
  BookOpen,
  Search,
  Hash,
  Grid3X3,
  Activity,
  LayoutDashboard,
} from 'lucide-react'
import { cn } from '@/lib/utils'
import { useAppStore } from '@/stores/appStore'

const NAV_ITEMS = [
  { path: '/analysis', label: 'Hub', icon: LayoutDashboard, exact: true },
  { path: '/analysis/vocabulary', label: 'Vocabulary', icon: BookOpen },
  { path: '/analysis/concordance', label: 'Concordance', icon: Search },
  { path: '/analysis/ngrams', label: 'N-grams', icon: Hash },
  { path: '/analysis/cooccurrence', label: 'Collocations', icon: Grid3X3 },
  { path: '/analysis/quality', label: 'Quality', icon: Activity },
]

export function AnalysisLayout() {
  const [searchParams] = useSearchParams()
  const location = useLocation()
  const { selectedAnalysisDataset } = useAppStore()

  // Preserve dataset and tool params in navigation
  const datasetParam = searchParams.get('dataset') || selectedAnalysisDataset
  const toolParam = searchParams.get('tool')

  const getPath = (basePath: string) => {
    const params = new URLSearchParams()
    if (datasetParam) params.set('dataset', datasetParam)
    // Preserve tool param only for hub
    if (basePath === '/analysis' && toolParam) params.set('tool', toolParam)
    const queryString = params.toString()
    return queryString ? `${basePath}?${queryString}` : basePath
  }

  // Check if we're on the hub page
  const isHubPage = location.pathname === '/analysis'

  return (
    <div className="flex flex-col h-full">
      {/* Sub-navigation - only show when not on hub (hub has its own tabs) */}
      {!isHubPage && (
        <div className="border-b bg-background/95 backdrop-blur supports-[backdrop-filter]:bg-background/60">
          <nav className="flex items-center gap-1 p-2 max-w-7xl mx-auto overflow-x-auto">
            {NAV_ITEMS.map((item) => {
              const Icon = item.icon
              return (
                <NavLink
                  key={item.path}
                  to={getPath(item.path)}
                  end={item.exact}
                  className={({ isActive }) =>
                    cn(
                      'flex items-center gap-2 px-3 py-1.5 text-sm font-medium transition-colors whitespace-nowrap border',
                      isActive
                        ? 'bg-primary text-primary-foreground border-primary'
                        : 'text-muted-foreground hover:text-foreground hover:bg-muted border-transparent'
                    )
                  }
                >
                  <Icon className="w-4 h-4" />
                  {item.label}
                </NavLink>
              )
            })}
          </nav>
        </div>
      )}

      {/* Page content */}
      <div className="flex-1 overflow-auto">
        <Outlet />
      </div>
    </div>
  )
}

export default AnalysisLayout
