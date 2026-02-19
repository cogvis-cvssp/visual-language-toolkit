import { Outlet, NavLink } from 'react-router-dom'
import {
  BookOpen,
  Search,
  Hash,
  Grid3X3,
  Layers,
  Clock,
  Scale,
  ArrowRight,
  Timer,
  Users,
  Hand,
  Eye,
  Theater,
  Braces,
  Network,
} from 'lucide-react'
import { cn } from '@/lib/utils'

const NAV_ITEMS = [
  { path: '/analysis/vocabulary', label: 'Vocabulary', icon: BookOpen },
  { path: '/analysis/concordance', label: 'Concordance', icon: Search },
  { path: '/analysis/multi-tier', label: 'Multi-Tier', icon: Layers },
  { path: '/analysis/ngrams', label: 'N-grams', icon: Hash },
  { path: '/analysis/cooccurrence', label: 'Collocations', icon: Grid3X3 },
  { path: '/analysis/richness', label: 'Richness', icon: Scale },
  { path: '/analysis/transitions', label: 'Transitions', icon: ArrowRight },
  { path: '/analysis/fluency', label: 'Fluency', icon: Timer },
  { path: '/analysis/durations', label: 'Durations', icon: Clock },
  { path: '/analysis/nonmanual', label: 'Non-Manual', icon: Eye },
  { path: '/analysis/constructed-action', label: 'CA', icon: Theater },
  { path: '/analysis/clauses', label: 'Clauses', icon: Braces },
  { path: '/analysis/semantics', label: 'Semantics', icon: Network },
  { path: '/analysis/signers', label: 'Signers', icon: Users },
  { path: '/analysis/handedness', label: 'Handedness', icon: Hand },
  { path: '/analysis/cross-workspace', label: 'Cross-WS', icon: Layers },
]

export function AnalysisLayout() {
  return (
    <div className="flex flex-col h-full">
      <div className="border-b bg-background/95 backdrop-blur supports-[backdrop-filter]:bg-background/60">
        <nav className="flex items-center gap-1 p-2 max-w-7xl mx-auto overflow-x-auto">
          {NAV_ITEMS.map((item) => {
            const Icon = item.icon
            return (
              <NavLink
                key={item.path}
                to={item.path}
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

      <div className="flex-1 overflow-auto">
        <Outlet />
      </div>
    </div>
  )
}

export default AnalysisLayout
