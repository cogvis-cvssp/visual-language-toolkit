import { useState, useDeferredValue, useCallback } from 'react'
import { useNavigate } from 'react-router-dom'
import {
  Search,
  FileText,
  Type,
  User,
  Tag,
  Eye,
  BookOpen,
  Loader2,
} from 'lucide-react'
import { Input } from '@/components/ui/Input'
import { cn } from '@/lib/utils'
import { useUniversalSearch } from '@/hooks/useCorpus'
import { useActiveWorkspaceName } from '@/components/WorkspaceDatasetSelector'
import { useAppStore } from '@/stores/appStore'
import { useWorkspaceStore } from '@/stores/workspaceStore'
import type {
  SearchResultFile,
  SearchResultGloss,
  SearchResultSigner,
  SearchResultMetadata,
} from '@/types'

interface SearchPanelProps {
  compact?: boolean
  className?: string
}

export function SearchPanel({ compact, className }: SearchPanelProps) {
  const [rawQuery, setRawQuery] = useState('')
  const deferredQuery = useDeferredValue(rawQuery)
  const workspace = useActiveWorkspaceName()
  const { data, isFetching } = useUniversalSearch(deferredQuery, workspace ?? undefined)
  const navigate = useNavigate()
  const { loadInViewer } = useAppStore()
  const { matches } = useWorkspaceStore()

  const hasResults =
    data &&
    (data.files.length > 0 ||
      data.glosses.length > 0 ||
      data.signers.length > 0 ||
      data.metadata.length > 0)

  const showResults = deferredQuery.trim().length >= 2 && hasResults

  const handleFileOpen = useCallback(
    (file: SearchResultFile) => {
      const match = matches.find(
        (m) => m.video.path.includes(file.stem) || m.elan?.path === file.path
      )
      if (match) {
        loadInViewer(match.video.path, match.elan?.path)
      }
      navigate('/viewer')
      if (compact) setRawQuery('')
    },
    [matches, loadInViewer, navigate, compact]
  )

  const handleGlossExplore = useCallback(
    (gloss: string) => {
      navigate(`/explore?q=${encodeURIComponent(gloss)}`)
      if (compact) setRawQuery('')
    },
    [navigate, compact]
  )

  const handleGlossConcordance = useCallback(
    (gloss: string) => {
      navigate(`/analysis/concordance?target=${encodeURIComponent(gloss)}`)
      if (compact) setRawQuery('')
    },
    [navigate, compact]
  )

  const handleSignerFilter = useCallback(
    (participant: string) => {
      navigate(`/explore?signer=${encodeURIComponent(participant)}`)
      if (compact) setRawQuery('')
    },
    [navigate, compact]
  )

  if (compact) {
    return (
      <div className={cn('relative', className)}>
        <div className="relative">
          <Search className="absolute left-2.5 top-1/2 -translate-y-1/2 w-3.5 h-3.5 text-muted-foreground" />
          <Input
            value={rawQuery}
            onChange={(e) => setRawQuery(e.target.value)}
            placeholder="Search..."
            className="pl-8 h-8 text-xs"
          />
          {isFetching && (
            <Loader2 className="absolute right-2.5 top-1/2 -translate-y-1/2 w-3 h-3 animate-spin text-muted-foreground" />
          )}
        </div>
        {showResults && (
          <div className="absolute top-full left-0 right-0 mt-1 bg-background border shadow-lg z-50 max-h-64 overflow-auto rounded-sm">
            <CompactResults
              data={data}
              onFileOpen={handleFileOpen}
              onGlossExplore={handleGlossExplore}
              onSignerFilter={handleSignerFilter}
            />
          </div>
        )}
      </div>
    )
  }

  return (
    <div className={cn('space-y-3', className)}>
      <div className="relative">
        <Search className="absolute left-3 top-1/2 -translate-y-1/2 w-4 h-4 text-muted-foreground" />
        <Input
          value={rawQuery}
          onChange={(e) => setRawQuery(e.target.value)}
          placeholder="Search files, glosses, signers, metadata..."
          className="pl-10 font-mono"
        />
        {isFetching && (
          <Loader2 className="absolute right-3 top-1/2 -translate-y-1/2 w-4 h-4 animate-spin text-muted-foreground" />
        )}
      </div>

      {showResults && (
        <div className="border rounded-md bg-card divide-y overflow-hidden">
          {data.files.length > 0 && (
            <ResultSection icon={FileText} title="Files" count={data.files.length}>
              {data.files.map((f) => (
                <FileResultRow key={f.file_id} file={f} onOpen={handleFileOpen} />
              ))}
            </ResultSection>
          )}
          {data.glosses.length > 0 && (
            <ResultSection icon={Type} title="Glosses" count={data.glosses.length}>
              {data.glosses.map((g) => (
                <GlossResultRow
                  key={g.gloss}
                  gloss={g}
                  onExplore={handleGlossExplore}
                  onConcordance={handleGlossConcordance}
                />
              ))}
            </ResultSection>
          )}
          {data.signers.length > 0 && (
            <ResultSection icon={User} title="Signers" count={data.signers.length}>
              {data.signers.map((s) => (
                <SignerResultRow key={s.participant} signer={s} onFilter={handleSignerFilter} />
              ))}
            </ResultSection>
          )}
          {data.metadata.length > 0 && (
            <ResultSection icon={Tag} title="Metadata" count={data.metadata.length}>
              {data.metadata.map((m) => (
                <MetadataResultRow key={`${m.key}-${m.value}`} meta={m} />
              ))}
            </ResultSection>
          )}
        </div>
      )}

      {deferredQuery.trim().length >= 2 && !hasResults && !isFetching && (
        <p className="text-sm text-muted-foreground text-center py-4">
          No results for "{deferredQuery}"
        </p>
      )}
    </div>
  )
}

// ---------------------------------------------------------------------------
// Section wrapper
// ---------------------------------------------------------------------------

function ResultSection({
  icon: Icon,
  title,
  count,
  children,
}: {
  icon: React.ComponentType<{ className?: string }>
  title: string
  count: number
  children: React.ReactNode
}) {
  return (
    <div>
      <div className="flex items-center gap-2 px-3 py-1.5 bg-muted/30 text-xs font-medium text-muted-foreground uppercase tracking-wider">
        <Icon className="w-3.5 h-3.5" />
        {title}
        <span className="ml-auto font-mono">{count}</span>
      </div>
      <div className="divide-y divide-border/50">{children}</div>
    </div>
  )
}

// ---------------------------------------------------------------------------
// Row components
// ---------------------------------------------------------------------------

function FileResultRow({
  file,
  onOpen,
}: {
  file: SearchResultFile
  onOpen: (f: SearchResultFile) => void
}) {
  return (
    <div className="flex items-center gap-2 px-3 py-2 hover:bg-muted/30 group">
      <div className="flex-1 min-w-0">
        <p className="font-mono text-sm truncate">{file.name}</p>
        <p className="text-xs text-muted-foreground">
          {file.segment_count} segments
          {file.signers.length > 0 && <> &middot; {file.signers.join(', ')}</>}
        </p>
      </div>
      <button
        onClick={() => onOpen(file)}
        className="text-xs px-2 py-1 border rounded hover:bg-primary/10 hover:border-primary/30 transition-colors flex items-center gap-1 shrink-0 opacity-0 group-hover:opacity-100"
      >
        <Eye className="w-3 h-3" />
        Viewer
      </button>
    </div>
  )
}

function GlossResultRow({
  gloss,
  onExplore,
  onConcordance,
}: {
  gloss: SearchResultGloss
  onExplore: (g: string) => void
  onConcordance: (g: string) => void
}) {
  return (
    <div className="flex items-center gap-2 px-3 py-2 hover:bg-muted/30 group">
      <div className="flex-1 min-w-0">
        <p className="font-mono text-sm font-medium">{gloss.gloss}</p>
        <p className="text-xs text-muted-foreground">
          {gloss.count} occ. in {gloss.file_count} file{gloss.file_count !== 1 ? 's' : ''}
        </p>
      </div>
      <div className="flex items-center gap-1 shrink-0 opacity-0 group-hover:opacity-100">
        <button
          onClick={() => onExplore(gloss.gloss)}
          className="text-xs px-2 py-1 border rounded hover:bg-primary/10 hover:border-primary/30 transition-colors flex items-center gap-1"
        >
          <Search className="w-3 h-3" />
          Explore
        </button>
        <button
          onClick={() => onConcordance(gloss.gloss)}
          className="text-xs px-2 py-1 border rounded hover:bg-primary/10 hover:border-primary/30 transition-colors flex items-center gap-1"
        >
          <BookOpen className="w-3 h-3" />
          KWIC
        </button>
      </div>
    </div>
  )
}

function SignerResultRow({
  signer,
  onFilter,
}: {
  signer: SearchResultSigner
  onFilter: (p: string) => void
}) {
  return (
    <div className="flex items-center gap-2 px-3 py-2 hover:bg-muted/30 group">
      <div className="flex-1 min-w-0">
        <p className="font-mono text-sm">{signer.participant}</p>
        <p className="text-xs text-muted-foreground">
          {signer.file_count} file{signer.file_count !== 1 ? 's' : ''} &middot;{' '}
          {signer.segment_count} segments
        </p>
      </div>
      <button
        onClick={() => onFilter(signer.participant)}
        className="text-xs px-2 py-1 border rounded hover:bg-primary/10 hover:border-primary/30 transition-colors flex items-center gap-1 shrink-0 opacity-0 group-hover:opacity-100"
      >
        <User className="w-3 h-3" />
        Filter
      </button>
    </div>
  )
}

function MetadataResultRow({ meta }: { meta: SearchResultMetadata }) {
  return (
    <div className="flex items-center gap-2 px-3 py-2 hover:bg-muted/30">
      <div className="flex-1 min-w-0">
        <p className="text-sm">
          <span className="text-muted-foreground">{meta.key}</span>
          <span className="mx-1">=</span>
          <span className="font-mono">{meta.value}</span>
        </p>
        <p className="text-xs text-muted-foreground">
          {meta.file_count} file{meta.file_count !== 1 ? 's' : ''} &middot; {meta.source}
        </p>
      </div>
    </div>
  )
}

// ---------------------------------------------------------------------------
// Compact results for sidebar overlay
// ---------------------------------------------------------------------------

function CompactResults({
  data,
  onFileOpen,
  onGlossExplore,
  onSignerFilter,
}: {
  data: {
    files: SearchResultFile[]
    glosses: SearchResultGloss[]
    signers: SearchResultSigner[]
    metadata: SearchResultMetadata[]
  }
  onFileOpen: (f: SearchResultFile) => void
  onGlossExplore: (g: string) => void
  onSignerFilter: (p: string) => void
}) {
  return (
    <>
      {data.files.map((f) => (
        <button
          key={`f-${f.file_id}`}
          onClick={() => onFileOpen(f)}
          className="w-full text-left px-3 py-1.5 text-xs hover:bg-muted flex items-center gap-2"
        >
          <FileText className="w-3 h-3 text-muted-foreground shrink-0" />
          <span className="font-mono truncate">{f.name}</span>
          <span className="text-muted-foreground ml-auto shrink-0">{f.segment_count} seg</span>
        </button>
      ))}
      {data.glosses.map((g) => (
        <button
          key={`g-${g.gloss}`}
          onClick={() => onGlossExplore(g.gloss)}
          className="w-full text-left px-3 py-1.5 text-xs hover:bg-muted flex items-center gap-2"
        >
          <Type className="w-3 h-3 text-muted-foreground shrink-0" />
          <span className="font-mono truncate font-medium">{g.gloss}</span>
          <span className="text-muted-foreground ml-auto shrink-0">{g.count}x</span>
        </button>
      ))}
      {data.signers.map((s) => (
        <button
          key={`s-${s.participant}`}
          onClick={() => onSignerFilter(s.participant)}
          className="w-full text-left px-3 py-1.5 text-xs hover:bg-muted flex items-center gap-2"
        >
          <User className="w-3 h-3 text-muted-foreground shrink-0" />
          <span className="font-mono truncate">{s.participant}</span>
          <span className="text-muted-foreground ml-auto shrink-0">{s.file_count} files</span>
        </button>
      ))}
      {data.metadata.map((m) => (
        <div
          key={`m-${m.key}-${m.value}`}
          className="px-3 py-1.5 text-xs flex items-center gap-2"
        >
          <Tag className="w-3 h-3 text-muted-foreground shrink-0" />
          <span className="truncate">
            <span className="text-muted-foreground">{m.key}=</span>
            <span className="font-mono">{m.value}</span>
          </span>
          <span className="text-muted-foreground ml-auto shrink-0">{m.file_count} files</span>
        </div>
      ))}
    </>
  )
}

export default SearchPanel
