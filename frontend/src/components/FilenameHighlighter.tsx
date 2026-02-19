import { useState, useCallback, useEffect, useRef, useMemo } from 'react'
import { Input } from '@/components/ui/Input'
import { cn } from '@/lib/utils'

export interface FilenameAnnotationConfig {
  entries: { videoPath: string; gloss: string }[]
  tierName: string
}

interface FilenameHighlighterProps {
  videos: { path: string; stem: string }[]
  onChange: (config: FilenameAnnotationConfig | null) => void
}

// Cleanup rule definitions
interface CleanupRule {
  id: string
  label: string
  description: string
  apply: (s: string) => string
}

const CLEANUP_RULES: CleanupRule[] = [
  {
    id: 'strip-sep-digits',
    label: 'Strip separator + numbers',
    description: 'Remove trailing -1, _2, etc.',
    apply: (s) => s.replace(/[-_]\d+$/, ''),
  },
  {
    id: 'strip-digits',
    label: 'Strip trailing numbers',
    description: 'Remove trailing digits (e.g. about12 \u2192 about)',
    apply: (s) => s.replace(/\d+$/, ''),
  },
  {
    id: 'hyphens-to-spaces',
    label: 'Hyphens to spaces',
    description: 'Replace hyphens with spaces',
    apply: (s) => s.replace(/-/g, ' '),
  },
  {
    id: 'underscores-to-spaces',
    label: 'Underscores to spaces',
    description: 'Replace underscores with spaces',
    apply: (s) => s.replace(/_/g, ' '),
  },
  {
    id: 'uppercase',
    label: 'UPPERCASE',
    description: 'Convert to uppercase (standard for sign glosses)',
    apply: (s) => s.toUpperCase(),
  },
]

export function FilenameHighlighter({ videos, onChange }: FilenameHighlighterProps) {
  const [selStart, setSelStart] = useState<number | null>(null)
  const [selEnd, setSelEnd] = useState<number | null>(null)
  const [dragging, setDragging] = useState(false)
  const [dragAnchor, setDragAnchor] = useState<number | null>(null)
  const [tierName, setTierName] = useState('Gloss')
  const [enabledRules, setEnabledRules] = useState<Set<string>>(
    () => new Set(['strip-sep-digits', 'strip-digits'])
  )
  const containerRef = useRef<HTMLDivElement>(null)

  const exampleStem = videos[0]?.stem ?? ''

  // Normalized selection range
  const rangeStart = selStart !== null && selEnd !== null ? Math.min(selStart, selEnd) : null
  const rangeEnd = selStart !== null && selEnd !== null ? Math.max(selStart, selEnd) + 1 : null
  const hasSelection = rangeStart !== null && rangeEnd !== null

  // Apply cleanup rules in order to a raw extracted string
  const applyCleanup = useCallback(
    (raw: string): string => {
      let result = raw
      for (const rule of CLEANUP_RULES) {
        if (enabledRules.has(rule.id)) {
          result = rule.apply(result)
        }
      }
      return result.trim()
    },
    [enabledRules]
  )

  // Compute entries for all videos
  const computedEntries = useMemo(() => {
    if (!hasSelection) return []
    return videos.map((v) => {
      const raw = v.stem.slice(rangeStart!, rangeEnd!)
      const cleaned = applyCleanup(raw)
      return {
        videoPath: v.path,
        stem: v.stem,
        raw,
        gloss: cleaned,
        status: !raw
          ? ('empty' as const)
          : !cleaned
            ? ('empty' as const)
            : rangeEnd! > v.stem.length
              ? ('truncated' as const)
              : ('ok' as const),
      }
    })
  }, [videos, rangeStart, rangeEnd, hasSelection, applyCleanup])

  // Valid entries (non-empty glosses)
  const validEntries = useMemo(
    () => computedEntries.filter((e) => e.gloss),
    [computedEntries]
  )

  // Notify parent on changes
  useEffect(() => {
    if (validEntries.length > 0) {
      onChange({
        entries: validEntries.map((e) => ({ videoPath: e.videoPath, gloss: e.gloss })),
        tierName,
      })
    } else {
      onChange(null)
    }
  }, [validEntries, tierName, onChange])

  // Global mouseup listener
  useEffect(() => {
    const handleMouseUp = () => {
      if (dragging) setDragging(false)
    }
    window.addEventListener('mouseup', handleMouseUp)
    return () => window.removeEventListener('mouseup', handleMouseUp)
  }, [dragging])

  const handleMouseDown = useCallback((i: number) => {
    setDragging(true)
    setDragAnchor(i)
    setSelStart(i)
    setSelEnd(i)
  }, [])

  const handleMouseEnter = useCallback(
    (i: number) => {
      if (dragging && dragAnchor !== null) {
        setSelStart(Math.min(dragAnchor, i))
        setSelEnd(Math.max(dragAnchor, i))
      }
    },
    [dragging, dragAnchor]
  )

  const toggleRule = useCallback((ruleId: string) => {
    setEnabledRules((prev) => {
      const next = new Set(prev)
      if (next.has(ruleId)) next.delete(ruleId)
      else next.add(ruleId)
      return next
    })
  }, [])

  // Preview of the cleanup on the example stem
  const exampleRaw = hasSelection ? exampleStem.slice(rangeStart!, rangeEnd!) : ''
  const exampleCleaned = hasSelection ? applyCleanup(exampleRaw) : ''

  return (
    <div className="space-y-3">
      {/* Tier name input */}
      <div className="flex items-center gap-3">
        <label className="text-xs font-medium text-muted-foreground whitespace-nowrap">
          Tier name
        </label>
        <Input
          value={tierName}
          onChange={(e) => setTierName(e.target.value)}
          className="w-40 text-sm"
          placeholder="Gloss"
        />
      </div>

      {/* Character-level selection on example stem */}
      <div className="space-y-1">
        <p className="text-xs text-muted-foreground">
          Click and drag to select the region containing the gloss:
        </p>
        <div
          ref={containerRef}
          className="inline-flex items-center bg-muted border border-border px-2 py-1.5 select-none"
        >
          {exampleStem.split('').map((char, i) => {
            const isHighlighted = hasSelection && i >= rangeStart! && i < rangeEnd!
            return (
              <span
                key={i}
                onMouseDown={(e) => {
                  e.preventDefault()
                  handleMouseDown(i)
                }}
                onMouseEnter={() => handleMouseEnter(i)}
                className={cn(
                  'font-mono text-sm cursor-text px-px transition-colors',
                  isHighlighted
                    ? 'bg-primary/25 text-foreground border-b-2 border-primary'
                    : 'text-muted-foreground hover:bg-muted-foreground/10'
                )}
              >
                {char}
              </span>
            )
          })}
        </div>
        {hasSelection && (
          <div className="flex items-center gap-3 text-xs text-muted-foreground">
            <span>
              Chars {rangeStart}&ndash;{rangeEnd!}: &ldquo;
              <span className="font-mono font-medium text-foreground">{exampleRaw}</span>&rdquo;
              {exampleCleaned !== exampleRaw && (
                <>
                  {' '}&rarr; &ldquo;
                  <span className="font-mono font-medium text-primary">{exampleCleaned}</span>&rdquo;
                </>
              )}
            </span>
            <button
              onClick={() => {
                setSelStart(null)
                setSelEnd(null)
                setDragAnchor(null)
              }}
              className="text-primary hover:underline"
            >
              Clear
            </button>
          </div>
        )}
      </div>

      {/* Cleanup rules */}
      {hasSelection && (
        <div className="space-y-1.5">
          <p className="text-xs font-medium text-muted-foreground">Cleanup rules:</p>
          <div className="flex flex-wrap gap-x-4 gap-y-1">
            {CLEANUP_RULES.map((rule) => (
              <label
                key={rule.id}
                className="flex items-center gap-1.5 text-xs cursor-pointer select-none"
                title={rule.description}
              >
                <input
                  type="checkbox"
                  checked={enabledRules.has(rule.id)}
                  onChange={() => toggleRule(rule.id)}
                  className="shrink-0"
                />
                <span className={enabledRules.has(rule.id) ? 'text-foreground' : 'text-muted-foreground'}>
                  {rule.label}
                </span>
              </label>
            ))}
          </div>
        </div>
      )}

      {/* Preview table */}
      {hasSelection && computedEntries.length > 0 && (
        <div className="border border-border max-h-48 overflow-y-auto">
          <table className="w-full text-xs">
            <thead className="bg-muted sticky top-0">
              <tr>
                <th className="text-left px-2 py-1 font-medium text-muted-foreground">Filename</th>
                <th className="text-left px-2 py-1 font-medium text-muted-foreground">Gloss</th>
                <th className="text-left px-2 py-1 font-medium text-muted-foreground">Status</th>
              </tr>
            </thead>
            <tbody>
              {computedEntries.map((entry) => (
                <tr key={entry.videoPath} className="border-t border-border/50">
                  <td className="px-2 py-1 font-mono">
                    {entry.stem.split('').map((char, i) => {
                      const hl = i >= rangeStart! && i < rangeEnd!
                      return (
                        <span key={i} className={hl ? 'bg-primary/25 font-semibold' : ''}>
                          {char}
                        </span>
                      )
                    })}
                  </td>
                  <td className="px-2 py-1 font-mono font-semibold">{entry.gloss || '\u2014'}</td>
                  <td className="px-2 py-1">
                    <span
                      className={cn(
                        'px-1.5 py-0.5',
                        entry.status === 'ok' && 'text-green-600 bg-green-500/10',
                        entry.status === 'truncated' && 'text-yellow-600 bg-yellow-500/10',
                        entry.status === 'empty' && 'text-red-600 bg-red-500/10'
                      )}
                    >
                      {entry.status}
                    </span>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}

      {hasSelection && validEntries.length > 0 && (
        <p className="text-xs text-muted-foreground">
          {validEntries.length} of {computedEntries.length} files will get annotations.
        </p>
      )}
    </div>
  )
}

export default FilenameHighlighter
