import { useState, useCallback, useMemo } from 'react'
import {
  FolderTree,
  ChevronDown,
  ChevronRight,
  Loader2,
  CheckCircle2,
  Plus,
  X,
  Tag,
} from 'lucide-react'
import { Button } from '@/components/ui/Button'
import { Card, CardContent } from '@/components/ui/Card'
import { cn } from '@/lib/utils'
import {
  useCorpusStatus,
  usePathExtractionPreview,
  useMetadataStatus,
  useSubstringExtractionPreview,
  useApplySubstringExtraction,
  useApplySegmentField,
  useDelimiterExtractionPreview,
  useApplyDelimiterExtraction,
} from '@/hooks/useCorpus'
import { useActiveWorkspaceName } from '@/components/WorkspaceDatasetSelector'
import type { SubstringFieldDef, DelimiterFieldAssignment } from '@/api'

const FIELD_COLORS = [
  { bg: 'bg-blue-500/30', border: 'border-blue-500/50', text: 'text-blue-300' },
  { bg: 'bg-emerald-500/30', border: 'border-emerald-500/50', text: 'text-emerald-300' },
  { bg: 'bg-purple-500/30', border: 'border-purple-500/50', text: 'text-purple-300' },
  { bg: 'bg-amber-500/30', border: 'border-amber-500/50', text: 'text-amber-300' },
  { bg: 'bg-rose-500/30', border: 'border-rose-500/50', text: 'text-rose-300' },
]

interface FieldDef extends SubstringFieldDef {
  color: number
}

const COMMON_DELIMITERS = ['_', '-', '.', ' '] as const
const FIELD_SUGGESTIONS = ['signer', 'session', 'camera', 'region', 'task', 'id', 'group', 'condition']

/** Auto-detect the most common delimiter from a filename stem. */
function detectDelimiter(stem: string): string {
  let best = '_'
  let bestCount = 0
  for (const d of COMMON_DELIMITERS) {
    const count = stem.split(d).length - 1
    if (count > bestCount) {
      bestCount = count
      best = d
    }
  }
  return bestCount >= 1 ? best : '_'
}

export function PathSegmentExtractor() {
  const workspace = useActiveWorkspaceName()
  const { data: corpusStatus } = useCorpusStatus(workspace ?? undefined)
  const { data: metadataStatus } = useMetadataStatus(workspace ?? undefined)
  const [isOpen, setIsOpen] = useState(false)
  const [selectedIndex, setSelectedIndex] = useState<number | null>(null)
  const [hasAutoSelected, setHasAutoSelected] = useState(false)

  // Extraction mode
  const [extractionMode, setExtractionMode] = useState<'characters' | 'delimiter'>('delimiter')

  // Substring extraction state (characters mode)
  const [definitions, setDefinitions] = useState<FieldDef[]>([])
  const [selectingRange, setSelectingRange] = useState(false)
  const [rangeStart, setRangeStart] = useState<number | null>(null)
  const [rangeEnd, setRangeEnd] = useState<number | null>(null)
  const [newFieldName, setNewFieldName] = useState('')

  // Delimiter extraction state
  const [delimiter, setDelimiter] = useState('_')
  const [customDelimiter, setCustomDelimiter] = useState('')
  const [tokenAssignments, setTokenAssignments] = useState<Map<number, string>>(new Map())

  // Directory segment field name
  const [dirFieldName, setDirFieldName] = useState('')
  const [dirSetParticipant, setDirSetParticipant] = useState(false)

  // Substring apply options
  const [setParticipantKey, setSetParticipantKey] = useState<string>('')

  // Delimiter apply options
  const [delimiterParticipantKey, setDelimiterParticipantKey] = useState<string>('')

  const { data: preview, isLoading: isPreviewLoading } = usePathExtractionPreview(
    selectedIndex,
    workspace ?? undefined
  )
  const substringPreview = useSubstringExtractionPreview()
  const substringApply = useApplySubstringExtraction()
  const segmentApply = useApplySegmentField()
  const delimiterPreview = useDelimiterExtractionPreview()
  const delimiterApply = useApplyDelimiterExtraction()

  const handleCharClick = useCallback(
    (charIdx: number) => {
      if (!selectingRange) return
      if (rangeStart === null) {
        setRangeStart(charIdx)
        setRangeEnd(charIdx)
      } else {
        const start = Math.min(rangeStart, charIdx)
        const end = Math.max(rangeStart, charIdx)
        setRangeStart(start)
        setRangeEnd(end)
      }
    },
    [selectingRange, rangeStart]
  )

  // --- All hooks above this line ---

  if (!corpusStatus || corpusStatus.file_count === 0) return null

  const samplePath = preview?.items?.[0]?.path ?? null
  const pathParts = samplePath ? samplePath.split('/').filter(Boolean) : []

  // selectedIndex 0 = filename, > 0 = directory segment
  const isFilenameSelected = selectedIndex === 0
  const isDirSelected = selectedIndex !== null && selectedIndex > 0

  const selectedSegmentValue =
    selectedIndex !== null && preview?.items?.[0]
      ? preview.items[0].extracted_value
      : null

  // Auto-detect delimiter from the sample filename
  const detectedDelimiter = useMemo(() => {
    if (!selectedSegmentValue) return '_'
    return detectDelimiter(selectedSegmentValue)
  }, [selectedSegmentValue])

  // Split the sample filename by delimiter
  const sampleTokens = useMemo(() => {
    if (!selectedSegmentValue) return []
    return selectedSegmentValue.split(delimiter)
  }, [selectedSegmentValue, delimiter])

  // Build assignments list from the Map for API calls
  const assignmentsList: DelimiterFieldAssignment[] = useMemo(() => {
    const result: DelimiterFieldAssignment[] = []
    tokenAssignments.forEach((fieldName, tokenIndex) => {
      if (fieldName.trim()) {
        result.push({ token_index: tokenIndex, field_name: fieldName.trim() })
      }
    })
    return result
  }, [tokenAssignments])

  const handleAddField = () => {
    if (rangeStart === null || rangeEnd === null || !newFieldName.trim()) return
    const start = Math.min(rangeStart, rangeEnd)
    const end = Math.max(rangeStart, rangeEnd) + 1
    const def: FieldDef = {
      key: newFieldName.trim(),
      start,
      end,
      color: definitions.length % FIELD_COLORS.length,
    }
    setDefinitions((prev) => [...prev, def])
    setSelectingRange(false)
    setRangeStart(null)
    setRangeEnd(null)
    setNewFieldName('')
  }

  const handleRemoveField = (idx: number) => {
    setDefinitions((prev) => prev.filter((_, i) => i !== idx))
  }

  const handlePreviewSubstring = () => {
    if (selectedIndex === null || definitions.length === 0) return
    substringPreview.mutate({
      segmentIndex: selectedIndex,
      definitions: definitions.map((d) => ({ key: d.key, start: d.start, end: d.end })),
      workspace: workspace ?? undefined,
    })
  }

  const handleApplySubstring = () => {
    if (selectedIndex === null || definitions.length === 0) return
    substringApply.mutate({
      segmentIndex: selectedIndex,
      definitions: definitions.map((d) => ({ key: d.key, start: d.start, end: d.end })),
      setParticipantKey: setParticipantKey || undefined,
      workspace: workspace ?? undefined,
    })
  }

  const handleApplyDirField = () => {
    if (selectedIndex === null || !dirFieldName.trim()) return
    segmentApply.mutate({
      segmentIndex: selectedIndex,
      fieldName: dirFieldName.trim(),
      setParticipantKey: dirSetParticipant,
      workspace: workspace ?? undefined,
    })
  }

  const handlePreviewDelimiter = () => {
    if (selectedIndex === null || assignmentsList.length === 0) return
    delimiterPreview.mutate({
      segmentIndex: selectedIndex,
      delimiter,
      assignments: assignmentsList,
      workspace: workspace ?? undefined,
    })
  }

  const handleApplyDelimiter = () => {
    if (selectedIndex === null || assignmentsList.length === 0) return
    delimiterApply.mutate({
      segmentIndex: selectedIndex,
      delimiter,
      assignments: assignmentsList,
      setParticipantKey: delimiterParticipantKey || undefined,
      workspace: workspace ?? undefined,
    })
  }

  const handleToggleToken = (tokenIdx: number, checked: boolean) => {
    setTokenAssignments((prev) => {
      const next = new Map(prev)
      if (checked) {
        // Suggest a field name based on position
        const suggestion = FIELD_SUGGESTIONS[tokenIdx] ?? `field_${tokenIdx}`
        next.set(tokenIdx, suggestion)
      } else {
        next.delete(tokenIdx)
      }
      return next
    })
    // Reset preview when assignments change
    delimiterPreview.reset()
    delimiterApply.reset()
  }

  const handleTokenFieldName = (tokenIdx: number, name: string) => {
    setTokenAssignments((prev) => {
      const next = new Map(prev)
      next.set(tokenIdx, name)
      return next
    })
    delimiterPreview.reset()
    delimiterApply.reset()
  }

  const resetState = () => {
    setDefinitions([])
    setSelectingRange(false)
    setRangeStart(null)
    setRangeEnd(null)
    setNewFieldName('')
    setDirFieldName('')
    setDirSetParticipant(false)
    setTokenAssignments(new Map())
    setDelimiterParticipantKey('')
    setSetParticipantKey('')
    substringPreview.reset()
    substringApply.reset()
    segmentApply.reset()
    delimiterPreview.reset()
    delimiterApply.reset()
  }

  const getCharColor = (charIdx: number): string | null => {
    for (const def of definitions) {
      if (charIdx >= def.start && charIdx < def.end) {
        return FIELD_COLORS[def.color % FIELD_COLORS.length].bg
      }
    }
    if (selectingRange && rangeStart !== null) {
      const start = Math.min(rangeStart, rangeEnd ?? rangeStart)
      const end = Math.max(rangeStart, rangeEnd ?? rangeStart)
      if (charIdx >= start && charIdx <= end) {
        return 'bg-white/20'
      }
    }
    return null
  }

  // The active field descriptors for the preview table (shared between modes)
  const activePreviewFields = extractionMode === 'delimiter'
    ? assignmentsList.map((a) => ({ key: a.field_name, color: assignmentsList.indexOf(a) % FIELD_COLORS.length }))
    : definitions.map((d) => ({ key: d.key, color: d.color }))

  return (
    <Card>
      <CardContent className="p-3">
        <button
          onClick={() => {
            const opening = !isOpen
            setIsOpen(opening)
            if (opening && !hasAutoSelected) {
              setSelectedIndex(0)
              setHasAutoSelected(true)
            }
          }}
          className="flex items-center gap-2 w-full text-left"
        >
          {isOpen ? (
            <ChevronDown className="w-4 h-4 text-muted-foreground" />
          ) : (
            <ChevronRight className="w-4 h-4 text-muted-foreground" />
          )}
          <FolderTree className="w-4 h-4 text-muted-foreground" />
          <span className="text-sm font-medium">Extract metadata from file paths</span>
          <span className="text-xs text-muted-foreground ml-auto">
            e.g. signer IDs, regions from filenames
          </span>
        </button>

        {isOpen && (
          <div className="mt-4 space-y-4">
            {/* Metadata status banner */}
            {metadataStatus && metadataStatus.keys.length > 0 && (
              <div className="rounded-lg bg-success/10 border border-success/20 px-3 py-2 text-xs">
                <span className="text-success font-medium">
                  {metadataStatus.keys.length} metadata field
                  {metadataStatus.keys.length !== 1 ? 's' : ''} found:
                </span>{' '}
                {metadataStatus.keys.map((k, i) => (
                  <span key={k.key} className="text-success">
                    {k.key}
                    <span className="text-success/60">
                      {' '}
                      ({k.sources.join(', ')}, {k.file_count} files)
                    </span>
                    {i < metadataStatus.keys.length - 1 ? ', ' : ''}
                  </span>
                ))}
              </div>
            )}

            {/* Loading state */}
            {isPreviewLoading && pathParts.length === 0 && (
              <div className="flex items-center gap-2 py-4 justify-center text-muted-foreground">
                <Loader2 className="w-4 h-4 animate-spin" />
                <span className="text-sm">Loading file paths...</span>
              </div>
            )}

            {/* Path chips */}
            {pathParts.length > 0 && (
              <div>
                <p className="text-xs text-muted-foreground mb-2">
                  1. Click a path segment to select it:
                </p>
                <div className="flex items-center gap-0.5 font-mono text-xs overflow-x-auto pb-1">
                  <span className="text-muted-foreground">/</span>
                  {pathParts.map((part, i) => {
                    const indexFromRight = pathParts.length - 1 - i
                    const isSelected = selectedIndex === indexFromRight
                    const isFilename = indexFromRight === 0
                    return (
                      <span key={i} className="flex items-center">
                        <button
                          onClick={() => {
                            const newIdx = isSelected ? null : indexFromRight
                            setSelectedIndex(newIdx)
                            resetState()
                            // Auto-detect delimiter for the new segment
                            if (newIdx === 0 && selectedSegmentValue) {
                              const d = detectDelimiter(selectedSegmentValue)
                              setDelimiter(d)
                              setExtractionMode(d !== '_' || selectedSegmentValue.includes('_') ? 'delimiter' : 'characters')
                            }
                          }}
                          className={cn(
                            'px-2 py-1 border transition-colors rounded-sm',
                            isSelected
                              ? 'bg-primary text-primary-foreground border-primary'
                              : 'bg-muted/50 border-border hover:bg-muted hover:border-primary/50',
                            !isFilename && 'border-dashed'
                          )}
                          title={
                            isFilename
                              ? 'Filename — select character ranges or split by delimiter'
                              : `Directory — use whole value as field`
                          }
                        >
                          {part}
                        </button>
                        {i < pathParts.length - 1 && (
                          <span className="text-muted-foreground mx-0.5">/</span>
                        )}
                      </span>
                    )
                  })}
                </div>
                {selectedIndex !== null && (
                  <p className="text-xs text-muted-foreground/60 mt-1">
                    {isFilenameSelected
                      ? 'Filename selected — split by delimiter or define character ranges'
                      : 'Directory selected — the whole value will be used for each file'}
                  </p>
                )}
              </div>
            )}

            {/* ============================================================ */}
            {/* DIRECTORY MODE: whole segment as a named field               */}
            {/* ============================================================ */}
            {isDirSelected && preview && (
              <div className="space-y-3">
                <p className="text-xs text-muted-foreground">
                  2. Name this field — each file gets its own directory value:
                </p>

                {/* Unique values preview */}
                <div className="flex flex-wrap gap-1.5">
                  {preview.unique_values.slice(0, 20).map((v) => (
                    <span
                      key={v}
                      className="inline-flex items-center gap-1 rounded-full bg-blue-500/20 border border-blue-500/30 px-2 py-0.5 text-xs text-blue-300 font-mono"
                    >
                      <Tag className="w-3 h-3" />
                      {v}
                    </span>
                  ))}
                  {preview.unique_values.length > 20 && (
                    <span className="text-xs text-muted-foreground py-0.5">
                      +{preview.unique_values.length - 20} more
                    </span>
                  )}
                </div>

                <div className="text-xs text-muted-foreground">
                  {preview.unique_values.length} unique value{preview.unique_values.length !== 1 ? 's' : ''} across{' '}
                  {preview.total_files} files
                  {preview.empty_count > 0 && (
                    <span className="text-amber-400"> ({preview.empty_count} files have no value at this position)</span>
                  )}
                </div>

                {/* Field name input + apply */}
                <div className="flex items-center gap-2">
                  <input
                    type="text"
                    value={dirFieldName}
                    onChange={(e) => setDirFieldName(e.target.value)}
                    onKeyDown={(e) => e.key === 'Enter' && handleApplyDirField()}
                    placeholder="field name (e.g. region, site, session)"
                    className="flex-1 max-w-xs rounded bg-muted px-3 py-1.5 text-sm text-foreground border border-border focus:border-ring focus:outline-none"
                    autoFocus
                  />
                  <label className="flex items-center gap-1.5 text-xs text-muted-foreground cursor-pointer">
                    <input
                      type="checkbox"
                      checked={dirSetParticipant}
                      onChange={(e) => setDirSetParticipant(e.target.checked)}
                      className="accent-blue-500"
                    />
                    Also set as participant
                  </label>
                  <Button
                    size="sm"
                    onClick={handleApplyDirField}
                    disabled={!dirFieldName.trim() || segmentApply.isPending}
                  >
                    {segmentApply.isPending && (
                      <Loader2 className="w-3.5 h-3.5 mr-1.5 animate-spin" />
                    )}
                    Apply
                  </Button>
                  {segmentApply.isSuccess && (
                    <span className="flex items-center gap-1 text-xs text-success">
                      <CheckCircle2 className="w-3.5 h-3.5" />
                      {segmentApply.data.applied_files} files updated
                    </span>
                  )}
                </div>
              </div>
            )}

            {/* ============================================================ */}
            {/* FILENAME MODE                                                */}
            {/* ============================================================ */}
            {isFilenameSelected && selectedSegmentValue && (
              <div className="space-y-3">
                {/* Mode toggle */}
                <div className="flex items-center gap-1">
                  <span className="text-xs text-muted-foreground mr-1">2. Mode:</span>
                  <button
                    onClick={() => { setExtractionMode('delimiter'); resetState(); setDelimiter(detectedDelimiter) }}
                    className={cn(
                      'px-2.5 py-1 rounded-l text-xs border transition-colors',
                      extractionMode === 'delimiter'
                        ? 'bg-primary text-primary-foreground border-primary'
                        : 'bg-muted/50 border-border text-muted-foreground hover:text-foreground'
                    )}
                  >
                    Split by delimiter
                  </button>
                  <button
                    onClick={() => { setExtractionMode('characters'); resetState() }}
                    className={cn(
                      'px-2.5 py-1 rounded-r text-xs border border-l-0 transition-colors',
                      extractionMode === 'characters'
                        ? 'bg-primary text-primary-foreground border-primary'
                        : 'bg-muted/50 border-border text-muted-foreground hover:text-foreground'
                    )}
                  >
                    Characters
                  </button>
                </div>

                {/* ======================================================== */}
                {/* DELIMITER MODE                                           */}
                {/* ======================================================== */}
                {extractionMode === 'delimiter' && (
                  <div className="space-y-3">
                    {/* Delimiter selector */}
                    <div className="flex items-center gap-2">
                      <span className="text-xs text-muted-foreground">Delimiter:</span>
                      <div className="flex items-center gap-0.5">
                        {COMMON_DELIMITERS.map((d) => (
                          <button
                            key={d}
                            onClick={() => {
                              setDelimiter(d)
                              setTokenAssignments(new Map())
                              delimiterPreview.reset()
                              delimiterApply.reset()
                            }}
                            className={cn(
                              'w-8 h-7 flex items-center justify-center rounded text-xs font-mono border transition-colors',
                              delimiter === d
                                ? 'bg-primary text-primary-foreground border-primary'
                                : 'bg-muted/50 border-border text-muted-foreground hover:text-foreground hover:border-primary/50'
                            )}
                            title={d === ' ' ? 'space' : d}
                          >
                            {d === ' ' ? '\u2423' : d}
                          </button>
                        ))}
                        <div className="flex items-center gap-1 ml-1">
                          <input
                            type="text"
                            value={customDelimiter}
                            onChange={(e) => {
                              const v = e.target.value.slice(0, 5)
                              setCustomDelimiter(v)
                              if (v) {
                                setDelimiter(v)
                                setTokenAssignments(new Map())
                                delimiterPreview.reset()
                                delimiterApply.reset()
                              }
                            }}
                            placeholder="custom"
                            className={cn(
                              'w-16 rounded bg-muted px-2 py-1 text-xs font-mono text-foreground border focus:border-ring focus:outline-none',
                              !COMMON_DELIMITERS.includes(delimiter as typeof COMMON_DELIMITERS[number]) && delimiter === customDelimiter
                                ? 'border-primary'
                                : 'border-border'
                            )}
                          />
                        </div>
                      </div>
                    </div>

                    {/* Token chips */}
                    {sampleTokens.length > 0 && (
                      <div>
                        <p className="text-xs text-muted-foreground mb-2">
                          3. Check the tokens you want to extract and name them:
                        </p>
                        <div className="flex flex-wrap gap-2">
                          {sampleTokens.map((token, idx) => {
                            const isChecked = tokenAssignments.has(idx)
                            const fieldName = tokenAssignments.get(idx) ?? ''
                            const colorIdx = idx % FIELD_COLORS.length
                            const color = FIELD_COLORS[colorIdx]
                            return (
                              <div
                                key={idx}
                                className={cn(
                                  'flex items-center gap-1.5 rounded-lg border px-2 py-1.5 transition-colors',
                                  isChecked
                                    ? `${color.bg} ${color.border}`
                                    : 'bg-muted/30 border-border'
                                )}
                              >
                                <input
                                  type="checkbox"
                                  checked={isChecked}
                                  onChange={(e) => handleToggleToken(idx, e.target.checked)}
                                  className="accent-blue-500"
                                />
                                <span className={cn(
                                  'font-mono text-sm',
                                  isChecked ? color.text : 'text-muted-foreground'
                                )}>
                                  {token}
                                </span>
                                {isChecked && (
                                  <input
                                    type="text"
                                    value={fieldName}
                                    onChange={(e) => handleTokenFieldName(idx, e.target.value)}
                                    placeholder="field name"
                                    className="w-20 rounded bg-background/50 px-1.5 py-0.5 text-xs text-foreground border border-border/50 focus:border-ring focus:outline-none"
                                  />
                                )}
                              </div>
                            )
                          })}
                        </div>
                      </div>
                    )}

                    {/* Preview + Apply for delimiter extraction */}
                    {assignmentsList.length > 0 && (
                      <div className="space-y-3">
                        <div className="flex items-center gap-2">
                          <Button
                            size="sm"
                            variant="outline"
                            onClick={handlePreviewDelimiter}
                            disabled={delimiterPreview.isPending}
                          >
                            {delimiterPreview.isPending && (
                              <Loader2 className="w-3.5 h-3.5 mr-1.5 animate-spin" />
                            )}
                            Preview
                          </Button>
                        </div>

                        {/* Shared preview table */}
                        {delimiterPreview.data && (
                          <PreviewTable
                            data={delimiterPreview.data}
                            fields={activePreviewFields}
                            participantKey={delimiterParticipantKey}
                            onParticipantKeyChange={setDelimiterParticipantKey}
                            onApply={handleApplyDelimiter}
                            applyPending={delimiterApply.isPending}
                            applySuccess={delimiterApply.isSuccess}
                            applyData={delimiterApply.data}
                          />
                        )}
                      </div>
                    )}
                  </div>
                )}

                {/* ======================================================== */}
                {/* CHARACTERS MODE                                          */}
                {/* ======================================================== */}
                {extractionMode === 'characters' && (
                  <div className="space-y-3">
                    <p className="text-xs text-muted-foreground">
                      3. Define fields by selecting character ranges:
                    </p>

                    {/* Character cells */}
                    <div className="flex items-center gap-0">
                      {selectedSegmentValue.split('').map((char, ci) => {
                        const bgColor = getCharColor(ci)
                        return (
                          <button
                            key={ci}
                            onClick={() => handleCharClick(ci)}
                            className={cn(
                              'w-7 h-8 flex items-center justify-center font-mono text-sm border-y border-r first:border-l first:rounded-l last:rounded-r transition-colors',
                              bgColor ?? 'bg-muted',
                              selectingRange ? 'cursor-crosshair hover:bg-accent' : 'cursor-default',
                              'border-border text-foreground'
                            )}
                          >
                            {char}
                          </button>
                        )
                      })}
                    </div>

                    {/* Field definition chips */}
                    <div className="flex flex-wrap items-center gap-2">
                      {definitions.map((def, i) => {
                        const color = FIELD_COLORS[def.color % FIELD_COLORS.length]
                        return (
                          <span
                            key={i}
                            className={`inline-flex items-center gap-1.5 rounded-full ${color.bg} ${color.border} border px-2 py-0.5 text-xs ${color.text}`}
                          >
                            <span className="font-medium">{def.key}</span>
                            <span className="opacity-60">
                              [{def.start}:{def.end}]
                            </span>
                            <button onClick={() => handleRemoveField(i)} className="hover:opacity-100 opacity-60">
                              <X className="w-3 h-3" />
                            </button>
                          </span>
                        )
                      })}

                      {/* Add field button / input */}
                      {selectingRange ? (
                        <div className="flex items-center gap-1.5">
                          {rangeStart !== null && rangeEnd !== null && (
                            <>
                              <span className="text-xs text-muted-foreground">
                                [{Math.min(rangeStart, rangeEnd)}:{Math.max(rangeStart, rangeEnd) + 1}]
                              </span>
                              <input
                                type="text"
                                value={newFieldName}
                                onChange={(e) => setNewFieldName(e.target.value)}
                                onKeyDown={(e) => e.key === 'Enter' && handleAddField()}
                                placeholder="field name"
                                className="w-24 rounded bg-muted px-2 py-0.5 text-xs text-foreground border border-border focus:border-ring focus:outline-none"
                                autoFocus
                              />
                              <button
                                onClick={handleAddField}
                                disabled={!newFieldName.trim()}
                                className="rounded bg-primary px-2 py-0.5 text-xs text-primary-foreground disabled:opacity-40"
                              >
                                Add
                              </button>
                            </>
                          )}
                          <button
                            onClick={() => {
                              setSelectingRange(false)
                              setRangeStart(null)
                              setRangeEnd(null)
                              setNewFieldName('')
                            }}
                            className="text-xs text-muted-foreground hover:text-foreground"
                          >
                            Cancel
                          </button>
                        </div>
                      ) : (
                        <button
                          onClick={() => setSelectingRange(true)}
                          className="inline-flex items-center gap-1 rounded-full bg-muted/50 border border-border px-2 py-0.5 text-xs text-muted-foreground hover:text-foreground hover:border-foreground/30 transition-colors"
                        >
                          <Plus className="w-3 h-3" />
                          Add field
                        </button>
                      )}
                    </div>

                    {/* Preview + Apply for substring extraction */}
                    {definitions.length > 0 && (
                      <div className="space-y-3">
                        <div className="flex items-center gap-2">
                          <Button
                            size="sm"
                            variant="outline"
                            onClick={handlePreviewSubstring}
                            disabled={substringPreview.isPending}
                          >
                            {substringPreview.isPending && (
                              <Loader2 className="w-3.5 h-3.5 mr-1.5 animate-spin" />
                            )}
                            Preview
                          </Button>
                        </div>

                        {substringPreview.data && (
                          <PreviewTable
                            data={substringPreview.data}
                            fields={activePreviewFields}
                            participantKey={setParticipantKey}
                            onParticipantKeyChange={setSetParticipantKey}
                            onApply={handleApplySubstring}
                            applyPending={substringApply.isPending}
                            applySuccess={substringApply.isSuccess}
                            applyData={substringApply.data}
                          />
                        )}
                      </div>
                    )}
                  </div>
                )}
              </div>
            )}
          </div>
        )}
      </CardContent>
    </Card>
  )
}

/** Shared preview table + apply controls used by both extraction modes. */
function PreviewTable({
  data,
  fields,
  participantKey,
  onParticipantKeyChange,
  onApply,
  applyPending,
  applySuccess,
  applyData,
}: {
  data: { files: Array<{ file_id: number; path: string; fields: Record<string, string | null> }>; unique_per_key: Record<string, string[]>; total_files: number; empty_count: number }
  fields: Array<{ key: string; color: number }>
  participantKey: string
  onParticipantKeyChange: (key: string) => void
  onApply: () => void
  applyPending: boolean
  applySuccess: boolean
  applyData?: { applied_files: number; fields_created: number; participant_updated: number } | null
}) {
  return (
    <div>
      <div className="flex items-center gap-4 text-xs mb-2">
        {Object.entries(data.unique_per_key).map(([key, values]) => (
          <span key={key}>
            <span className="font-medium text-foreground">{values.length}</span>
            <span className="text-muted-foreground"> unique {key}</span>
          </span>
        ))}
        <span className="text-muted-foreground">
          {data.total_files} files
        </span>
        {data.empty_count > 0 && (
          <span className="text-amber-400 text-xs">
            {data.empty_count} files missing tokens
          </span>
        )}
      </div>

      <div className="border border-border rounded-lg overflow-hidden max-h-48 overflow-y-auto">
        <table className="w-full text-xs">
          <thead className="bg-muted sticky top-0">
            <tr>
              <th className="text-left px-2 py-1.5 font-medium text-muted-foreground">
                File
              </th>
              {fields.map((f) => (
                <th
                  key={f.key}
                  className={`text-left px-2 py-1.5 font-medium ${
                    FIELD_COLORS[f.color % FIELD_COLORS.length].text
                  }`}
                >
                  {f.key}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {data.files.slice(0, 20).map((file) => (
              <tr
                key={file.file_id}
                className="border-t border-border/50 hover:bg-accent/50"
              >
                <td className="px-2 py-1 font-mono text-muted-foreground truncate max-w-[300px]">
                  {file.path.split('/').pop()}
                </td>
                {fields.map((f) => (
                  <td key={f.key} className="px-2 py-1 font-mono text-foreground">
                    {file.fields[f.key] ?? (
                      <span className="text-muted-foreground/50">--</span>
                    )}
                  </td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      {/* Apply controls */}
      <div className="mt-3 flex items-center gap-3">
        <label className="flex items-center gap-2 text-xs text-muted-foreground">
          <input
            type="checkbox"
            checked={!!participantKey}
            onChange={(e) =>
              onParticipantKeyChange(e.target.checked ? fields[0]?.key ?? '' : '')
            }
            className="accent-blue-500"
          />
          Also set as participant ID
        </label>
        {participantKey && (
          <select
            value={participantKey}
            onChange={(e) => onParticipantKeyChange(e.target.value)}
            className="rounded bg-muted px-2 py-0.5 text-xs text-foreground border border-border"
          >
            {fields.map((f) => (
              <option key={f.key} value={f.key}>
                {f.key}
              </option>
            ))}
          </select>
        )}
        <div className="ml-auto flex items-center gap-2">
          <Button
            size="sm"
            onClick={onApply}
            disabled={applyPending}
          >
            {applyPending && (
              <Loader2 className="w-3.5 h-3.5 mr-1.5 animate-spin" />
            )}
            Apply Extraction
          </Button>
          {applySuccess && applyData && (
            <span className="flex items-center gap-1 text-xs text-success">
              <CheckCircle2 className="w-3.5 h-3.5" />
              {applyData.applied_files} files, {applyData.fields_created} fields
            </span>
          )}
        </div>
      </div>
    </div>
  )
}
