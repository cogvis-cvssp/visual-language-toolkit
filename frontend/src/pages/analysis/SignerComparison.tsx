import { useState, useMemo } from 'react'
import { AnalysisHelp } from '@/components/AnalysisHelp'
import {
  Users,
  Loader2,
  Database,
  ChevronDown,
} from 'lucide-react'
import { Card, CardContent, CardHeader, CardTitle } from '@/components/ui/Card'
import { useGroupComparison, useGroupTopGlosses, useMetadataKeys } from '@/hooks/useCorpus'
import { useActiveWorkspaceName } from '@/components/WorkspaceDatasetSelector'
import { ClickableGloss } from '@/components/explore/ClickableGloss'
import SourceFilter from '@/components/SourceFilter'
import { useSortable } from '@/hooks/useSortable'

export function SignerComparisonAnalysis() {
  const workspace = useActiveWorkspaceName()
  const [groupBy, setGroupBy] = useState<'participant' | 'metadata'>('participant')
  const [metadataKey, setMetadataKey] = useState<string>('')
  const [expandedGroup, setExpandedGroup] = useState<string | null>(null)
  const [source, setSource] = useState<'all' | 'human' | 'model'>('all')
  const srcParam = source === 'all' ? undefined : source

  const { data: metaKeys } = useMetadataKeys(workspace ?? undefined)
  const { data, isLoading, isError, error } = useGroupComparison(
    groupBy,
    groupBy === 'metadata' ? metadataKey : undefined,
    workspace ?? undefined,
    srcParam
  )

  const groupsWithTtr = useMemo(() =>
    data?.groups.map(g => ({
      ...g,
      ttr: g.total_tokens > 0 ? g.vocabulary_size / g.total_tokens : 0,
    })) ?? [],
    [data?.groups]
  )
  const { sorted: sortedGroups, sortKey, sortDir, toggleSort } = useSortable(groupsWithTtr)

  const { data: topGlosses } = useGroupTopGlosses(
    groupBy,
    expandedGroup ?? '',
    groupBy === 'metadata' ? metadataKey : undefined,
    workspace ?? undefined,
    srcParam
  )

  if (!workspace) {
    return (
      <div className="h-full flex items-center justify-center">
        <div className="text-center text-muted-foreground">
          <Database className="w-12 h-12 mx-auto mb-4 opacity-50" />
          <p className="font-medium">No Active Workspace</p>
          <p className="text-sm mt-1">Create or switch to a workspace to begin analysis.</p>
        </div>
      </div>
    )
  }

  return (
    <div className="p-6 max-w-6xl mx-auto space-y-6">
      <div className="flex items-center justify-between">
        <div>
          <h1 className="text-xl font-semibold flex items-center gap-2">
            <Users className="w-5 h-5" />
            Group Comparison
            <AnalysisHelp tool="signers" />
          </h1>
          <p className="text-sm text-muted-foreground mt-1">
            Compare linguistic metrics across signers, regions, or any metadata tag.
          </p>
        </div>
      </div>

      {/* Grouping controls */}
      <div className="flex items-center gap-3 flex-wrap">
        <label className="text-sm font-medium">Group by:</label>
        <select
          value={groupBy}
          onChange={(e) => {
            setGroupBy(e.target.value as 'participant' | 'metadata')
            setExpandedGroup(null)
          }}
          className="rounded border bg-background px-2 py-1.5 text-sm"
        >
          <option value="participant">Signer (participant)</option>
          <option value="metadata">Metadata field</option>
        </select>

        {groupBy === 'metadata' && (
          <select
            value={metadataKey}
            onChange={(e) => {
              setMetadataKey(e.target.value)
              setExpandedGroup(null)
            }}
            className="rounded border bg-background px-2 py-1.5 text-sm"
          >
            <option value="">Select field...</option>
            {metaKeys?.map((k) => (
              <option key={k.key} value={k.key}>
                {k.key} ({k.file_count} files)
              </option>
            ))}
          </select>
        )}

        <SourceFilter value={source} onChange={setSource} className="ml-auto" />
      </div>

      {isLoading ? (
        <div className="border p-8 text-center">
          <Loader2 className="w-6 h-6 animate-spin mx-auto" />
        </div>
      ) : isError ? (
        <div className="border border-destructive/50 bg-destructive/10 p-4 text-destructive">
          Error: {(error as Error).message}
        </div>
      ) : data && data.groups.length > 0 ? (
        <div className="space-y-4">
          {/* Summary stats */}
          <div className="flex items-center gap-3">
            <Card className="flex-1">
              <CardContent className="pt-4">
                <div className="text-xl font-bold font-mono">{data.groups.length}</div>
                <div className="text-xs text-muted-foreground">Groups</div>
              </CardContent>
            </Card>
            <Card className="flex-1">
              <CardContent className="pt-4">
                <div className="text-xl font-bold font-mono">
                  {data.groups.reduce((s, g) => s + g.total_tokens, 0).toLocaleString()}
                </div>
                <div className="text-xs text-muted-foreground">Total Tokens</div>
              </CardContent>
            </Card>
          </div>

          {/* Comparison table */}
          <Card>
            <CardHeader className="pb-3">
              <CardTitle className="text-sm">
                Per-Group Metrics
                <span className="text-xs text-muted-foreground font-normal ml-2">
                  (click a row to see top glosses)
                </span>
              </CardTitle>
            </CardHeader>
            <CardContent className="p-0">
              <div className="max-h-[500px] overflow-auto">
                <table className="w-full text-sm">
                  <thead className="bg-muted sticky top-0 z-10">
                    <tr>
                      <th className="text-left px-3 py-2 font-medium cursor-pointer select-none hover:text-foreground" onClick={() => toggleSort('group_value')}>
                        {groupBy === 'participant' ? 'Signer' : metadataKey || 'Value'}{sortKey === 'group_value' ? (sortDir === 'asc' ? ' ↑' : ' ↓') : ''}
                      </th>
                      <th className="text-right px-3 py-2 font-medium cursor-pointer select-none hover:text-foreground" onClick={() => toggleSort('total_tokens')}>Tokens{sortKey === 'total_tokens' ? (sortDir === 'asc' ? ' ↑' : ' ↓') : ''}</th>
                      <th className="text-right px-3 py-2 font-medium cursor-pointer select-none hover:text-foreground" onClick={() => toggleSort('vocabulary_size')}>Vocab{sortKey === 'vocabulary_size' ? (sortDir === 'asc' ? ' ↑' : ' ↓') : ''}</th>
                      <th className="text-right px-3 py-2 font-medium cursor-pointer select-none hover:text-foreground" onClick={() => toggleSort('ttr')}>TTR{sortKey === 'ttr' ? (sortDir === 'asc' ? ' ↑' : ' ↓') : ''}</th>
                      <th className="text-right px-3 py-2 font-medium cursor-pointer select-none hover:text-foreground" onClick={() => toggleSort('avg_duration_ms')}>Avg (ms){sortKey === 'avg_duration_ms' ? (sortDir === 'asc' ? ' ↑' : ' ↓') : ''}</th>
                      <th className="text-right px-3 py-2 font-medium cursor-pointer select-none hover:text-foreground" onClick={() => toggleSort('file_count')}>Files{sortKey === 'file_count' ? (sortDir === 'asc' ? ' ↑' : ' ↓') : ''}</th>
                    </tr>
                  </thead>
                  <tbody>
                    {sortedGroups.map((group) => {
                      const ttr = group.ttr.toFixed(3)
                      const isExpanded = expandedGroup === group.group_value
                      return (
                        <>
                          <tr
                            key={group.group_value}
                            className="border-t hover:bg-muted/20 cursor-pointer"
                            onClick={() => setExpandedGroup(isExpanded ? null : group.group_value)}
                          >
                            <td className="px-3 py-1.5 font-mono flex items-center gap-1.5">
                              <ChevronDown className={`w-3.5 h-3.5 transition-transform ${isExpanded ? '' : '-rotate-90'}`} />
                              {group.group_value}
                            </td>
                            <td className="px-3 py-1.5 text-right font-mono">{group.total_tokens.toLocaleString()}</td>
                            <td className="px-3 py-1.5 text-right font-mono">{group.vocabulary_size.toLocaleString()}</td>
                            <td className="px-3 py-1.5 text-right font-mono text-muted-foreground">{ttr}</td>
                            <td className="px-3 py-1.5 text-right font-mono text-muted-foreground">{group.avg_duration_ms.toFixed(0)}</td>
                            <td className="px-3 py-1.5 text-right font-mono text-muted-foreground">{group.file_count}</td>
                          </tr>
                          {isExpanded && topGlosses && (
                            <tr key={`${group.group_value}-detail`}>
                              <td colSpan={6} className="px-6 py-3 bg-muted/10 border-t">
                                <div className="text-xs text-muted-foreground mb-2">
                                  Top glosses for {group.group_value}:
                                </div>
                                <div className="flex flex-wrap gap-1.5">
                                  {topGlosses.glosses.slice(0, 20).map((g) => (
                                    <span key={g.gloss} className="inline-flex items-center gap-1 rounded border px-2 py-0.5 text-xs font-mono bg-background">
                                      <ClickableGloss gloss={g.gloss} category="gloss" className="hover:underline cursor-pointer" />
                                      <span className="text-muted-foreground">{g.freq}</span>
                                    </span>
                                  ))}
                                </div>
                              </td>
                            </tr>
                          )}
                        </>
                      )
                    })}
                  </tbody>
                </table>
              </div>
            </CardContent>
          </Card>
        </div>
      ) : data && data.groups.length === 0 ? (
        <div className="border p-8 text-center text-muted-foreground">
          <p className="font-medium">No groups found</p>
          <p className="text-sm mt-1">
            {groupBy === 'participant'
              ? 'No signer/participant data is available. Try extracting signer IDs from file paths first.'
              : 'No metadata values found for this key. Extract metadata from file paths using the workspace page.'}
          </p>
        </div>
      ) : null}
    </div>
  )
}

export default SignerComparisonAnalysis
