import { useState, useMemo, useCallback, useEffect } from 'react'
import { useQuery } from '@tanstack/react-query'
import { ChevronUp, ChevronDown, VideoOff, Loader2, Clock, User } from 'lucide-react'
import { Button } from '@/components/ui/Button'
import { VideoPlayer } from '@/components/VideoPlayer'
import * as api from '@/api'
import { formatTime } from '@/lib/utils'

interface Occurrence {
  label: string
  start_ms: number
  end_ms: number
  duration_ms: number
  participant: string
  file_path: string
  file_name: string
  file_stem: string
  tier: string
}

interface CompareViewProps {
  data: unknown
}

export function CompareView({ data }: CompareViewProps) {
  const byWorkspace = useMemo(() => {
    if (typeof data !== 'object' || data === null) return {}
    const obj = data as Record<string, unknown>
    const result: Record<string, Occurrence[]> = {}
    for (const [ws, val] of Object.entries(obj)) {
      if (Array.isArray(val)) {
        result[ws] = val.map((v) => ({
          label: String((v as Record<string, unknown>).label ?? ''),
          start_ms: Number((v as Record<string, unknown>).start_ms ?? 0),
          end_ms: Number((v as Record<string, unknown>).end_ms ?? 0),
          duration_ms: Number((v as Record<string, unknown>).duration_ms ?? 0),
          participant: String((v as Record<string, unknown>).participant ?? ''),
          file_path: String((v as Record<string, unknown>).file_path ?? ''),
          file_name: String((v as Record<string, unknown>).file_name ?? ''),
          file_stem: String((v as Record<string, unknown>).file_stem ?? ''),
          tier: String((v as Record<string, unknown>).tier ?? ''),
        }))
      }
    }
    return result
  }, [data])

  const workspaceNames = Object.keys(byWorkspace)

  if (workspaceNames.length === 0) {
    return (
      <div className="mt-2 px-2.5 py-2 text-xs text-muted-foreground bg-muted/30 rounded-sm">
        No cross-workspace data returned
      </div>
    )
  }

  return (
    <div className="mt-3 border rounded-sm overflow-hidden">
      <div className="px-3 py-2 bg-muted/50 text-xs font-medium text-muted-foreground">
        Side-by-Side Comparison
      </div>
      <div
        className="grid gap-2 p-2"
        style={{
          gridTemplateColumns: `repeat(${Math.min(workspaceNames.length, 3)}, 1fr)`,
        }}
      >
        {workspaceNames.map((ws) => (
          <CompareColumn
            key={ws}
            workspace={ws}
            occurrences={byWorkspace[ws]}
          />
        ))}
      </div>
    </div>
  )
}

function CompareColumn({
  workspace,
  occurrences,
}: {
  workspace: string
  occurrences: Occurrence[]
}) {
  const [currentIndex, setCurrentIndex] = useState(0)

  const { data: matchData, isLoading: matchesLoading } = useQuery({
    queryKey: ['workspace-matches', workspace],
    queryFn: () => api.getWorkspaceMatches(workspace),
    staleTime: 5 * 60 * 1000,
  })

  const matches = matchData?.matches ?? []
  const occ = occurrences[currentIndex]

  if (!occ) {
    return (
      <div className="border rounded-sm p-3 text-center text-xs text-muted-foreground">
        <p className="font-mono font-bold mb-1">{workspace}</p>
        <p>No occurrences</p>
      </div>
    )
  }

  return (
    <div className="border rounded-sm p-2">
      {/* Header */}
      <div className="flex items-center justify-between mb-2">
        <span className="font-mono font-bold text-xs">{workspace}</span>
        <div className="flex items-center gap-0.5">
          <Button
            size="sm"
            variant="ghost"
            className="h-6 w-6 p-0"
            onClick={() => setCurrentIndex((i) => Math.max(0, i - 1))}
            disabled={currentIndex === 0}
          >
            <ChevronUp className="w-3 h-3" />
          </Button>
          <span className="text-[10px] text-muted-foreground">
            {currentIndex + 1}/{occurrences.length}
          </span>
          <Button
            size="sm"
            variant="ghost"
            className="h-6 w-6 p-0"
            onClick={() => setCurrentIndex((i) => Math.min(occurrences.length - 1, i + 1))}
            disabled={currentIndex >= occurrences.length - 1}
          >
            <ChevronDown className="w-3 h-3" />
          </Button>
        </div>
      </div>

      {/* Video */}
      <CompareVideoCell
        occurrence={occ}
        matches={matches}
        matchesLoading={matchesLoading}
      />

      {/* Metadata */}
      <div className="mt-2 space-y-0.5 text-[10px] text-muted-foreground">
        <div className="flex items-center gap-1">
          <Clock className="w-3 h-3" />
          {formatTime(occ.start_ms / 1000)} - {formatTime(occ.end_ms / 1000)}
          <span className="font-mono">({occ.duration_ms}ms)</span>
        </div>
        {occ.participant && (
          <div className="flex items-center gap-1">
            <User className="w-3 h-3" />
            {occ.participant}
          </div>
        )}
        <div className="font-mono truncate" title={occ.file_name}>
          {occ.file_name}
        </div>
      </div>
    </div>
  )
}

function resolveVideoFromMatches(
  elanPath: string,
  fileStem: string,
  matches: api.WorkspaceMatch[],
): string | undefined {
  const byElan = matches.find((m) => m.elan?.path === elanPath)
  if (byElan) return byElan.video.path

  if (fileStem) {
    const byStem = matches.find((m) => {
      const videoStem = m.video.name.replace(/\.[^.]+$/, '')
      return videoStem === fileStem
    })
    if (byStem) return byStem.video.path
  }

  return undefined
}

function CompareVideoCell({
  occurrence,
  matches,
  matchesLoading,
}: {
  occurrence: Occurrence
  matches: api.WorkspaceMatch[]
  matchesLoading: boolean
}) {
  const [currentTime, setCurrentTime] = useState(occurrence.start_ms / 1000)
  const [isPlaying, setIsPlaying] = useState(false)

  const videoPath = useMemo(
    () => resolveVideoFromMatches(occurrence.file_path, occurrence.file_stem, matches),
    [occurrence.file_path, occurrence.file_stem, matches]
  )

  const videoSrc = videoPath ? api.getVideoStreamUrl(videoPath) : undefined
  const startSec = occurrence.start_ms / 1000
  const endSec = occurrence.end_ms / 1000

  useEffect(() => {
    setCurrentTime(startSec)
    setIsPlaying(false)
  }, [startSec, occurrence.file_path])

  const handleTimeUpdate = useCallback(
    (time: number) => {
      setCurrentTime(time)
      if (endSec > 0 && time >= endSec) {
        setCurrentTime(startSec)
      }
    },
    [startSec, endSec]
  )

  if (matchesLoading) {
    return (
      <div className="aspect-video bg-muted flex items-center justify-center rounded-sm">
        <Loader2 className="w-4 h-4 animate-spin text-muted-foreground" />
      </div>
    )
  }

  if (!videoSrc) {
    return (
      <div className="aspect-video bg-muted flex items-center justify-center rounded-sm">
        <div className="text-center text-muted-foreground">
          <VideoOff className="w-5 h-5 mx-auto mb-1 opacity-50" />
          <p className="text-[10px]">Video not found</p>
        </div>
      </div>
    )
  }

  return (
    <VideoPlayer
      src={videoSrc}
      currentTime={currentTime}
      isPlaying={isPlaying}
      onTimeUpdate={handleTimeUpdate}
      onPlayPause={setIsPlaying}
      className="aspect-video"
    />
  )
}
