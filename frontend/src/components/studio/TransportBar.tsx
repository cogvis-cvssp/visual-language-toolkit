import { useCallback, useEffect, useRef, useState } from 'react'
import {
  SkipBack, SkipForward, Rewind, FastForward,
  ChevronLeft, ChevronRight, Play, Pause, Repeat,
} from 'lucide-react'
import { cn } from '@/lib/utils'

// ============================================================================
// Types
// ============================================================================

export interface TransportBarProps {
  currentTime: number
  duration: number
  isPlaying: boolean
  playbackRate: number
  fps?: number
  onSeek: (time: number) => void
  onPlayPause: () => void
  onPlaybackRateChange: (rate: number) => void
  /** External A-B loop state (controlled mode). If omitted, uses internal state. */
  loopInPoint?: number | null
  loopOutPoint?: number | null
  loopActive?: boolean
  onSetInPoint?: (time: number | null) => void
  onSetOutPoint?: (time: number | null) => void
  onToggleLoop?: () => void
  className?: string
}

interface ABLoop {
  inPoint: number | null
  outPoint: number | null
  isLooping: boolean
}

// ============================================================================
// Timecode Helpers
// ============================================================================

function formatTimecode(seconds: number): string {
  if (!isFinite(seconds) || seconds < 0) return '00:00.000'
  const mins = Math.floor(seconds / 60)
  const secs = seconds % 60
  return `${String(mins).padStart(2, '0')}:${secs.toFixed(3).padStart(6, '0')}`
}

function parseTimecode(str: string): number | null {
  const match = str.match(/^(\d+):(\d+\.?\d*)$/)
  if (!match) return null
  const result = parseInt(match[1]) * 60 + parseFloat(match[2])
  return isFinite(result) && result >= 0 ? result : null
}

// ============================================================================
// Speed Presets
// ============================================================================

const SPEED_PRESETS = [0.25, 0.5, 0.75, 1.0, 1.5, 2.0]

function nextSpeed(current: number, direction: 1 | -1): number {
  const idx = SPEED_PRESETS.indexOf(current)
  if (idx === -1) return 1.0
  const next = idx + direction
  if (next < 0 || next >= SPEED_PRESETS.length) return current
  return SPEED_PRESETS[next]
}

// ============================================================================
// Sub-components
// ============================================================================

function TransportButton({
  onClick,
  title,
  active,
  className,
  children,
}: {
  onClick: () => void
  title: string
  active?: boolean
  className?: string
  children: React.ReactNode
}) {
  return (
    <button
      type="button"
      onClick={onClick}
      title={title}
      aria-label={title}
      aria-pressed={active}
      className={cn(
        'flex items-center justify-center h-8 w-8 rounded text-zinc-400 hover:text-zinc-100 hover:bg-zinc-800 transition-colors',
        active && 'text-blue-400 bg-zinc-800',
        className,
      )}
    >
      {children}
    </button>
  )
}

function EditableTimecode({
  value,
  onChange,
  label,
}: {
  value: number
  onChange: (time: number) => void
  label: string
}) {
  const [editing, setEditing] = useState(false)
  const [draft, setDraft] = useState('')
  const inputRef = useRef<HTMLInputElement>(null)

  const startEditing = useCallback(() => {
    setDraft(formatTimecode(value))
    setEditing(true)
  }, [value])

  useEffect(() => {
    if (editing && inputRef.current) {
      inputRef.current.focus()
      inputRef.current.select()
    }
  }, [editing])

  const commit = useCallback(() => {
    const parsed = parseTimecode(draft)
    if (parsed !== null) {
      onChange(parsed)
    }
    setEditing(false)
  }, [draft, onChange])

  const handleKeyDown = useCallback((e: React.KeyboardEvent) => {
    if (e.key === 'Enter') {
      commit()
    } else if (e.key === 'Escape') {
      setEditing(false)
    }
  }, [commit])

  if (editing) {
    return (
      <input
        ref={inputRef}
        type="text"
        value={draft}
        onChange={e => setDraft(e.target.value)}
        onBlur={commit}
        onKeyDown={handleKeyDown}
        className="font-mono text-xs bg-zinc-800 text-zinc-100 border border-zinc-600 rounded px-1 py-0.5 w-[80px] text-center outline-none focus:border-blue-500"
        aria-label={label}
      />
    )
  }

  return (
    <button
      type="button"
      onClick={startEditing}
      className="font-mono text-xs text-zinc-300 hover:text-zinc-100 cursor-text"
      title={`Click to edit ${label}`}
    >
      {formatTimecode(value)}
    </button>
  )
}

function EditableFrame({
  currentTime,
  fps,
  onSeek,
}: {
  currentTime: number
  fps: number
  onSeek: (time: number) => void
}) {
  const frame = Math.round(currentTime * fps)
  const [editing, setEditing] = useState(false)
  const [draft, setDraft] = useState('')
  const inputRef = useRef<HTMLInputElement>(null)

  const startEditing = useCallback(() => {
    setDraft(String(frame))
    setEditing(true)
  }, [frame])

  useEffect(() => {
    if (editing && inputRef.current) {
      inputRef.current.focus()
      inputRef.current.select()
    }
  }, [editing])

  const commit = useCallback(() => {
    const n = parseInt(draft, 10)
    if (isFinite(n) && n >= 0) {
      onSeek(n / fps)
    }
    setEditing(false)
  }, [draft, fps, onSeek])

  const handleKeyDown = useCallback((e: React.KeyboardEvent) => {
    if (e.key === 'Enter') commit()
    else if (e.key === 'Escape') setEditing(false)
  }, [commit])

  if (editing) {
    return (
      <input
        ref={inputRef}
        type="text"
        value={draft}
        onChange={e => setDraft(e.target.value)}
        onBlur={commit}
        onKeyDown={handleKeyDown}
        className="font-mono text-xs bg-zinc-800 text-zinc-100 border border-zinc-600 rounded px-1 py-0.5 w-[56px] text-center outline-none focus:border-blue-500"
        aria-label="Frame number"
      />
    )
  }

  return (
    <button
      type="button"
      onClick={startEditing}
      className="font-mono text-xs text-zinc-400 hover:text-zinc-100 cursor-text"
      title="Click to edit frame number"
    >
      F:{frame}
    </button>
  )
}

// ============================================================================
// TransportBar
// ============================================================================

export function TransportBar({
  currentTime,
  duration,
  isPlaying,
  playbackRate,
  fps = 30,
  onSeek,
  onPlayPause,
  onPlaybackRateChange,
  loopInPoint: externalIn,
  loopOutPoint: externalOut,
  loopActive: externalLoopActive,
  onSetInPoint: externalSetIn,
  onSetOutPoint: externalSetOut,
  onToggleLoop: externalToggleLoop,
  className,
}: TransportBarProps) {
  // Internal state for uncontrolled mode
  const [internalLoop, setInternalLoop] = useState<ABLoop>({
    inPoint: null,
    outPoint: null,
    isLooping: false,
  })

  // Determine if in controlled mode (external loop props provided)
  const isControlled = externalSetIn !== undefined
  const loop: ABLoop = isControlled
    ? { inPoint: externalIn ?? null, outPoint: externalOut ?? null, isLooping: externalLoopActive ?? false }
    : internalLoop

  const frameStep = 1 / fps

  // A-B loop enforcement (only for internal/uncontrolled mode -- external hook handles its own)
  useEffect(() => {
    if (isControlled) return
    if (
      internalLoop.isLooping &&
      internalLoop.inPoint !== null &&
      internalLoop.outPoint !== null &&
      currentTime >= internalLoop.outPoint
    ) {
      onSeek(internalLoop.inPoint)
    }
  }, [currentTime, internalLoop, onSeek, isControlled])

  // Transport-specific keyboard shortcuts (I/O/L for A-B loop)
  useEffect(() => {
    const handler = (e: KeyboardEvent) => {
      // Skip if user is typing in an input/textarea
      const tag = (e.target as HTMLElement).tagName
      if (tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT') return

      switch (e.key) {
        case 'i':
        case 'I':
          if (isControlled && externalSetIn) {
            externalSetIn(loop.inPoint !== null ? null : currentTime)
          } else {
            setInternalLoop(prev => ({
              ...prev,
              inPoint: prev.inPoint !== null ? null : currentTime,
            }))
          }
          break
        case 'o':
        case 'O':
          if (isControlled && externalSetOut) {
            externalSetOut(loop.outPoint !== null ? null : currentTime)
          } else {
            setInternalLoop(prev => ({
              ...prev,
              outPoint: prev.outPoint !== null ? null : currentTime,
            }))
          }
          break
        case 'l':
        case 'L':
          if (isControlled && externalToggleLoop) {
            externalToggleLoop()
          } else {
            setInternalLoop(prev => ({ ...prev, isLooping: !prev.isLooping }))
          }
          break
        case '[':
          onPlaybackRateChange(nextSpeed(playbackRate, -1))
          break
        case ']':
          onPlaybackRateChange(nextSpeed(playbackRate, 1))
          break
      }
    }

    window.addEventListener('keydown', handler)
    return () => window.removeEventListener('keydown', handler)
  }, [currentTime, playbackRate, onPlaybackRateChange, isControlled, externalSetIn, externalSetOut, externalToggleLoop, loop.inPoint, loop.outPoint])

  const goToStart = useCallback(() => onSeek(0), [onSeek])
  const goToEnd = useCallback(() => onSeek(duration), [onSeek, duration])
  const skipBack = useCallback(() => onSeek(Math.max(0, currentTime - 5)), [onSeek, currentTime])
  const skipForward = useCallback(() => onSeek(Math.min(duration, currentTime + 5)), [onSeek, currentTime, duration])
  const prevFrame = useCallback(() => onSeek(Math.max(0, currentTime - frameStep)), [onSeek, currentTime, frameStep])
  const nextFrame = useCallback(() => onSeek(Math.min(duration, currentTime + frameStep)), [onSeek, currentTime, duration, frameStep])

  const toggleInPoint = useCallback(() => {
    if (isControlled && externalSetIn) {
      externalSetIn(loop.inPoint !== null ? null : currentTime)
    } else {
      setInternalLoop(prev => ({
        ...prev,
        inPoint: prev.inPoint !== null ? null : currentTime,
      }))
    }
  }, [currentTime, isControlled, externalSetIn, loop.inPoint])

  const toggleOutPoint = useCallback(() => {
    if (isControlled && externalSetOut) {
      externalSetOut(loop.outPoint !== null ? null : currentTime)
    } else {
      setInternalLoop(prev => ({
        ...prev,
        outPoint: prev.outPoint !== null ? null : currentTime,
      }))
    }
  }, [currentTime, isControlled, externalSetOut, loop.outPoint])

  const toggleLoop = useCallback(() => {
    if (isControlled && externalToggleLoop) {
      externalToggleLoop()
    } else {
      setInternalLoop(prev => ({ ...prev, isLooping: !prev.isLooping }))
    }
  }, [isControlled, externalToggleLoop])

  const formatABPoint = (point: number | null) =>
    point !== null ? formatTimecode(point) : '--'

  return (
    <div
      role="toolbar"
      aria-label="Transport controls"
      className={cn(
        'flex items-center gap-1 bg-zinc-900 border-t border-zinc-800 px-3 h-11 select-none',
        className,
      )}
    >
      {/* Transport controls */}
      <div className="flex items-center gap-0.5">
        <TransportButton onClick={goToStart} title="Go to start (Home)">
          <SkipBack className="w-3.5 h-3.5" />
        </TransportButton>
        <TransportButton onClick={skipBack} title="Skip back 5s (Shift+Left)">
          <Rewind className="w-3.5 h-3.5" />
        </TransportButton>
        <TransportButton onClick={prevFrame} title="Previous frame (,)">
          <ChevronLeft className="w-4 h-4" />
        </TransportButton>
        <TransportButton
          onClick={onPlayPause}
          title="Play/Pause (Space)"
          className="h-9 w-9 bg-zinc-800 hover:bg-zinc-700"
        >
          {isPlaying
            ? <Pause className="w-4 h-4" />
            : <Play className="w-4 h-4 ml-0.5" />}
        </TransportButton>
        <TransportButton onClick={nextFrame} title="Next frame (.)">
          <ChevronRight className="w-4 h-4" />
        </TransportButton>
        <TransportButton onClick={skipForward} title="Skip forward 5s (Shift+Right)">
          <FastForward className="w-3.5 h-3.5" />
        </TransportButton>
        <TransportButton onClick={goToEnd} title="Go to end (End)">
          <SkipForward className="w-3.5 h-3.5" />
        </TransportButton>
      </div>

      {/* Separator */}
      <div className="w-px h-5 bg-zinc-700 mx-1.5" />

      {/* Timecode display */}
      <div className="flex items-center gap-1.5">
        <EditableTimecode
          value={currentTime}
          onChange={onSeek}
          label="current time"
        />
        <span className="text-zinc-600 text-xs">/</span>
        <span className="font-mono text-xs text-zinc-500">
          {formatTimecode(duration)}
        </span>
      </div>

      {/* Separator */}
      <div className="w-px h-5 bg-zinc-700 mx-1.5" />

      {/* Frame display */}
      <EditableFrame currentTime={currentTime} fps={fps} onSeek={onSeek} />

      {/* Separator */}
      <div className="w-px h-5 bg-zinc-700 mx-1.5" />

      {/* A-B Loop controls */}
      <div className="flex items-center gap-1">
        <button
          type="button"
          onClick={toggleInPoint}
          title="Set in-point (I)"
          aria-label={`Set in-point${loop.inPoint !== null ? ` at ${formatABPoint(loop.inPoint)}` : ''}`}
          className={cn(
            'font-mono text-xs px-1.5 py-0.5 rounded transition-colors',
            loop.inPoint !== null
              ? 'text-green-400 bg-green-900/30'
              : 'text-zinc-500 hover:text-zinc-300',
          )}
        >
          A:{formatABPoint(loop.inPoint)}
        </button>
        <button
          type="button"
          onClick={toggleOutPoint}
          title="Set out-point (O)"
          aria-label={`Set out-point${loop.outPoint !== null ? ` at ${formatABPoint(loop.outPoint)}` : ''}`}
          className={cn(
            'font-mono text-xs px-1.5 py-0.5 rounded transition-colors',
            loop.outPoint !== null
              ? 'text-red-400 bg-red-900/30'
              : 'text-zinc-500 hover:text-zinc-300',
          )}
        >
          B:{formatABPoint(loop.outPoint)}
        </button>
        <TransportButton
          onClick={toggleLoop}
          title="Toggle loop (L)"
          active={loop.isLooping}
        >
          <Repeat className="w-3.5 h-3.5" />
        </TransportButton>
      </div>

      {/* Flexible spacer */}
      <div className="flex-1" />

      {/* Speed presets: full list on wide viewports, compact on narrow */}
      <div className="hidden min-[900px]:flex items-center gap-0.5">
        {SPEED_PRESETS.map(speed => (
          <button
            key={speed}
            type="button"
            onClick={() => onPlaybackRateChange(speed)}
            title={`${speed}x playback speed`}
            aria-label={`${speed}x playback speed`}
            aria-pressed={speed === playbackRate}
            className={cn(
              'font-mono text-xs px-1.5 py-0.5 rounded transition-colors',
              speed === playbackRate
                ? 'text-blue-400 bg-blue-900/30'
                : 'text-zinc-500 hover:text-zinc-300',
            )}
          >
            {speed}x
          </button>
        ))}
      </div>
      {/* Compact speed control on narrow viewports */}
      <div className="flex min-[900px]:hidden items-center gap-0.5">
        <button
          type="button"
          onClick={() => onPlaybackRateChange(nextSpeed(playbackRate, -1))}
          title="Slower ([)"
          aria-label="Decrease playback speed"
          className="font-mono text-xs px-1 py-0.5 rounded text-zinc-500 hover:text-zinc-300 transition-colors"
        >
          -
        </button>
        <span className="font-mono text-xs text-blue-400 px-1">{playbackRate}x</span>
        <button
          type="button"
          onClick={() => onPlaybackRateChange(nextSpeed(playbackRate, 1))}
          title="Faster (])"
          aria-label="Increase playback speed"
          className="font-mono text-xs px-1 py-0.5 rounded text-zinc-500 hover:text-zinc-300 transition-colors"
        >
          +
        </button>
      </div>
    </div>
  )
}
