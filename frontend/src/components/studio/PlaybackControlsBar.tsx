import {
  Play, Pause, SkipBack, SkipForward,
  Gauge, ChevronDown,
} from 'lucide-react'
import { Button } from '@/components/ui/Button'
import { Tooltip } from '@/components/ui/Tooltip'
import { Card, CardContent } from '@/components/ui/Card'
import { cn, formatTime } from '@/lib/utils'
import { PLAYBACK_SPEEDS } from '@/hooks/usePlaybackControls'

interface PlaybackControlsBarProps {
  currentTime: number
  duration: number
  currentFrame: number
  totalFrames: number | undefined
  isPlaying: boolean
  playbackSpeed: number
  showSpeedDropdown: boolean
  onPlayPause: () => void
  onSkipFrames: (n: number) => void
  onSetPlaybackSpeed: (speed: number) => void
  onToggleSpeedDropdown: () => void
  disabled: boolean
}

export function PlaybackControlsBar({
  currentTime, duration, currentFrame, totalFrames,
  isPlaying, playbackSpeed, showSpeedDropdown,
  onPlayPause, onSkipFrames, onSetPlaybackSpeed, onToggleSpeedDropdown,
  disabled,
}: PlaybackControlsBarProps) {
  return (
    <Card variant="technical">
      <CardContent className="py-2 px-3">
        <div className="flex items-center gap-2">
          <div className="flex items-center gap-0.5">
            <Tooltip content="Skip back 10 frames">
              <Button variant="ghost" size="icon" className="h-9 w-9" onClick={() => onSkipFrames(-10)} disabled={disabled}><SkipBack className="w-4 h-4" /></Button>
            </Tooltip>
            <Tooltip content="Previous frame (J)">
              <Button variant="ghost" size="sm" className="h-9 w-9 font-mono text-sm" onClick={() => onSkipFrames(-1)} disabled={disabled}>-1</Button>
            </Tooltip>
            <Tooltip content="Play/Pause (Space)">
              <Button variant="default" size="icon" className="h-10 w-10 shadow-md" onClick={onPlayPause} disabled={disabled}>
                {isPlaying ? <Pause className="w-4 h-4" /> : <Play className="w-4 h-4" />}
              </Button>
            </Tooltip>
            <Tooltip content="Next frame (K)">
              <Button variant="ghost" size="sm" className="h-9 w-9 font-mono text-sm" onClick={() => onSkipFrames(1)} disabled={disabled}>+1</Button>
            </Tooltip>
            <Tooltip content="Skip forward 10 frames">
              <Button variant="ghost" size="icon" className="h-9 w-9" onClick={() => onSkipFrames(10)} disabled={disabled}><SkipForward className="w-4 h-4" /></Button>
            </Tooltip>
          </div>
          <div className="h-4 w-px bg-border mx-1" />
          <div className="relative">
            <Tooltip content="Playback speed ([ / ])">
              <Button variant="ghost" size="sm" className="h-9 font-mono text-sm" onClick={onToggleSpeedDropdown}>
                <Gauge className="w-4 h-4 mr-1" />{playbackSpeed}x<ChevronDown className="w-3 h-3 ml-1" />
              </Button>
            </Tooltip>
            {showSpeedDropdown && (
              <div className="absolute bottom-full left-0 mb-1 bg-card border shadow-lg z-50">
                {PLAYBACK_SPEEDS.map((speed) => (
                  <button key={speed} className={cn('block w-full px-3 py-1.5 text-sm font-mono text-left hover:bg-muted', speed === playbackSpeed && 'bg-primary/10 text-primary')} onClick={() => onSetPlaybackSpeed(speed)}>
                    {speed}x
                  </button>
                ))}
              </div>
            )}
          </div>
          <div className="flex-1" />
          <div className="bg-muted/30 rounded border border-border py-1 px-3">
            <span className="text-xs text-muted-foreground mr-2">Time</span>
            <span className="font-mono text-base font-medium">{formatTime(currentTime)} / {formatTime(duration)}</span>
          </div>
          <div className="bg-muted/30 rounded border border-border py-1 px-3">
            <span className="text-xs text-muted-foreground mr-2">Frame</span>
            <span className="font-mono text-base font-medium">{currentFrame} / {totalFrames ?? '?'}</span>
          </div>
        </div>
      </CardContent>
    </Card>
  )
}
