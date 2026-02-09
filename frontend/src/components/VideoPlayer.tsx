import React, { useRef, useEffect, useCallback, useState } from 'react'
import { Play, Pause, SkipBack, SkipForward, Volume2, VolumeX, Maximize, PictureInPicture2 } from 'lucide-react'
import { cn, formatTime } from '@/lib/utils'
import { Button } from './ui/Button'

interface VideoPlayerProps {
  src?: string
  currentTime: number
  isPlaying: boolean
  onTimeUpdate: (time: number) => void
  onPlayPause: (playing: boolean) => void
  onDurationChange?: (duration: number) => void
  playbackRate?: number
  className?: string
  overlay?: React.ReactNode
  /** URL of the skeleton overlay video */
  overlaySrc?: string
  /** Whether to show the overlay video on top */
  showOverlay?: boolean
  /** Callback to expose the video element ref to parent */
  onVideoRef?: (el: HTMLVideoElement | null) => void
  /** Whether PiP is currently active (controls button highlight) */
  isPiP?: boolean
  /** Callback to toggle PiP mode */
  onPiPToggle?: () => void
  /** Whether PiP is supported by the browser */
  pipSupported?: boolean
}

export function VideoPlayer({
  src,
  currentTime,
  isPlaying,
  onTimeUpdate,
  onPlayPause,
  onDurationChange,
  playbackRate = 1,
  className,
  overlay,
  overlaySrc,
  showOverlay = false,
  onVideoRef,
  isPiP = false,
  onPiPToggle,
  pipSupported = false,
}: VideoPlayerProps) {
  const videoRef = useRef<HTMLVideoElement>(null)
  const overlayVideoRef = useRef<HTMLVideoElement>(null)
  const [isMuted, setIsMuted] = useState(true)
  const [duration, setDuration] = useState(0)

  // Expose video ref to parent
  useEffect(() => {
    onVideoRef?.(videoRef.current)
    return () => onVideoRef?.(null)
  }, [onVideoRef])

  // Sync playback rate
  useEffect(() => {
    if (videoRef.current) {
      videoRef.current.playbackRate = playbackRate
    }
    if (overlayVideoRef.current) {
      overlayVideoRef.current.playbackRate = playbackRate
    }
  }, [playbackRate])

  // Sync video time with external state
  useEffect(() => {
    if (videoRef.current && Math.abs(videoRef.current.currentTime - currentTime) > 0.1) {
      videoRef.current.currentTime = currentTime
    }
    if (overlayVideoRef.current && Math.abs(overlayVideoRef.current.currentTime - currentTime) > 0.1) {
      overlayVideoRef.current.currentTime = currentTime
    }
  }, [currentTime])

  // Sync play state
  useEffect(() => {
    if (videoRef.current) {
      if (isPlaying) {
        videoRef.current.play().catch(() => {
          // Autoplay blocked
          onPlayPause(false)
        })
      } else {
        videoRef.current.pause()
      }
    }
    // Sync overlay video play state
    if (overlayVideoRef.current) {
      if (isPlaying && showOverlay) {
        overlayVideoRef.current.play().catch(() => {})
      } else {
        overlayVideoRef.current.pause()
      }
    }
  }, [isPlaying, onPlayPause, showOverlay])

  // When overlay visibility changes, sync time and play state
  useEffect(() => {
    if (overlayVideoRef.current && videoRef.current) {
      overlayVideoRef.current.currentTime = videoRef.current.currentTime
      if (showOverlay && isPlaying) {
        overlayVideoRef.current.play().catch(() => {})
      } else {
        overlayVideoRef.current.pause()
      }
    }
  }, [showOverlay, isPlaying])

  const handleTimeUpdate = useCallback(() => {
    if (videoRef.current) {
      onTimeUpdate(videoRef.current.currentTime)
    }
  }, [onTimeUpdate])

  const handleLoadedMetadata = useCallback(() => {
    if (videoRef.current) {
      const dur = videoRef.current.duration
      setDuration(dur)
      onDurationChange?.(dur)
    }
  }, [onDurationChange])

  const handleSkip = useCallback((seconds: number) => {
    if (videoRef.current) {
      const newTime = Math.max(0, Math.min(duration, videoRef.current.currentTime + seconds))
      videoRef.current.currentTime = newTime
      onTimeUpdate(newTime)
    }
  }, [duration, onTimeUpdate])

  const handleFullscreen = useCallback(() => {
    const container = videoRef.current?.parentElement
    if (container) {
      if (document.fullscreenElement) {
        document.exitFullscreen()
      } else {
        container.requestFullscreen()
      }
    }
  }, [])

  const handleEnded = useCallback(() => {
    onPlayPause(false)
  }, [onPlayPause])

  if (!src) {
    return (
      <div className={cn('bg-background rounded-sm flex items-center justify-center', className)}>
        <div className="text-muted-foreground">No video loaded</div>
      </div>
    )
  }

  return (
    <div className={cn('video-container relative bg-black rounded-sm overflow-hidden', className)}>
      <video
        ref={videoRef}
        src={src}
        className="w-full h-full object-contain"
        muted={isMuted}
        onTimeUpdate={handleTimeUpdate}
        onLoadedMetadata={handleLoadedMetadata}
        onEnded={handleEnded}
        onClick={() => onPlayPause(!isPlaying)}
      />

      {/* Overlay video (skeleton composited) */}
      {overlaySrc && (
        <video
          ref={overlayVideoRef}
          src={overlaySrc}
          className={cn(
            'absolute inset-0 w-full h-full object-contain transition-opacity duration-200 pointer-events-none',
            showOverlay ? 'opacity-100' : 'opacity-0'
          )}
          muted
        />
      )}

      {/* Optional React overlay (e.g., pose skeleton component) */}
      {overlay && (
        <div className="absolute inset-0 pointer-events-none">
          {overlay}
        </div>
      )}

      {/* Controls */}
      <div className="video-controls absolute bottom-0 left-0 right-0 bg-gradient-to-t from-black/80 to-transparent p-4">
        <div className="flex items-center gap-2">
          {/* Play/Pause */}
          <Button
            variant="ghost"
            size="icon"
            className="text-white hover:bg-white/20"
            onClick={() => onPlayPause(!isPlaying)}
          >
            {isPlaying ? (
              <Pause className="w-5 h-5" />
            ) : (
              <Play className="w-5 h-5" />
            )}
          </Button>

          {/* Skip buttons */}
          <Button
            variant="ghost"
            size="icon"
            className="text-white hover:bg-white/20"
            onClick={() => handleSkip(-5)}
          >
            <SkipBack className="w-4 h-4" />
          </Button>
          <Button
            variant="ghost"
            size="icon"
            className="text-white hover:bg-white/20"
            onClick={() => handleSkip(5)}
          >
            <SkipForward className="w-4 h-4" />
          </Button>

          {/* Time display */}
          <span className="text-white text-sm ml-2">
            {formatTime(currentTime)} / {formatTime(duration)}
          </span>

          <div className="flex-1" />

          {/* Volume */}
          <Button
            variant="ghost"
            size="icon"
            className="text-white hover:bg-white/20"
            onClick={() => setIsMuted(!isMuted)}
          >
            {isMuted ? (
              <VolumeX className="w-5 h-5" />
            ) : (
              <Volume2 className="w-5 h-5" />
            )}
          </Button>

          {/* Picture-in-Picture */}
          {pipSupported && onPiPToggle && (
            <Button
              variant="ghost"
              size="icon"
              className={cn('text-white hover:bg-white/20', isPiP && 'bg-white/20')}
              onClick={onPiPToggle}
              title={isPiP ? 'Exit Picture-in-Picture' : 'Picture-in-Picture'}
            >
              <PictureInPicture2 className="w-5 h-5" />
            </Button>
          )}

          {/* Fullscreen */}
          <Button
            variant="ghost"
            size="icon"
            className="text-white hover:bg-white/20"
            onClick={handleFullscreen}
          >
            <Maximize className="w-5 h-5" />
          </Button>
        </div>
      </div>
    </div>
  )
}
