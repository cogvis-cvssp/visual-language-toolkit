import { useRef, useCallback } from 'react'
import * as api from '@/api'
import { Card, CardContent } from '@/components/ui/Card'
import { VideoPlayer } from '@/components/VideoPlayer'
import { usePictureInPicture } from '@/hooks/usePictureInPicture'
import { PiPPlaceholder } from './PiPPlaceholder'

interface VideoPanelProps {
  currentVideoPath: string | undefined
  currentTime: number
  isPlaying: boolean
  onTimeUpdate: (time: number) => void
  onPlayPause: (playing: boolean) => void
  onDurationChange: (duration: number) => void
  playbackSpeed: number
}

export function VideoPanel({
  currentVideoPath, currentTime, isPlaying,
  onTimeUpdate, onPlayPause, onDurationChange,
  playbackSpeed,
}: VideoPanelProps) {
  const videoElRef = useRef<HTMLVideoElement | null>(null)
  const { isPiP, togglePiP, supported: pipSupported } = usePictureInPicture(videoElRef)

  const handleVideoRef = useCallback((el: HTMLVideoElement | null) => {
    videoElRef.current = el
  }, [])

  return (
    <Card variant="technical">
      <CardContent className="p-0">
        {!currentVideoPath ? (
          <div className="aspect-video flex items-center justify-center bg-muted/50 text-muted-foreground text-sm">
            Choose a video to begin
          </div>
        ) : isPiP ? (
          <PiPPlaceholder onReturn={togglePiP} />
        ) : (
          <VideoPlayer
            src={api.getVideoStreamUrl(currentVideoPath)}
            currentTime={currentTime}
            isPlaying={isPlaying}
            onTimeUpdate={onTimeUpdate}
            onPlayPause={onPlayPause}
            onDurationChange={onDurationChange}
            playbackRate={playbackSpeed}
            className="aspect-video w-full shadow-lg"
            onVideoRef={handleVideoRef}
            isPiP={isPiP}
            onPiPToggle={togglePiP}
            pipSupported={pipSupported}
          />
        )}
      </CardContent>
    </Card>
  )
}
