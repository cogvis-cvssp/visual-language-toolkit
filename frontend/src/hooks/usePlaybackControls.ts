import { useState, useCallback } from 'react'

export const PLAYBACK_SPEEDS = [0.25, 0.5, 0.75, 1, 1.25, 1.5, 2]

export function usePlaybackControls(
  currentTime: number,
  duration: number,
  setCurrentTime: (time: number) => void,
  fps?: number,
) {
  const [playbackSpeed, setPlaybackSpeed] = useState(1)
  const [showSpeedDropdown, setShowSpeedDropdown] = useState(false)

  const skipFrames = useCallback((frames: number) => {
    const effectiveFps = fps || 25
    const newTime = Math.max(0, Math.min(duration, currentTime + frames / effectiveFps))
    setCurrentTime(newTime)
  }, [currentTime, duration, fps, setCurrentTime])

  const skipSeconds = useCallback((seconds: number) => {
    const newTime = Math.max(0, Math.min(duration, currentTime + seconds))
    setCurrentTime(newTime)
  }, [currentTime, duration, setCurrentTime])

  const changePlaybackSpeed = useCallback((delta: number) => {
    const currentIndex = PLAYBACK_SPEEDS.indexOf(playbackSpeed)
    const newIndex = Math.max(0, Math.min(PLAYBACK_SPEEDS.length - 1, currentIndex + delta))
    setPlaybackSpeed(PLAYBACK_SPEEDS[newIndex])
  }, [playbackSpeed])

  return {
    playbackSpeed,
    setPlaybackSpeed,
    showSpeedDropdown,
    setShowSpeedDropdown,
    skipFrames,
    skipSeconds,
    changePlaybackSpeed,
  }
}
