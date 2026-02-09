import { useState, useCallback, useEffect, type RefObject } from 'react'

/**
 * Hook for Browser Picture-in-Picture API.
 * Provides enter/exit controls and syncs state when the user
 * closes PiP via browser chrome.
 */
export function usePictureInPicture(videoRef: RefObject<HTMLVideoElement | null>) {
  const [isPiP, setIsPiP] = useState(false)
  const supported =
    typeof document !== 'undefined' && 'pictureInPictureEnabled' in document && document.pictureInPictureEnabled

  const enterPiP = useCallback(async () => {
    if (!videoRef.current || !supported) return
    try {
      await videoRef.current.requestPictureInPicture()
      setIsPiP(true)
    } catch (err) {
      console.warn('PiP not available:', err)
    }
  }, [videoRef, supported])

  const exitPiP = useCallback(async () => {
    if (document.pictureInPictureElement) {
      await document.exitPictureInPicture()
      setIsPiP(false)
    }
  }, [])

  const togglePiP = useCallback(async () => {
    if (isPiP) {
      await exitPiP()
    } else {
      await enterPiP()
    }
  }, [isPiP, enterPiP, exitPiP])

  // Sync state when user closes PiP via browser chrome
  useEffect(() => {
    const video = videoRef.current
    if (!video) return
    const handleLeave = () => setIsPiP(false)
    const handleEnter = () => setIsPiP(true)
    video.addEventListener('leavepictureinpicture', handleLeave)
    video.addEventListener('enterpictureinpicture', handleEnter)
    return () => {
      video.removeEventListener('leavepictureinpicture', handleLeave)
      video.removeEventListener('enterpictureinpicture', handleEnter)
    }
  }, [videoRef])

  return { isPiP, enterPiP, exitPiP, togglePiP, supported }
}
