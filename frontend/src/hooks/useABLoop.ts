import { useCallback, useEffect, useRef, useState } from 'react'

// ============================================================================
// Types
// ============================================================================

export interface ABLoopState {
  inPoint: number | null
  outPoint: number | null
  isLooping: boolean
}

export interface UseABLoopResult {
  inPoint: number | null
  outPoint: number | null
  isLooping: boolean
  setInPoint: (time: number | null) => void
  setOutPoint: (time: number | null) => void
  toggleLoop: () => void
  clearPoints: () => void
  playSelection: (start: number, end: number) => void
}

// ============================================================================
// Hook
// ============================================================================

/**
 * A-B loop playback hook.
 *
 * Tracks in/out points and, when looping is enabled, auto-seeks the video
 * back to inPoint when currentTime passes outPoint.
 */
export function useABLoop(
  currentTime: number,
  onSeek: (time: number) => void,
): UseABLoopResult {
  const [state, setState] = useState<ABLoopState>({
    inPoint: null,
    outPoint: null,
    isLooping: false,
  })

  // Use ref for onSeek to avoid re-triggering the effect when the callback changes
  const seekRef = useRef(onSeek)
  seekRef.current = onSeek

  // Loop enforcement: when looping and currentTime >= outPoint, seek to inPoint
  useEffect(() => {
    if (
      state.isLooping &&
      state.inPoint !== null &&
      state.outPoint !== null &&
      currentTime >= state.outPoint
    ) {
      seekRef.current(state.inPoint)
    }
  }, [currentTime, state.isLooping, state.inPoint, state.outPoint])

  const setInPoint = useCallback((time: number | null) => {
    setState(prev => ({ ...prev, inPoint: time }))
  }, [])

  const setOutPoint = useCallback((time: number | null) => {
    setState(prev => ({ ...prev, outPoint: time }))
  }, [])

  const toggleLoop = useCallback(() => {
    setState(prev => ({ ...prev, isLooping: !prev.isLooping }))
  }, [])

  const clearPoints = useCallback(() => {
    setState({ inPoint: null, outPoint: null, isLooping: false })
  }, [])

  const playSelection = useCallback((start: number, end: number) => {
    setState({ inPoint: start, outPoint: end, isLooping: true })
    seekRef.current(start)
  }, [])

  return {
    inPoint: state.inPoint,
    outPoint: state.outPoint,
    isLooping: state.isLooping,
    setInPoint,
    setOutPoint,
    toggleLoop,
    clearPoints,
    playSelection,
  }
}
