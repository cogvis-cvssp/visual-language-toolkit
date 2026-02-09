import { useState, useCallback } from 'react'
import { useSearchParams } from 'react-router-dom'

export type StudioMode = 'view' | 'segment' | 'annotate'

export function useStudioMode() {
  const [searchParams, setSearchParams] = useSearchParams()
  const modeParam = searchParams.get('mode')
  const initialMode: StudioMode =
    modeParam === 'segment' ? 'segment' :
    modeParam === 'annotate' ? 'annotate' : 'view'
  const [mode, setMode] = useState<StudioMode>(initialMode)

  const handleModeChange = useCallback((newMode: StudioMode) => {
    setMode(newMode)
    if (newMode === 'view') {
      setSearchParams({}, { replace: true })
    } else {
      setSearchParams({ mode: newMode }, { replace: true })
    }
  }, [setSearchParams])

  return { mode, searchParams, handleModeChange }
}
