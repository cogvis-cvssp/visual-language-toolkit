import { useQuery } from '@tanstack/react-query'

// ============================================================================
// Types
// ============================================================================

interface WaveformResponse {
  peaks: [number, number][]
  duration: number
  sample_rate: number
  num_samples: number
}

interface UseWaveformResult {
  peaks: [number, number][]
  duration: number
  isLoading: boolean
  error: Error | null
}

// ============================================================================
// API
// ============================================================================

const API_BASE = '/api'
const NUM_SAMPLES = 8000

async function fetchWaveform(videoPath: string): Promise<WaveformResponse> {
  const url = `${API_BASE}/audio/waveform?path=${encodeURIComponent(videoPath)}&samples=${NUM_SAMPLES}`
  const controller = new AbortController()
  const timeoutId = setTimeout(() => controller.abort(), 30000)

  try {
    const response = await fetch(url, { signal: controller.signal })
    clearTimeout(timeoutId)
    if (!response.ok) {
      const err = await response.json().catch(() => ({ detail: response.statusText }))
      throw new Error(err.detail || `Waveform fetch failed: ${response.status}`)
    }
    return response.json()
  } catch (error) {
    clearTimeout(timeoutId)
    if (error instanceof Error && error.name === 'AbortError') {
      throw new Error('Waveform request timed out')
    }
    throw error
  }
}

// ============================================================================
// Hook
// ============================================================================

export function useWaveform(videoPath: string | undefined): UseWaveformResult {
  const { data, isLoading, error } = useQuery({
    queryKey: ['waveform', videoPath],
    queryFn: () => fetchWaveform(videoPath!),
    enabled: !!videoPath,
    staleTime: Infinity,
    gcTime: 30 * 60 * 1000, // 30 min cache
    retry: 1,
  })

  return {
    peaks: data?.peaks ?? [],
    duration: data?.duration ?? 0,
    isLoading,
    error: error as Error | null,
  }
}
