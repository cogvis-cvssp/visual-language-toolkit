import { useQuery } from '@tanstack/react-query'
import * as api from '@/api'

export function usePoses(
  path: string,
  startFrame = 0,
  endFrame?: number,
  subsample = 1,
  enabled = true
) {
  return useQuery({
    queryKey: ['poses', path, startFrame, endFrame, subsample],
    queryFn: () => api.loadPoses(path, startFrame, endFrame, subsample),
    enabled: enabled && !!path,
  })
}

export function usePoseFrame(path: string, frame: number, enabled = true) {
  return useQuery({
    queryKey: ['pose-frame', path, frame],
    queryFn: () => api.getPoseFrame(path, frame),
    enabled: enabled && !!path && frame >= 0,
  })
}

export function usePoseMetadata(path: string, enabled = true) {
  return useQuery({
    queryKey: ['pose-metadata', path],
    queryFn: () => api.getPoseMetadata(path),
    enabled: enabled && !!path,
  })
}
