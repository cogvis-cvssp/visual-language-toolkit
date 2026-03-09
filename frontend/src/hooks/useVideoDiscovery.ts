import { useQuery } from '@tanstack/react-query'
import * as api from '@/api'

export function useVideoDiscovery(rootPath: string, enabled = true) {
  return useQuery({
    queryKey: ['videos', rootPath],
    queryFn: () => api.discoverVideos(rootPath),
    enabled: enabled && !!rootPath,
  })
}

export function useVideoInfo(path: string, enabled = true) {
  return useQuery({
    queryKey: ['video-info', path],
    queryFn: () => api.getVideoInfo(path),
    enabled: enabled && !!path,
  })
}
