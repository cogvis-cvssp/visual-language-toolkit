import { type ClassValue, clsx } from 'clsx'
import { twMerge } from 'tailwind-merge'

export function cn(...inputs: ClassValue[]) {
  return twMerge(clsx(inputs))
}

export function formatTime(seconds: number): string {
  const mins = Math.floor(seconds / 60)
  const secs = Math.floor(seconds % 60)
  const ms = Math.floor((seconds % 1) * 100)
  return `${mins.toString().padStart(2, '0')}:${secs.toString().padStart(2, '0')}.${ms.toString().padStart(2, '0')}`
}

export function formatDuration(seconds: number): string {
  if (seconds < 60) {
    return `${seconds.toFixed(1)}s`
  }
  const mins = Math.floor(seconds / 60)
  const secs = Math.floor(seconds % 60)
  return `${mins}m ${secs}s`
}

export function formatFileSize(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`
  if (bytes < 1024 * 1024 * 1024) return `${(bytes / (1024 * 1024)).toFixed(1)} MB`
  return `${(bytes / (1024 * 1024 * 1024)).toFixed(2)} GB`
}

export function formatPercentage(value: number): string {
  return `${(value * 100).toFixed(1)}%`
}

export function getSegmentColor(tier: string, index?: number): string {
  const colors = [
    'bg-blue-500',
    'bg-green-500',
    'bg-purple-500',
    'bg-orange-500',
    'bg-pink-500',
    'bg-cyan-500',
    'bg-yellow-500',
    'bg-red-500',
  ]

  // Use tier name hash for consistent colors
  if (tier) {
    let hash = 0
    for (let i = 0; i < tier.length; i++) {
      hash = tier.charCodeAt(i) + ((hash << 5) - hash)
    }
    return colors[Math.abs(hash) % colors.length]
  }

  return colors[(index ?? 0) % colors.length]
}

export function getConfidenceColor(confidence: number): string {
  if (confidence >= 0.9) return 'text-green-500'
  if (confidence >= 0.7) return 'text-yellow-500'
  if (confidence >= 0.5) return 'text-orange-500'
  return 'text-red-500'
}

export function debounce<T extends (...args: unknown[]) => unknown>(
  func: T,
  wait: number
): (...args: Parameters<T>) => void {
  let timeout: ReturnType<typeof setTimeout> | null = null

  return function executedFunction(...args: Parameters<T>) {
    const later = () => {
      timeout = null
      func(...args)
    }

    if (timeout) {
      clearTimeout(timeout)
    }
    timeout = setTimeout(later, wait)
  }
}

export function throttle<T extends (...args: unknown[]) => unknown>(
  func: T,
  limit: number
): (...args: Parameters<T>) => void {
  let inThrottle: boolean

  return function executedFunction(this: unknown, ...args: Parameters<T>) {
    if (!inThrottle) {
      func.apply(this, args)
      inThrottle = true
      setTimeout(() => (inThrottle = false), limit)
    }
  }
}

// Skeleton connection definitions for pose visualization
export const MEDIAPIPE_BODY_CONNECTIONS: [number, number][] = [
  [0, 1], [1, 2], [2, 3], [3, 7],  // Right eye
  [0, 4], [4, 5], [5, 6], [6, 8],  // Left eye
  [9, 10],  // Mouth
  [11, 12],  // Shoulders
  [11, 13], [13, 15],  // Left arm
  [12, 14], [14, 16],  // Right arm
  [15, 17], [15, 19], [15, 21], [17, 19],  // Left hand
  [16, 18], [16, 20], [16, 22], [18, 20],  // Right hand
  [11, 23], [12, 24], [23, 24],  // Torso
  [23, 25], [25, 27], [27, 29], [27, 31], [29, 31],  // Left leg
  [24, 26], [26, 28], [28, 30], [28, 32], [30, 32],  // Right leg
]

export const HAND_CONNECTIONS: [number, number][] = [
  [0, 1], [1, 2], [2, 3], [3, 4],  // Thumb
  [0, 5], [5, 6], [6, 7], [7, 8],  // Index
  [0, 9], [9, 10], [10, 11], [11, 12],  // Middle
  [0, 13], [13, 14], [14, 15], [15, 16],  // Ring
  [0, 17], [17, 18], [18, 19], [19, 20],  // Pinky
  [5, 9], [9, 13], [13, 17],  // Palm
]
