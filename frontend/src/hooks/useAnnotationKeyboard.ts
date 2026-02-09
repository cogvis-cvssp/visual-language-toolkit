import { useEffect, useCallback, useRef } from 'react'
import { useAnnotationStore } from '@/stores/useAnnotationStore'

// ============================================================================
// Types
// ============================================================================

export interface AnnotationKeyboardOptions {
  onPlayPause: () => void
  onSeek: (time: number) => void
  onSave: () => void
  currentTime: number
  duration: number
  fps: number
  enabled?: boolean
}

// ============================================================================
// Hook
// ============================================================================

export function useAnnotationKeyboard({
  onPlayPause,
  onSeek,
  onSave,
  currentTime,
  duration,
  fps,
  enabled = true,
}: AnnotationKeyboardOptions) {
  // Keep latest values in refs for the event handler
  const optionsRef = useRef({ currentTime, duration, fps })
  optionsRef.current = { currentTime, duration, fps }

  const handleKeyDown = useCallback(
    (e: KeyboardEvent) => {
      // Skip if user is typing in an input/textarea/contenteditable
      const target = e.target as HTMLElement
      if (
        target.tagName === 'INPUT' ||
        target.tagName === 'TEXTAREA' ||
        target.tagName === 'SELECT' ||
        target.isContentEditable
      ) {
        return
      }

      const { currentTime: time, duration: dur, fps: frameFps } = optionsRef.current
      const store = useAnnotationStore.getState()
      const ctrl = e.ctrlKey || e.metaKey
      const shift = e.shiftKey
      const frameStep = 1 / frameFps

      switch (e.key) {
        // ====================================================================
        // Navigation
        // ====================================================================

        case ' ':
          e.preventDefault()
          onPlayPause()
          break

        case ',':
          e.preventDefault()
          onSeek(Math.max(0, time - frameStep))
          break

        case '.':
          e.preventDefault()
          onSeek(Math.min(dur, time + frameStep))
          break

        case 'ArrowLeft':
          e.preventDefault()
          if (shift) {
            onSeek(Math.max(0, time - 5))
          } else {
            onSeek(Math.max(0, time - 0.1))
          }
          break

        case 'ArrowRight':
          e.preventDefault()
          if (shift) {
            onSeek(Math.min(dur, time + 5))
          } else {
            onSeek(Math.min(dur, time + 0.1))
          }
          break

        case 'Home':
          e.preventDefault()
          onSeek(0)
          break

        case 'End':
          e.preventDefault()
          onSeek(dur)
          break

        case 'ArrowUp': {
          e.preventDefault()
          // Select previous segment on active tier
          const activeTier = store.tiers.find(t => t.id === store.activeTierId)
          if (!activeTier) break
          const tierSegs = store.segments
            .filter(s => s.tier === activeTier.name)
            .sort((a, b) => a.start - b.start)
          if (tierSegs.length === 0) break

          const currentSel = [...store.selectedIds]
          if (currentSel.length === 0) {
            // Select the last segment before playhead
            const before = tierSegs.filter(s => s.start <= time)
            const seg = before[before.length - 1] || tierSegs[0]
            store.selectSegment(seg.id)
          } else {
            const firstSelId = currentSel[0]
            const idx = tierSegs.findIndex(s => s.id === firstSelId)
            if (idx > 0) store.selectSegment(tierSegs[idx - 1].id)
          }
          break
        }

        case 'ArrowDown': {
          e.preventDefault()
          const activeTierDown = store.tiers.find(t => t.id === store.activeTierId)
          if (!activeTierDown) break
          const tierSegsDown = store.segments
            .filter(s => s.tier === activeTierDown.name)
            .sort((a, b) => a.start - b.start)
          if (tierSegsDown.length === 0) break

          const currentSelDown = [...store.selectedIds]
          if (currentSelDown.length === 0) {
            // Select first segment after playhead
            const after = tierSegsDown.filter(s => s.start >= time)
            const seg = after[0] || tierSegsDown[tierSegsDown.length - 1]
            store.selectSegment(seg.id)
          } else {
            const lastSelId = currentSelDown[currentSelDown.length - 1]
            const idx = tierSegsDown.findIndex(s => s.id === lastSelId)
            if (idx < tierSegsDown.length - 1) store.selectSegment(tierSegsDown[idx + 1].id)
          }
          break
        }

        // ====================================================================
        // Selection
        // ====================================================================

        case 'Escape':
          e.preventDefault()
          store.deselectAll()
          break

        case 'a':
        case 'A':
          if (ctrl) {
            e.preventDefault()
            store.selectAll()
          }
          break

        // ====================================================================
        // Editing
        // ====================================================================

        case 'n':
        case 'N': {
          if (ctrl) break // Don't override browser new-window
          e.preventDefault()
          const activeForNew = store.tiers.find(t => t.id === store.activeTierId)
          if (!activeForNew) break
          store.addSegment({
            start: time,
            end: Math.min(dur, time + 0.5),
            label: '',
            tier: activeForNew.name,
            source: 'user',
          })
          break
        }

        case 'Delete':
        case 'Backspace': {
          if (store.selectedIds.size === 0) break
          e.preventDefault()
          store.deleteSegments([...store.selectedIds])
          break
        }

        case 'm':
        case 'M': {
          if (ctrl) break
          if (store.selectedIds.size < 2) break
          e.preventDefault()
          store.mergeSegments([...store.selectedIds])
          break
        }

        case 's':
        case 'S': {
          if (ctrl) {
            // Ctrl+S = Save
            e.preventDefault()
            onSave()
            break
          }
          // S without ctrl = split at playhead
          if (store.selectedIds.size !== 1) break
          e.preventDefault()
          const segId = [...store.selectedIds][0]
          store.splitSegment(segId, time)
          break
        }

        case 'z':
        case 'Z':
          if (ctrl && shift) {
            e.preventDefault()
            store.redo()
          } else if (ctrl) {
            e.preventDefault()
            store.undo()
          }
          break

        case 'y':
        case 'Y':
          if (ctrl) {
            e.preventDefault()
            store.redo()
          }
          break

        case 'Enter': {
          e.preventDefault()
          // Dispatch custom event for properties panel to focus label input
          window.dispatchEvent(new CustomEvent('annotation:focus-label'))
          break
        }

        // ====================================================================
        // View
        // ====================================================================

        case '=':
        case '+':
          if (ctrl) {
            e.preventDefault()
            store.setZoom(store.zoom * 1.2)
          }
          break

        case '-':
          if (ctrl) {
            e.preventDefault()
            store.setZoom(store.zoom / 1.2)
          }
          break

        case '0':
          if (ctrl) {
            e.preventDefault()
            store.setZoom(1)
            store.setOffset(0)
          }
          break

        case '?':
          e.preventDefault()
          window.dispatchEvent(new CustomEvent('annotation:show-shortcuts'))
          break

        // ====================================================================
        // Tier switching (1-9)
        // ====================================================================

        case '1': case '2': case '3': case '4': case '5':
        case '6': case '7': case '8': case '9': {
          if (ctrl || shift) break
          const tierIndex = parseInt(e.key) - 1
          const sortedTiers = [...store.tiers].sort((a, b) => a.order - b.order)
          if (tierIndex < sortedTiers.length) {
            e.preventDefault()
            store.setActiveTier(sortedTiers[tierIndex].id)
          }
          break
        }
      }
    },
    [onPlayPause, onSeek, onSave]
  )

  useEffect(() => {
    if (!enabled) return
    window.addEventListener('keydown', handleKeyDown)
    return () => window.removeEventListener('keydown', handleKeyDown)
  }, [handleKeyDown, enabled])
}

export default useAnnotationKeyboard
