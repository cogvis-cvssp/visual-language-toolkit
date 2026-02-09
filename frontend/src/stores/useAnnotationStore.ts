import { create } from 'zustand'
import { persist } from 'zustand/middleware'

// ============================================================================
// Constants
// ============================================================================

const STORAGE_KEY = 'vltk-annotation-state'
const MAX_UNDO_STACK_SIZE = 100

// ============================================================================
// Type Definitions
// ============================================================================

export interface AnnotationSegment {
  id: string
  annotationId?: string // ELAN ANNOTATION_ID for round-trip fidelity
  start: number
  end: number
  label: string
  tier: string
  confidence?: number
  source: 'file' | 'user' | 'ai'
}

export interface TierConfig {
  id: string
  name: string
  color: string
  visible: boolean
  active: boolean // receives new segments
  order: number
  linguisticType: string // ELAN linguistic type
}

export type EditCommand =
  | { type: 'create'; segment: AnnotationSegment }
  | { type: 'delete'; segment: AnnotationSegment }
  | { type: 'update'; id: string; before: Partial<AnnotationSegment>; after: Partial<AnnotationSegment> }
  | { type: 'batch'; commands: EditCommand[] }
  | { type: 'tier_create'; tier: TierConfig }
  | { type: 'tier_delete'; tier: TierConfig; segments: AnnotationSegment[] }
  | { type: 'tier_rename'; id: string; oldName: string; newName: string }

export type AnnotationEditMode = 'select' | 'draw' | 'resize' | 'move' | 'split'

// ============================================================================
// Store State Interface
// ============================================================================

interface AnnotationState {
  // Data
  segments: AnnotationSegment[]
  tiers: TierConfig[]

  // History (command-based)
  undoStack: EditCommand[]
  redoStack: EditCommand[]

  // Selection
  selectedIds: Set<string>
  hoveredId: string | null

  // Edit
  editMode: AnnotationEditMode
  activeTierId: string | null
  isDirty: boolean

  // View
  zoom: number
  offset: number
  playheadTime: number
  duration: number

  // Session
  sessionId: string | null
  sourcePath: string | null

  // Command execution
  execute: (command: EditCommand) => void
  undo: () => void
  redo: () => void
  canUndo: () => boolean
  canRedo: () => boolean

  // Segment shortcuts
  addSegment: (segment: Omit<AnnotationSegment, 'id'>) => string
  updateSegment: (id: string, updates: Partial<Omit<AnnotationSegment, 'id'>>) => void
  deleteSegment: (id: string) => void
  deleteSegments: (ids: string[]) => void
  mergeSegments: (ids: string[]) => void
  splitSegment: (id: string, splitTime: number) => void

  // Tier shortcuts
  addTier: (tier: Omit<TierConfig, 'id'>) => string
  renameTier: (id: string, newName: string) => void
  deleteTier: (id: string) => void
  reorderTiers: (orderedIds: string[]) => void
  setActiveTier: (id: string | null) => void
  toggleTierVisibility: (id: string) => void

  // Selection
  selectSegment: (id: string, addToSelection?: boolean) => void
  deselectAll: () => void
  toggleSelection: (id: string) => void
  selectAll: () => void
  setHoveredId: (id: string | null) => void

  // View
  setZoom: (zoom: number) => void
  setOffset: (offset: number) => void
  setPlayheadTime: (time: number) => void
  setDuration: (duration: number) => void

  // Session
  loadFromBackend: (
    segments: AnnotationSegment[],
    tiers: TierConfig[],
    sessionId: string,
    sourcePath: string
  ) => void
  markClean: () => void
  reset: () => void
}

// ============================================================================
// Helpers
// ============================================================================

function generateId(): string {
  return crypto.randomUUID()
}

/** Apply a single command forward to segments/tiers arrays, returning new arrays. */
function applyCommand(
  command: EditCommand,
  segments: AnnotationSegment[],
  tiers: TierConfig[]
): { segments: AnnotationSegment[]; tiers: TierConfig[] } {
  switch (command.type) {
    case 'create':
      return { segments: [...segments, command.segment], tiers }

    case 'delete':
      return { segments: segments.filter(s => s.id !== command.segment.id), tiers }

    case 'update':
      return {
        segments: segments.map(s =>
          s.id === command.id ? { ...s, ...command.after } : s
        ),
        tiers,
      }

    case 'batch': {
      let result = { segments, tiers }
      for (const sub of command.commands) {
        result = applyCommand(sub, result.segments, result.tiers)
      }
      return result
    }

    case 'tier_create':
      return { segments, tiers: [...tiers, command.tier] }

    case 'tier_delete':
      return {
        segments: segments.filter(s => s.tier !== command.tier.name),
        tiers: tiers.filter(t => t.id !== command.tier.id),
      }

    case 'tier_rename':
      return {
        segments: segments.map(s =>
          s.tier === command.oldName ? { ...s, tier: command.newName } : s
        ),
        tiers: tiers.map(t =>
          t.id === command.id ? { ...t, name: command.newName } : t
        ),
      }
  }
}

/** Reverse a command so it can be used for undo. */
function reverseCommand(command: EditCommand): EditCommand {
  switch (command.type) {
    case 'create':
      return { type: 'delete', segment: command.segment }

    case 'delete':
      return { type: 'create', segment: command.segment }

    case 'update':
      return { type: 'update', id: command.id, before: command.after, after: command.before }

    case 'batch':
      return { type: 'batch', commands: [...command.commands].reverse().map(reverseCommand) }

    case 'tier_create':
      return { type: 'tier_delete', tier: command.tier, segments: [] }

    case 'tier_delete': {
      // Restore tier + all its segments that were captured at deletion time
      const restoreCommands: EditCommand[] = [
        { type: 'tier_create', tier: command.tier },
        ...command.segments.map(s => ({ type: 'create' as const, segment: s })),
      ]
      return restoreCommands.length === 1
        ? restoreCommands[0]
        : { type: 'batch', commands: restoreCommands }
    }

    case 'tier_rename':
      return { type: 'tier_rename', id: command.id, oldName: command.newName, newName: command.oldName }
  }
}

// ============================================================================
// Default tier colors (cycled through when creating tiers)
// ============================================================================

const TIER_COLORS = [
  '#3b82f6', '#ef4444', '#22c55e', '#f59e0b', '#8b5cf6',
  '#ec4899', '#06b6d4', '#f97316', '#6366f1', '#14b8a6',
]

// ============================================================================
// Store Implementation
// ============================================================================

export const useAnnotationStore = create<AnnotationState>()(
  persist(
    (set, get) => ({
      // Initial state
      segments: [],
      tiers: [],
      undoStack: [],
      redoStack: [],
      selectedIds: new Set<string>(),
      hoveredId: null,
      editMode: 'select',
      activeTierId: null,
      isDirty: false,
      zoom: 1,
      offset: 0,
      playheadTime: 0,
      duration: 0,
      sessionId: null,
      sourcePath: null,

      // ====================================================================
      // Command Execution & History
      // ====================================================================

      execute: (command) => {
        const state = get()
        const result = applyCommand(command, state.segments, state.tiers)
        const newUndoStack = [...state.undoStack, command]
        if (newUndoStack.length > MAX_UNDO_STACK_SIZE) {
          newUndoStack.shift()
        }
        set({
          segments: result.segments,
          tiers: result.tiers,
          undoStack: newUndoStack,
          redoStack: [],
          isDirty: true,
        })
      },

      undo: () => {
        const state = get()
        if (state.undoStack.length === 0) return

        const command = state.undoStack[state.undoStack.length - 1]
        const reversed = reverseCommand(command)
        const result = applyCommand(reversed, state.segments, state.tiers)

        set({
          segments: result.segments,
          tiers: result.tiers,
          undoStack: state.undoStack.slice(0, -1),
          redoStack: [...state.redoStack, command],
          isDirty: true,
        })
      },

      redo: () => {
        const state = get()
        if (state.redoStack.length === 0) return

        const command = state.redoStack[state.redoStack.length - 1]
        const result = applyCommand(command, state.segments, state.tiers)

        set({
          segments: result.segments,
          tiers: result.tiers,
          undoStack: [...state.undoStack, command],
          redoStack: state.redoStack.slice(0, -1),
          isDirty: true,
        })
      },

      canUndo: () => get().undoStack.length > 0,
      canRedo: () => get().redoStack.length > 0,

      // ====================================================================
      // Segment Shortcuts
      // ====================================================================

      addSegment: (segmentData) => {
        const id = generateId()
        const segment: AnnotationSegment = { ...segmentData, id }
        get().execute({ type: 'create', segment })
        return id
      },

      updateSegment: (id, updates) => {
        const state = get()
        const existing = state.segments.find(s => s.id === id)
        if (!existing) return

        // Build before/after diffs from only the keys being updated
        const before: Partial<AnnotationSegment> = {}
        const after: Partial<AnnotationSegment> = {}
        for (const key of Object.keys(updates) as Array<keyof Omit<AnnotationSegment, 'id'>>) {
          ;(before as Record<string, unknown>)[key] = existing[key]
          ;(after as Record<string, unknown>)[key] = updates[key]
        }

        state.execute({ type: 'update', id, before, after })
      },

      deleteSegment: (id) => {
        const state = get()
        const segment = state.segments.find(s => s.id === id)
        if (!segment) return

        // Deselect if selected
        if (state.selectedIds.has(id)) {
          const newSelected = new Set(state.selectedIds)
          newSelected.delete(id)
          set({ selectedIds: newSelected })
        }

        state.execute({ type: 'delete', segment })
      },

      deleteSegments: (ids) => {
        const state = get()
        if (ids.length === 0) return

        const commands: EditCommand[] = ids
          .map(id => state.segments.find(s => s.id === id))
          .filter((s): s is AnnotationSegment => s !== undefined)
          .map(segment => ({ type: 'delete' as const, segment }))

        if (commands.length === 0) return

        // Clear selection for deleted segments
        const idSet = new Set(ids)
        const newSelected = new Set<string>()
        for (const sid of state.selectedIds) {
          if (!idSet.has(sid)) newSelected.add(sid)
        }
        set({ selectedIds: newSelected })

        state.execute({ type: 'batch', commands })
      },

      mergeSegments: (ids) => {
        const state = get()
        if (ids.length < 2) return

        const segs = ids
          .map(id => state.segments.find(s => s.id === id))
          .filter((s): s is AnnotationSegment => s !== undefined)
          .sort((a, b) => a.start - b.start)

        if (segs.length < 2) return

        // All must share the same tier
        const tier = segs[0].tier
        if (!segs.every(s => s.tier === tier)) return

        const mergedId = generateId()
        const merged: AnnotationSegment = {
          id: mergedId,
          start: segs[0].start,
          end: segs[segs.length - 1].end,
          label: segs.map(s => s.label).filter(Boolean).join(' + '),
          tier,
          source: 'user',
          confidence: segs.some(s => s.confidence !== undefined)
            ? segs.reduce((acc, s) => acc + (s.confidence ?? 0), 0) / segs.length
            : undefined,
        }

        const commands: EditCommand[] = [
          ...segs.map(s => ({ type: 'delete' as const, segment: s })),
          { type: 'create' as const, segment: merged },
        ]

        state.execute({ type: 'batch', commands })

        // Select the merged segment
        set({ selectedIds: new Set([mergedId]) })
      },

      splitSegment: (id, splitTime) => {
        const state = get()
        const segment = state.segments.find(s => s.id === id)
        if (!segment) return
        if (splitTime <= segment.start || splitTime >= segment.end) return

        const firstId = generateId()
        const secondId = generateId()

        const first: AnnotationSegment = {
          ...segment,
          id: firstId,
          end: splitTime,
          source: 'user',
        }
        const second: AnnotationSegment = {
          ...segment,
          id: secondId,
          start: splitTime,
          source: 'user',
        }

        const commands: EditCommand[] = [
          { type: 'delete', segment },
          { type: 'create', segment: first },
          { type: 'create', segment: second },
        ]

        state.execute({ type: 'batch', commands })

        // Select both new segments
        set({ selectedIds: new Set([firstId, secondId]) })
      },

      // ====================================================================
      // Tier Shortcuts
      // ====================================================================

      addTier: (tierData) => {
        const id = generateId()
        const tier: TierConfig = { ...tierData, id }
        get().execute({ type: 'tier_create', tier })
        return id
      },

      renameTier: (id, newName) => {
        const state = get()
        const tier = state.tiers.find(t => t.id === id)
        if (!tier) return

        state.execute({ type: 'tier_rename', id, oldName: tier.name, newName })
      },

      deleteTier: (id) => {
        const state = get()
        const tier = state.tiers.find(t => t.id === id)
        if (!tier) return

        // Capture segments that will be deleted along with the tier
        const tierSegments = state.segments.filter(s => s.tier === tier.name)

        state.execute({ type: 'tier_delete', tier, segments: tierSegments })

        // If deleted tier was active, clear activeTierId
        if (state.activeTierId === id) {
          set({ activeTierId: null })
        }
      },

      reorderTiers: (orderedIds) => {
        set(state => ({
          tiers: state.tiers
            .map(t => ({ ...t, order: orderedIds.indexOf(t.id) }))
            .sort((a, b) => a.order - b.order),
        }))
      },

      setActiveTier: (id) => {
        set(state => ({
          activeTierId: id,
          tiers: state.tiers.map(t => ({ ...t, active: t.id === id })),
        }))
      },

      toggleTierVisibility: (id) => {
        set(state => ({
          tiers: state.tiers.map(t =>
            t.id === id ? { ...t, visible: !t.visible } : t
          ),
        }))
      },

      // ====================================================================
      // Selection
      // ====================================================================

      selectSegment: (id, addToSelection = false) => {
        set(state => ({
          selectedIds: addToSelection
            ? new Set([...state.selectedIds, id])
            : new Set([id]),
        }))
      },

      deselectAll: () => {
        set({ selectedIds: new Set<string>() })
      },

      toggleSelection: (id) => {
        set(state => {
          const next = new Set(state.selectedIds)
          if (next.has(id)) {
            next.delete(id)
          } else {
            next.add(id)
          }
          return { selectedIds: next }
        })
      },

      selectAll: () => {
        const state = get()
        const activeTier = state.tiers.find(t => t.id === state.activeTierId)
        if (activeTier) {
          // Select only segments on active tier
          const ids = state.segments
            .filter(s => s.tier === activeTier.name)
            .map(s => s.id)
          set({ selectedIds: new Set(ids) })
        } else {
          // Select all segments
          set({ selectedIds: new Set(state.segments.map(s => s.id)) })
        }
      },

      setHoveredId: (id) => {
        set({ hoveredId: id })
      },

      // ====================================================================
      // View
      // ====================================================================

      setZoom: (zoom) => {
        set({ zoom: Math.max(0.1, Math.min(50, zoom)) })
      },

      setOffset: (offset) => {
        set({ offset: Math.max(0, offset) })
      },

      setPlayheadTime: (time) => {
        set(state => ({
          playheadTime: Math.max(0, Math.min(time, state.duration)),
        }))
      },

      setDuration: (duration) => {
        set({ duration: Math.max(0, duration) })
      },

      // ====================================================================
      // Session
      // ====================================================================

      loadFromBackend: (segments, tiers, sessionId, sourcePath) => {
        set({
          segments,
          tiers: tiers.map((t, i) => ({
            ...t,
            color: t.color || TIER_COLORS[i % TIER_COLORS.length],
          })),
          undoStack: [],
          redoStack: [],
          selectedIds: new Set<string>(),
          hoveredId: null,
          isDirty: false,
          sessionId,
          sourcePath,
          activeTierId: tiers.find(t => t.active)?.id ?? tiers[0]?.id ?? null,
        })
      },

      markClean: () => {
        set({ isDirty: false })
      },

      reset: () => {
        set({
          segments: [],
          tiers: [],
          undoStack: [],
          redoStack: [],
          selectedIds: new Set<string>(),
          hoveredId: null,
          editMode: 'select',
          activeTierId: null,
          isDirty: false,
          zoom: 1,
          offset: 0,
          playheadTime: 0,
          duration: 0,
          sessionId: null,
          sourcePath: null,
        })
      },
    }),
    {
      name: STORAGE_KEY,
      partialize: (state) => ({
        segments: state.segments,
        tiers: state.tiers,
        selectedIds: Array.from(state.selectedIds), // Set → Array for JSON
        editMode: state.editMode,
        activeTierId: state.activeTierId,
        isDirty: state.isDirty,
        zoom: state.zoom,
        offset: state.offset,
        sessionId: state.sessionId,
        sourcePath: state.sourcePath,
      }),
      onRehydrateStorage: () => (state) => {
        if (state) {
          // Convert selectedIds array back to Set
          const raw = state.selectedIds as unknown
          if (Array.isArray(raw)) {
            state.selectedIds = new Set(raw as string[])
          }
        }
      },
    }
  )
)

// ============================================================================
// Selector Hooks
// ============================================================================

export const useAnnotationSegments = () =>
  useAnnotationStore(s => s.segments)

export const useAnnotationTiers = () =>
  useAnnotationStore(s => s.tiers)

export const useAnnotationSelection = () =>
  useAnnotationStore(s => s.selectedIds)

export const useAnnotationEditState = () =>
  useAnnotationStore(s => ({
    editMode: s.editMode,
    activeTierId: s.activeTierId,
    isDirty: s.isDirty,
  }))

export const useAnnotationHistory = () =>
  useAnnotationStore(s => ({
    canUndo: s.undoStack.length > 0,
    canRedo: s.redoStack.length > 0,
  }))

export const useAnnotationView = () =>
  useAnnotationStore(s => ({
    zoom: s.zoom,
    offset: s.offset,
    playheadTime: s.playheadTime,
    duration: s.duration,
  }))

export const useAnnotationSession = () =>
  useAnnotationStore(s => ({
    sessionId: s.sessionId,
    sourcePath: s.sourcePath,
    isDirty: s.isDirty,
  }))

export { TIER_COLORS }
