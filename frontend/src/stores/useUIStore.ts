import { create } from 'zustand'
import { persist } from 'zustand/middleware'

// ============================================================================
// Type Definitions
// ============================================================================

export interface AppNotification {
  id: string
  type: 'info' | 'success' | 'warning' | 'error'
  message: string
  title?: string
  action?: {
    label: string
    path: string
    params?: Record<string, string>
  }
  persistent?: boolean
  timestamp: number
}

interface UIState {
  // Theme
  theme: 'light' | 'dark'
  setTheme: (theme: 'light' | 'dark') => void
  toggleTheme: () => void

  // Sidebar
  sidebarCollapsed: boolean
  setSidebarCollapsed: (collapsed: boolean) => void

  // Notifications
  notifications: AppNotification[]
  notificationHistory: AppNotification[]
  addNotification: (
    type: 'info' | 'success' | 'warning' | 'error',
    message: string,
    options?: {
      title?: string
      action?: { label: string; path: string; params?: Record<string, string> }
      persistent?: boolean
    }
  ) => string
  removeNotification: (id: string) => void
  clearNotifications: () => void
  clearNotificationHistory: () => void
}

export const useUIStore = create<UIState>()(
  persist(
    (set) => ({
      // Theme
      theme: 'dark',
      setTheme: (theme) => set({ theme }),
      toggleTheme: () => set((state) => ({ theme: state.theme === 'light' ? 'dark' : 'light' })),

      // Sidebar
      sidebarCollapsed: false,
      setSidebarCollapsed: (collapsed) => set({ sidebarCollapsed: collapsed }),

      // Notifications
      notifications: [],
      notificationHistory: [],
      addNotification: (type, message, options) => {
        // Use crypto.randomUUID() for collision-resistant unique IDs
        // Falls back to timestamp + random string for older browsers
        const id = typeof crypto !== 'undefined' && crypto.randomUUID
          ? crypto.randomUUID()
          : `${Date.now()}-${Math.random().toString(36).substring(2, 11)}`
        const notification = {
          id,
          type,
          message,
          title: options?.title,
          action: options?.action,
          persistent: options?.persistent,
          timestamp: Date.now(),
        }
        set((state) => ({
          notifications: [...state.notifications, notification],
          // Add to history (keep last 100)
          notificationHistory: [notification, ...state.notificationHistory].slice(0, 100),
        }))
        return id
      },
      removeNotification: (id) =>
        set((state) => ({
          notifications: state.notifications.filter((n) => n.id !== id),
        })),
      clearNotifications: () => set({ notifications: [] }),
      clearNotificationHistory: () => set({ notificationHistory: [] }),
    }),
    {
      name: 'vltk-ui-storage',
      partialize: (state) => ({
        theme: state.theme,
        sidebarCollapsed: state.sidebarCollapsed,
      }),
    }
  )
)
