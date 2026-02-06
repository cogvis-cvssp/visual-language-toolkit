import { useEffect, useState } from 'react'
import { useNavigate } from 'react-router-dom'
import {
  CheckCircle,
  XCircle,
  AlertTriangle,
  Info,
  X,
  ExternalLink,
} from 'lucide-react'
import { useAppStore, AppNotification } from '@/stores/appStore'
import { cn } from '@/lib/utils'

const NOTIFICATION_DURATION = 5000 // 5 seconds

interface ToastProps {
  notification: AppNotification
  onDismiss: () => void
}

function Toast({ notification, onDismiss }: ToastProps) {
  const navigate = useNavigate()
  const [progress, setProgress] = useState(100)
  const [isPaused, setIsPaused] = useState(false)

  useEffect(() => {
    if (notification.persistent || isPaused) return

    const startTime = Date.now()
    const endTime = startTime + NOTIFICATION_DURATION

    const interval = setInterval(() => {
      const now = Date.now()
      const remaining = Math.max(0, endTime - now)
      const percent = (remaining / NOTIFICATION_DURATION) * 100
      setProgress(percent)

      if (percent <= 0) {
        clearInterval(interval)
        onDismiss()
      }
    }, 50)

    return () => clearInterval(interval)
  }, [notification.persistent, isPaused, onDismiss])

  const handleAction = () => {
    if (notification.action) {
      const url = new URL(notification.action.path, window.location.origin)
      if (notification.action.params) {
        Object.entries(notification.action.params).forEach(([key, value]) => {
          url.searchParams.set(key, value)
        })
      }
      navigate(url.pathname + url.search)
      onDismiss()
    }
  }

  const iconMap = {
    success: CheckCircle,
    error: XCircle,
    warning: AlertTriangle,
    info: Info,
  }

  const colorMap = {
    success: 'text-green-500 bg-green-500/10 border-green-500/30',
    error: 'text-destructive bg-destructive/10 border-destructive/30',
    warning: 'text-yellow-500 bg-yellow-500/10 border-yellow-500/30',
    info: 'text-blue-500 bg-blue-500/10 border-blue-500/30',
  }

  const progressColorMap = {
    success: 'bg-green-500',
    error: 'bg-destructive',
    warning: 'bg-yellow-500',
    info: 'bg-blue-500',
  }

  const Icon = iconMap[notification.type]

  return (
    <div
      className={cn(
        'relative overflow-hidden border shadow-lg',
        'w-80 backdrop-blur-sm',
        colorMap[notification.type]
      )}
      onMouseEnter={() => setIsPaused(true)}
      onMouseLeave={() => setIsPaused(false)}
    >
      {/* Progress bar */}
      {!notification.persistent && (
        <div
          className={cn('absolute bottom-0 left-0 h-0.5', progressColorMap[notification.type])}
          style={{ width: `${progress}%`, transition: 'width 50ms linear' }}
        />
      )}

      <div className="p-3">
        <div className="flex items-start gap-3">
          <Icon className="w-4 h-4 mt-0.5 flex-shrink-0" />

          <div className="flex-1 min-w-0">
            {notification.title && (
              <p className="font-mono text-xs font-medium mb-0.5">
                {notification.title}
              </p>
            )}
            <p className="text-xs text-foreground/80 break-words">
              {notification.message}
            </p>

            {notification.action && (
              <button
                onClick={handleAction}
                className="mt-2 flex items-center gap-1 text-xs font-mono hover:underline"
              >
                {notification.action.label}
                <ExternalLink className="w-3 h-3" />
              </button>
            )}
          </div>

          <button
            onClick={onDismiss}
            className="p-1 hover:bg-foreground/10 transition-colors flex-shrink-0"
          >
            <X className="w-3 h-3" />
          </button>
        </div>
      </div>
    </div>
  )
}

export function NotificationToast() {
  const { notifications, removeNotification } = useAppStore()

  // Show only the 3 most recent non-dismissed notifications
  const visibleNotifications = notifications.slice(-3)

  if (visibleNotifications.length === 0) return null

  return (
    <div className="fixed bottom-4 right-4 z-50 flex flex-col gap-2">
      {visibleNotifications.map((notification) => (
        <Toast
          key={notification.id}
          notification={notification}
          onDismiss={() => removeNotification(notification.id)}
        />
      ))}
    </div>
  )
}
