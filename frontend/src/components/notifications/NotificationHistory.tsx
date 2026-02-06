import { useState } from 'react'
import { useNavigate } from 'react-router-dom'
import {
  Bell,
  CheckCircle,
  XCircle,
  AlertTriangle,
  Info,
  Trash2,
  ExternalLink,
  Filter,
} from 'lucide-react'
import { useAppStore, AppNotification } from '@/stores/appStore'
import { Button } from '@/components/ui/Button'
import { cn } from '@/lib/utils'

type FilterType = 'all' | 'error' | 'warning' | 'success' | 'info'

function formatTimestamp(timestamp: number): string {
  const date = new Date(timestamp)
  const now = new Date()
  const diff = now.getTime() - date.getTime()

  // Less than 1 minute
  if (diff < 60000) return 'just now'

  // Less than 1 hour
  if (diff < 3600000) {
    const mins = Math.floor(diff / 60000)
    return `${mins}m ago`
  }

  // Less than 24 hours
  if (diff < 86400000) {
    const hours = Math.floor(diff / 3600000)
    return `${hours}h ago`
  }

  // Show date
  return date.toLocaleDateString()
}

interface NotificationItemProps {
  notification: AppNotification
}

function NotificationItem({ notification }: NotificationItemProps) {
  const navigate = useNavigate()

  const iconMap = {
    success: CheckCircle,
    error: XCircle,
    warning: AlertTriangle,
    info: Info,
  }

  const colorMap = {
    success: 'text-green-500',
    error: 'text-destructive',
    warning: 'text-yellow-500',
    info: 'text-blue-500',
  }

  const Icon = iconMap[notification.type]

  const handleAction = () => {
    if (notification.action) {
      const url = new URL(notification.action.path, window.location.origin)
      if (notification.action.params) {
        Object.entries(notification.action.params).forEach(([key, value]) => {
          url.searchParams.set(key, value)
        })
      }
      navigate(url.pathname + url.search)
    }
  }

  return (
    <div className="flex items-start gap-3 p-3 border-b border-border/50 hover:bg-muted/30 transition-colors">
      <Icon className={cn('w-4 h-4 mt-0.5 flex-shrink-0', colorMap[notification.type])} />

      <div className="flex-1 min-w-0">
        {notification.title && (
          <p className="font-mono text-xs font-medium">{notification.title}</p>
        )}
        <p className="text-xs text-muted-foreground break-words">
          {notification.message}
        </p>

        <div className="flex items-center gap-3 mt-1">
          <span className="text-[10px] font-mono text-muted-foreground">
            {formatTimestamp(notification.timestamp)}
          </span>

          {notification.action && (
            <button
              onClick={handleAction}
              className="flex items-center gap-1 text-[10px] font-mono text-primary hover:underline"
            >
              {notification.action.label}
              <ExternalLink className="w-2.5 h-2.5" />
            </button>
          )}
        </div>
      </div>
    </div>
  )
}

export function NotificationHistory() {
  const { notificationHistory, clearNotificationHistory } = useAppStore()
  const [isOpen, setIsOpen] = useState(false)
  const [filter, setFilter] = useState<FilterType>('all')

  const filteredNotifications = notificationHistory.filter(
    (n) => filter === 'all' || n.type === filter
  )

  const unreadCount = notificationHistory.filter(
    (n) => Date.now() - n.timestamp < 60000 // Less than 1 minute old
  ).length

  const errorCount = notificationHistory.filter((n) => n.type === 'error').length

  const badgeCount = errorCount > 0 ? errorCount : unreadCount
  const badgeLabel = errorCount > 0
    ? `${errorCount} error notifications`
    : `${unreadCount} new notifications`

  return (
    <div className="relative">
      {/* Bell button */}
      <button
        onClick={() => setIsOpen(!isOpen)}
        className={cn(
          'relative p-2 hover:bg-muted transition-colors focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-ring',
          isOpen && 'bg-muted'
        )}
        aria-label={badgeCount > 0 ? `Notifications (${badgeLabel})` : 'Notifications'}
        aria-expanded={isOpen}
        aria-haspopup="true"
      >
        <Bell className="w-4 h-4" aria-hidden="true" />

        {/* Badge for unread/errors */}
        {(unreadCount > 0 || errorCount > 0) && (
          <span
            className={cn(
              'absolute -top-0.5 -right-0.5 w-4 h-4 text-[9px] font-bold flex items-center justify-center',
              errorCount > 0 ? 'bg-destructive text-destructive-foreground' : 'bg-primary text-primary-foreground'
            )}
            aria-hidden="true"
          >
            {errorCount > 0 ? errorCount : unreadCount}
          </span>
        )}
      </button>

      {/* Dropdown panel */}
      {isOpen && (
        <>
          {/* Backdrop */}
          <div
            className="fixed inset-0 z-40"
            onClick={() => setIsOpen(false)}
            aria-hidden="true"
          />

          {/* Panel */}
          <div
            className="absolute right-0 top-full mt-1 w-80 bg-card border shadow-lg z-50 max-h-[60vh] flex flex-col"
            role="dialog"
            aria-label="Notifications"
          >
            {/* Header */}
            <div className="flex items-center justify-between p-3 border-b">
              <div className="flex items-center gap-2">
                <Bell className="w-4 h-4" aria-hidden="true" />
                <span className="font-mono text-xs font-medium" id="notifications-title">NOTIFICATIONS</span>
                <span className="text-[10px] text-muted-foreground">
                  ({filteredNotifications.length})
                </span>
              </div>

              {notificationHistory.length > 0 && (
                <Button
                  variant="ghost"
                  size="icon"
                  className="h-6 w-6"
                  onClick={() => {
                    clearNotificationHistory()
                    setIsOpen(false)
                  }}
                  aria-label="Clear all notifications"
                >
                  <Trash2 className="w-3 h-3" aria-hidden="true" />
                </Button>
              )}
            </div>

            {/* Filter tabs */}
            <div className="flex items-center gap-1 p-2 border-b bg-muted/30" role="tablist" aria-label="Filter notifications">
              <Filter className="w-3 h-3 text-muted-foreground mr-1" aria-hidden="true" />
              {(['all', 'error', 'warning', 'info', 'success'] as FilterType[]).map((f) => (
                <button
                  key={f}
                  onClick={() => setFilter(f)}
                  className={cn(
                    'px-2 py-0.5 text-[10px] font-mono transition-colors focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-ring',
                    filter === f
                      ? 'bg-primary text-primary-foreground'
                      : 'hover:bg-muted text-muted-foreground'
                  )}
                  role="tab"
                  aria-selected={filter === f}
                  aria-label={`Filter by ${f} notifications`}
                >
                  {f.toUpperCase()}
                </button>
              ))}
            </div>

            {/* Notifications list */}
            <div className="flex-1 overflow-auto" role="list" aria-label="Notification list">
              {filteredNotifications.length === 0 ? (
                <div className="p-6 text-center">
                  <Bell className="w-8 h-8 mx-auto mb-2 text-muted-foreground/50" aria-hidden="true" />
                  <p className="text-xs text-muted-foreground">
                    {filter === 'all'
                      ? 'No notifications yet'
                      : `No ${filter} notifications`}
                  </p>
                </div>
              ) : (
                filteredNotifications.map((notification) => (
                  <NotificationItem key={notification.id} notification={notification} />
                ))
              )}
            </div>
          </div>
        </>
      )}
    </div>
  )
}
