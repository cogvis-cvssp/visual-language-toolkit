import { useState, useRef, useEffect } from 'react'
import { useNavigate, useLocation } from 'react-router-dom'
import {
  MessageSquare,
  X,
  Maximize2,
  Send,
  Loader2,
  Trash2,
} from 'lucide-react'
import ReactMarkdown from 'react-markdown'
import remarkGfm from 'remark-gfm'
import { useChatStore } from '@/stores/chatStore'
import { cn } from '@/lib/utils'

export function ChatPopup() {
  const location = useLocation()
  const navigate = useNavigate()
  const messages = useChatStore((s) => s.messages)
  const isLoading = useChatStore((s) => s.isLoading)
  const sendMessage = useChatStore((s) => s.sendMessage)
  const clearChat = useChatStore((s) => s.clearChat)
  const popupOpen = useChatStore((s) => s.popupOpen)
  const setPopupOpen = useChatStore((s) => s.setPopupOpen)

  const [input, setInput] = useState('')
  const messagesEndRef = useRef<HTMLDivElement>(null)
  const textareaRef = useRef<HTMLTextAreaElement>(null)

  // Don't show popup when on /chat page
  const isOnChatPage = location.pathname === '/chat'

  // Auto-scroll
  useEffect(() => {
    if (popupOpen) {
      messagesEndRef.current?.scrollIntoView({ behavior: 'smooth' })
    }
  }, [messages, isLoading, popupOpen])

  // Auto-resize textarea
  useEffect(() => {
    const el = textareaRef.current
    if (el) {
      el.style.height = 'auto'
      el.style.height = Math.min(el.scrollHeight, 80) + 'px'
    }
  }, [input])

  // Focus textarea when popup opens
  useEffect(() => {
    if (popupOpen) {
      setTimeout(() => textareaRef.current?.focus(), 100)
    }
  }, [popupOpen])

  if (isOnChatPage) return null

  const hasConversation = messages.length > 0 || isLoading

  const handleSend = () => {
    const text = input.trim()
    if (!text || isLoading) return
    setInput('')
    sendMessage(text)
  }

  const handleKeyDown = (e: React.KeyboardEvent) => {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault()
      handleSend()
    }
  }

  const goFullScreen = () => {
    setPopupOpen(false)
    navigate('/chat')
  }

  // Floating button
  if (!popupOpen) {
    return (
      <button
        onClick={() => setPopupOpen(true)}
        className={cn(
          'fixed bottom-5 right-5 z-50',
          'w-12 h-12 flex items-center justify-center',
          'bg-primary text-primary-foreground shadow-lg',
          'hover:bg-primary/90 transition-all',
          'rounded-full',
          hasConversation && 'ring-2 ring-primary/50 ring-offset-2 ring-offset-background'
        )}
        title="Open chat"
      >
        <MessageSquare className="w-5 h-5" />
        {hasConversation && (
          <span className="absolute -top-1 -right-1 w-4 h-4 bg-chart-1 rounded-full text-[9px] font-bold flex items-center justify-center text-white">
            {messages.length}
          </span>
        )}
      </button>
    )
  }

  // Popup panel
  return (
    <div className="fixed bottom-5 right-5 z-50 w-[420px] h-[560px] flex flex-col bg-card border border-border shadow-2xl rounded-lg overflow-hidden">
      {/* Header */}
      <div className="flex items-center justify-between px-3 py-2 border-b bg-muted/50">
        <div className="flex items-center gap-2">
          <MessageSquare className="w-4 h-4 text-primary" />
          <span className="text-sm font-medium">Ask your corpus</span>
          {isLoading && <Loader2 className="w-3 h-3 animate-spin text-muted-foreground" />}
        </div>
        <div className="flex items-center gap-1">
          {messages.length > 0 && (
            <button
              onClick={clearChat}
              className="p-1.5 text-muted-foreground hover:text-foreground transition-colors"
              title="Clear conversation"
            >
              <Trash2 className="w-3.5 h-3.5" />
            </button>
          )}
          <button
            onClick={goFullScreen}
            className="p-1.5 text-muted-foreground hover:text-foreground transition-colors"
            title="Open full screen"
          >
            <Maximize2 className="w-3.5 h-3.5" />
          </button>
          <button
            onClick={() => setPopupOpen(false)}
            className="p-1.5 text-muted-foreground hover:text-foreground transition-colors"
            title="Minimize"
          >
            <X className="w-3.5 h-3.5" />
          </button>
        </div>
      </div>

      {/* Messages */}
      <div className="flex-1 overflow-y-auto p-3 space-y-3">
        {messages.length === 0 && !isLoading ? (
          <div className="h-full flex items-center justify-center text-center text-muted-foreground p-4">
            <div>
              <MessageSquare className="w-8 h-8 mx-auto mb-2 opacity-30" />
              <p className="text-sm">Ask a question about your corpus</p>
            </div>
          </div>
        ) : (
          <>
            {messages.map((msg, i) => (
              <div key={i} className={cn('flex', msg.role === 'user' ? 'justify-end' : 'justify-start')}>
                <div
                  className={cn(
                    'max-w-[85%] px-2.5 py-1.5 text-[11px] leading-snug',
                    msg.role === 'user'
                      ? 'bg-primary text-primary-foreground'
                      : msg.role === 'error'
                      ? 'bg-destructive/10 border border-destructive/30 text-foreground'
                      : 'bg-muted border border-border'
                  )}
                >
                  {msg.role === 'assistant' ? (
                    <ReactMarkdown
                      remarkPlugins={[remarkGfm]}
                      components={{
                        h1: ({ children }) => <p className="font-semibold mb-1">{children}</p>,
                        h2: ({ children }) => <p className="font-semibold mb-1">{children}</p>,
                        h3: ({ children }) => <p className="font-medium mb-0.5">{children}</p>,
                        p: ({ children }) => <p className="mb-1 last:mb-0 leading-snug text-[11px]">{children}</p>,
                        strong: ({ children }) => <strong className="font-semibold">{children}</strong>,
                        code: ({ children }) => <code className="bg-background/50 px-0.5 text-[10px] font-mono">{children}</code>,
                        pre: ({ children }) => <pre className="my-1 overflow-x-auto text-[10px]">{children}</pre>,
                        ul: ({ children }) => <ul className="list-disc pl-3 mb-1 space-y-0 text-[11px]">{children}</ul>,
                        ol: ({ children }) => <ol className="list-decimal pl-3 mb-1 space-y-0 text-[11px]">{children}</ol>,
                        li: ({ children }) => <li className="leading-snug">{children}</li>,
                        table: ({ children }) => (
                          <div className="my-1 overflow-x-auto border rounded-sm">
                            <table className="w-full text-[10px]">{children}</table>
                          </div>
                        ),
                        th: ({ children }) => <th className="px-1 py-0.5 text-left font-medium bg-muted/50 border-b text-[10px]">{children}</th>,
                        td: ({ children }) => <td className="px-1 py-0.5 border-b border-border/50 font-mono text-[10px]">{children}</td>,
                        blockquote: ({ children }) => <blockquote className="border-l-2 border-primary/30 pl-2 my-1 text-[11px] text-muted-foreground">{children}</blockquote>,
                      }}
                    >
                      {msg.content}
                    </ReactMarkdown>
                  ) : (
                    <span className="whitespace-pre-wrap">{msg.content}</span>
                  )}
                  {msg.toolCalls && msg.toolCalls.length > 0 && (
                    <div className="mt-1.5 text-[10px] text-muted-foreground">
                      {msg.toolCalls.length} tool{msg.toolCalls.length !== 1 ? 's' : ''} used
                    </div>
                  )}
                </div>
              </div>
            ))}
            {isLoading && (
              <div className="flex justify-start">
                <div className="px-3 py-2 bg-muted border border-border text-xs">
                  <div className="flex items-center gap-1.5 text-muted-foreground">
                    <Loader2 className="w-3 h-3 animate-spin" />
                    <span>Querying...</span>
                  </div>
                </div>
              </div>
            )}
            <div ref={messagesEndRef} />
          </>
        )}
      </div>

      {/* Input */}
      <div className="border-t p-2">
        <div className="flex gap-1.5 items-end">
          <textarea
            ref={textareaRef}
            value={input}
            onChange={(e) => setInput(e.target.value)}
            onKeyDown={handleKeyDown}
            placeholder="Ask about your corpus..."
            rows={1}
            className="flex-1 resize-none bg-background border border-border px-2.5 py-1.5 text-xs placeholder:text-muted-foreground focus:outline-none focus:ring-1 focus:ring-primary min-h-[32px] max-h-[80px] rounded-sm"
            disabled={isLoading}
          />
          <button
            onClick={handleSend}
            disabled={!input.trim() || isLoading}
            className={cn(
              'h-8 w-8 flex items-center justify-center flex-shrink-0',
              'bg-primary text-primary-foreground',
              'disabled:opacity-50 disabled:cursor-not-allowed',
              'hover:bg-primary/90 transition-colors rounded-sm'
            )}
          >
            {isLoading ? (
              <Loader2 className="w-3.5 h-3.5 animate-spin" />
            ) : (
              <Send className="w-3.5 h-3.5" />
            )}
          </button>
        </div>
      </div>
    </div>
  )
}
