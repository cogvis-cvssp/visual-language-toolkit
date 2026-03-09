import { useState, useRef, useEffect, type ComponentPropsWithoutRef } from 'react'
import { Link } from 'react-router-dom'
import { useQuery } from '@tanstack/react-query'
import {
  Send,
  Trash2,
  Loader2,
  Wrench,
  AlertCircle,
  ChevronDown,
  ChevronRight,
  Sparkles,
  KeyRound,
} from 'lucide-react'
import ReactMarkdown, { type Components } from 'react-markdown'
import remarkGfm from 'remark-gfm'
import { Button } from '@/components/ui/Button'
import { useChat, type ChatMessage } from '@/hooks/useChat'
import { cn } from '@/lib/utils'
import { ToolResultRenderer } from '@/components/chat/ToolResultRenderer'
import { CompareView } from '@/components/chat/CompareView'
import { getUserSettings } from '@/api'
import type { ChatToolCall } from '@/api'

const markdownComponents: Components = {
  h1: ({ children, ...props }: ComponentPropsWithoutRef<'h1'>) => (
    <h1 className="text-lg font-bold mt-3 mb-1.5" {...props}>{children}</h1>
  ),
  h2: ({ children, ...props }: ComponentPropsWithoutRef<'h2'>) => (
    <h2 className="text-base font-semibold mt-2.5 mb-1" {...props}>{children}</h2>
  ),
  h3: ({ children, ...props }: ComponentPropsWithoutRef<'h3'>) => (
    <h3 className="text-sm font-semibold mt-2 mb-1" {...props}>{children}</h3>
  ),
  p: ({ children, ...props }: ComponentPropsWithoutRef<'p'>) => (
    <p className="mb-2 last:mb-0 leading-relaxed" {...props}>{children}</p>
  ),
  ul: ({ children, ...props }: ComponentPropsWithoutRef<'ul'>) => (
    <ul className="list-disc pl-5 mb-2 space-y-0.5" {...props}>{children}</ul>
  ),
  ol: ({ children, ...props }: ComponentPropsWithoutRef<'ol'>) => (
    <ol className="list-decimal pl-5 mb-2 space-y-0.5" {...props}>{children}</ol>
  ),
  li: ({ children, ...props }: ComponentPropsWithoutRef<'li'>) => (
    <li className="leading-relaxed" {...props}>{children}</li>
  ),
  strong: ({ children, ...props }: ComponentPropsWithoutRef<'strong'>) => (
    <strong className="font-semibold" {...props}>{children}</strong>
  ),
  code: ({ children, className, ...props }: ComponentPropsWithoutRef<'code'>) => {
    const isBlock = className?.includes('language-')
    if (isBlock) {
      return (
        <code className={cn('block bg-muted p-2 my-2 text-xs font-mono overflow-x-auto whitespace-pre', className)} {...props}>
          {children}
        </code>
      )
    }
    return (
      <code className="bg-muted px-1 py-0.5 text-xs font-mono rounded-sm" {...props}>
        {children}
      </code>
    )
  },
  pre: ({ children, ...props }: ComponentPropsWithoutRef<'pre'>) => (
    <pre className="my-2 overflow-x-auto" {...props}>{children}</pre>
  ),
  table: ({ children, ...props }: ComponentPropsWithoutRef<'table'>) => (
    <div className="my-2 overflow-x-auto border border-border rounded-sm">
      <table className="w-full text-xs" {...props}>{children}</table>
    </div>
  ),
  thead: ({ children, ...props }: ComponentPropsWithoutRef<'thead'>) => (
    <thead className="bg-muted/50" {...props}>{children}</thead>
  ),
  th: ({ children, ...props }: ComponentPropsWithoutRef<'th'>) => (
    <th className="px-2 py-1.5 text-left font-medium border-b border-border" {...props}>{children}</th>
  ),
  td: ({ children, ...props }: ComponentPropsWithoutRef<'td'>) => (
    <td className="px-2 py-1 font-mono border-b border-border/50" {...props}>{children}</td>
  ),
  a: ({ children, ...props }: ComponentPropsWithoutRef<'a'>) => (
    <a className="text-primary underline underline-offset-2 hover:text-primary/80" target="_blank" rel="noopener noreferrer" {...props}>{children}</a>
  ),
  blockquote: ({ children, ...props }: ComponentPropsWithoutRef<'blockquote'>) => (
    <blockquote className="border-l-2 border-primary/40 pl-3 my-2 text-muted-foreground italic" {...props}>{children}</blockquote>
  ),
  hr: (props: ComponentPropsWithoutRef<'hr'>) => (
    <hr className="my-3 border-border" {...props} />
  ),
}

const WELCOME_SUGGESTIONS = [
  'How big is my corpus?',
  'What are the 10 most common signs?',
  'Compare HELLO duration across signers',
  'What signs co-occur with THANK-YOU?',
  'Show me the frequency distribution',
  'What are the minimal pairs?',
  'List all files in the corpus',
]

function ToolCallResults({ toolCalls }: { toolCalls: ChatToolCall[] }) {
  const [showDebug, setShowDebug] = useState(false)

  return (
    <div className="mt-3 space-y-2">
      {/* Rich renderers */}
      {toolCalls.map((tc, i) => {
        if (tc.name === 'compare_cross_workspace' && tc.result_data != null) {
          return <CompareView key={i} data={tc.result_data} />
        }
        if (tc.result_data != null) {
          return <ToolResultRenderer key={i} toolCall={tc} />
        }
        return null
      })}

      {/* Debug toggle for raw tool calls */}
      <button
        onClick={() => setShowDebug(!showDebug)}
        className="flex items-center gap-1 text-[10px] text-muted-foreground hover:text-foreground transition-colors"
      >
        <Wrench className="w-3 h-3" />
        <span>{toolCalls.length} tool{toolCalls.length !== 1 ? 's' : ''} used</span>
        {showDebug ? <ChevronDown className="w-3 h-3" /> : <ChevronRight className="w-3 h-3" />}
      </button>
      {showDebug && (
        <div className="space-y-1">
          {toolCalls.map((tc, i) => (
            <details key={i} className="group">
              <summary className="flex items-center gap-1.5 cursor-pointer text-[10px] font-mono text-muted-foreground hover:text-foreground">
                <span className="px-1.5 py-0.5 bg-muted border border-border">
                  {tc.name}
                </span>
                {Object.keys(tc.arguments).length > 0 && (
                  <span className="text-muted-foreground/60">
                    ({Object.entries(tc.arguments).map(([k, v]) => `${k}=${JSON.stringify(v)}`).join(', ')})
                  </span>
                )}
              </summary>
              {tc.result_preview && (
                <pre className="mt-1 p-2 bg-muted/50 text-[10px] font-mono overflow-x-auto max-h-32 whitespace-pre-wrap break-all">
                  {tc.result_preview}
                </pre>
              )}
            </details>
          ))}
        </div>
      )}
    </div>
  )
}

function MessageBubble({ message }: { message: ChatMessage }) {
  if (message.role === 'user') {
    return (
      <div className="flex justify-end">
        <div className="max-w-[75%] px-4 py-2.5 bg-primary text-primary-foreground text-sm whitespace-pre-wrap">
          {message.content}
        </div>
      </div>
    )
  }

  if (message.role === 'error') {
    return (
      <div className="flex justify-start">
        <div className="max-w-[75%] px-4 py-2.5 bg-destructive/10 border border-destructive/30 text-sm">
          <div className="flex items-center gap-2 text-destructive mb-1">
            <AlertCircle className="w-3.5 h-3.5" />
            <span className="font-medium text-xs">Error</span>
          </div>
          <p className="text-foreground">{message.content}</p>
        </div>
      </div>
    )
  }

  return (
    <div className="flex justify-start">
      <div className="max-w-[85%] px-4 py-2.5 bg-card border border-border text-sm">
        <ReactMarkdown remarkPlugins={[remarkGfm]} components={markdownComponents}>
          {message.content}
        </ReactMarkdown>
        {message.toolCalls && message.toolCalls.length > 0 && (
          <ToolCallResults toolCalls={message.toolCalls} />
        )}
      </div>
    </div>
  )
}

export function ChatPage() {
  const { messages, isLoading, sendMessage, clearChat } = useChat()
  const [input, setInput] = useState('')
  const messagesEndRef = useRef<HTMLDivElement>(null)
  const textareaRef = useRef<HTMLTextAreaElement>(null)

  // Check if API key is configured
  const { data: settings, isLoading: isSettingsLoading } = useQuery({
    queryKey: ['user-settings'],
    queryFn: getUserSettings,
    staleTime: 60_000,
  })
  const provider = settings?.ai_provider ?? 'openai'
  const hasApiKey = provider === 'anthropic'
    ? !!settings?.anthropic_api_key
    : !!settings?.openai_api_key

  // Auto-scroll to bottom on new messages
  useEffect(() => {
    messagesEndRef.current?.scrollIntoView({ behavior: 'smooth' })
  }, [messages, isLoading])

  // Auto-resize textarea
  useEffect(() => {
    const el = textareaRef.current
    if (el) {
      el.style.height = 'auto'
      el.style.height = Math.min(el.scrollHeight, 160) + 'px'
    }
  }, [input])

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

  const isEmpty = messages.length === 0
  const showKeyGate = !isSettingsLoading && !hasApiKey

  return (
    <div className="h-full flex flex-col">
      {/* Messages area */}
      <div className="flex-1 overflow-y-auto">
        {showKeyGate ? (
          <div className="h-full flex items-center justify-center p-6">
            <div className="text-center max-w-md">
              <div className="mx-auto w-12 h-12 bg-muted flex items-center justify-center mb-4">
                <KeyRound className="w-6 h-6 text-muted-foreground" />
              </div>
              <h2 className="text-lg font-medium mb-2">No API key configured</h2>
              <p className="text-sm text-muted-foreground mb-4">
                Add your OpenAI or Anthropic API key to use the chat assistant.
              </p>
              <Link to="/settings">
                <Button variant="default">
                  Go to Settings
                </Button>
              </Link>
            </div>
          </div>
        ) : isEmpty ? (
          <div className="h-full flex items-center justify-center p-6">
            <div className="text-center max-w-lg">
              <div className="mx-auto w-12 h-12 bg-primary/10 flex items-center justify-center mb-4">
                <Sparkles className="w-6 h-6 text-primary" />
              </div>
              <h2 className="text-lg font-medium mb-2">Ask your corpus</h2>
              <p className="text-sm text-muted-foreground mb-6">
                Ask natural language questions about your sign language data.
                Uses your {provider === 'anthropic' ? 'Anthropic' : 'OpenAI'} API key (configure in Settings &gt; AI).
              </p>
              <div className="flex flex-wrap gap-2 justify-center">
                {WELCOME_SUGGESTIONS.map((s) => (
                  <button
                    key={s}
                    onClick={() => {
                      setInput(s)
                      textareaRef.current?.focus()
                    }}
                    className="px-3 py-1.5 text-xs bg-muted hover:bg-muted/80 border border-border transition-colors"
                  >
                    {s}
                  </button>
                ))}
              </div>
            </div>
          </div>
        ) : (
          <div className="max-w-3xl mx-auto p-4 space-y-4">
            {messages.map((msg, i) => (
              <MessageBubble key={i} message={msg} />
            ))}
            {isLoading && (
              <div className="flex justify-start">
                <div className="px-4 py-2.5 bg-card border border-border">
                  <div className="flex items-center gap-2 text-sm text-muted-foreground">
                    <Loader2 className="w-3.5 h-3.5 animate-spin" />
                    <span>Querying corpus...</span>
                  </div>
                </div>
              </div>
            )}
            <div ref={messagesEndRef} />
          </div>
        )}
      </div>

      {/* Input area */}
      <div className="border-t bg-card/50 p-4">
        <div className="max-w-3xl mx-auto">
          <div className="flex gap-2 items-end">
            <div className="flex-1 relative">
              <textarea
                ref={textareaRef}
                value={input}
                onChange={(e) => setInput(e.target.value)}
                onKeyDown={handleKeyDown}
                placeholder="Ask about your corpus..."
                rows={1}
                className={cn(
                  'w-full resize-none bg-background border border-border px-3 py-2.5 text-sm',
                  'placeholder:text-muted-foreground focus:outline-none focus:ring-1 focus:ring-primary',
                  'min-h-[40px] max-h-[160px]'
                )}
                disabled={isLoading || showKeyGate}
              />
            </div>
            <Button
              onClick={handleSend}
              disabled={!input.trim() || isLoading || showKeyGate}
              className="h-10 px-4"
            >
              {isLoading ? (
                <Loader2 className="w-4 h-4 animate-spin" />
              ) : (
                <Send className="w-4 h-4" />
              )}
            </Button>
            {messages.length > 0 && (
              <Button
                variant="outline"
                onClick={clearChat}
                className="h-10 px-3"
                title="Clear conversation"
              >
                <Trash2 className="w-4 h-4" />
              </Button>
            )}
          </div>
          <p className="text-[10px] text-muted-foreground mt-1.5">
            Enter to send, Shift+Enter for newline.
          </p>
        </div>
      </div>
    </div>
  )
}
