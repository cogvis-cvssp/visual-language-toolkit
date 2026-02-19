import { useCallback } from 'react'
import { useChatStore, type ChatMessage } from '@/stores/chatStore'

export type { ChatMessage }

export function useChat() {
  const messages = useChatStore((s) => s.messages)
  const isLoading = useChatStore((s) => s.isLoading)
  const sendMessageStore = useChatStore((s) => s.sendMessage)
  const clearChatStore = useChatStore((s) => s.clearChat)

  const sendMessage = useCallback(
    (text: string) => sendMessageStore(text),
    [sendMessageStore]
  )

  const clearChat = useCallback(() => clearChatStore(), [clearChatStore])

  return { messages, isLoading, sendMessage, clearChat }
}
