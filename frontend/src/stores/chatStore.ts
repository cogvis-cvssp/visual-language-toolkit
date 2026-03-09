import { create } from 'zustand'
import { sendChatMessage, type ChatToolCall } from '@/api'

export interface ChatMessage {
  role: 'user' | 'assistant' | 'error'
  content: string
  toolCalls?: ChatToolCall[]
}

interface ChatState {
  messages: ChatMessage[]
  history: Array<Record<string, unknown>>
  isLoading: boolean
  /** Whether the floating popup is open (when not on /chat) */
  popupOpen: boolean

  sendMessage: (text: string) => Promise<void>
  clearChat: () => void
  setPopupOpen: (open: boolean) => void
}

export const useChatStore = create<ChatState>()((set, get) => ({
  messages: [],
  history: [],
  isLoading: false,
  popupOpen: false,

  sendMessage: async (text: string) => {
    const userMsg: ChatMessage = { role: 'user', content: text }
    set((s) => ({ messages: [...s.messages, userMsg], isLoading: true }))

    try {
      const response = await sendChatMessage({
        message: text,
        history: get().history,
      })

      if (response.error) {
        set((s) => ({
          messages: [...s.messages, { role: 'error' as const, content: response.error! }],
          isLoading: false,
        }))
      } else {
        set((s) => ({
          messages: [
            ...s.messages,
            {
              role: 'assistant' as const,
              content: response.reply,
              toolCalls: response.tool_calls.length > 0 ? response.tool_calls : undefined,
            },
          ],
          history: response.history,
          isLoading: false,
        }))
      }
    } catch (err) {
      const msg = err instanceof Error ? err.message : 'Something went wrong'
      set((s) => ({
        messages: [...s.messages, { role: 'error' as const, content: msg }],
        isLoading: false,
      }))
    }
  },

  clearChat: () => set({ messages: [], history: [] }),

  setPopupOpen: (open: boolean) => set({ popupOpen: open }),
}))
