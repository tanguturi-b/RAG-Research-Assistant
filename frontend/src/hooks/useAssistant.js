import { useCallback, useEffect, useRef, useState } from 'react'
import { askQuestion } from '../api/answer.js'

function createMessageId(prefix, counterRef) {
  counterRef.current += 1
  if (typeof crypto !== 'undefined' && typeof crypto.randomUUID === 'function') {
    return `${prefix}-${crypto.randomUUID()}`
  }
  return `${prefix}-${Date.now()}-${counterRef.current}`
}

function formatTimestamp() {
  return new Date().toLocaleTimeString(undefined, {
    hour: '2-digit',
    minute: '2-digit',
  })
}

export function useAssistant({ topK = 5 } = {}) {
  const [messages, setMessages] = useState([])
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState(null)

  const abortRef = useRef(null)
  const inFlightRef = useRef(false)
  const counterRef = useRef(0)

  const cancelInFlight = useCallback(() => {
    if (abortRef.current) {
      abortRef.current.abort()
      abortRef.current = null
    }
    inFlightRef.current = false
  }, [])

  useEffect(() => cancelInFlight, [cancelInFlight])

  const ask = useCallback(
    async (rawQuestion) => {
      if (inFlightRef.current || loading) {
        return false
      }

      const question = (rawQuestion ?? '').trim()
      if (!question) {
        setError('Please enter a question.')
        return false
      }

      cancelInFlight()
      const controller = new AbortController()
      abortRef.current = controller
      inFlightRef.current = true

      setError(null)
      setLoading(true)

      const userMessage = {
        id: createMessageId('user', counterRef),
        role: 'user',
        content: question,
        timestamp: formatTimestamp(),
      }
      setMessages((prev) => [...prev, userMessage])

      try {
        const data = await askQuestion(question, {
          topK,
          signal: controller.signal,
        })

        if (abortRef.current !== controller) {
          return false
        }

        const assistantMessage = {
          id: createMessageId('assistant', counterRef),
          role: 'assistant',
          content: data.answer,
          citations: data.citations,
          timestamp: formatTimestamp(),
          isError: false,
        }
        setMessages((prev) => [...prev, assistantMessage])
        return true
      } catch (err) {
        if (err?.name === 'AbortError' || abortRef.current !== controller) {
          return false
        }

        const message =
          err?.message || 'Unable to generate an answer. Please try again.'
        setError(message)
        setMessages((prev) => [
          ...prev,
          {
            id: createMessageId('assistant-error', counterRef),
            role: 'assistant',
            content: message,
            citations: [],
            timestamp: formatTimestamp(),
            isError: true,
          },
        ])
        return false
      } finally {
        if (abortRef.current === controller) {
          abortRef.current = null
          inFlightRef.current = false
          setLoading(false)
        }
      }
    },
    [loading, topK, cancelInFlight],
  )

  const newConversation = useCallback(() => {
    cancelInFlight()
    setMessages([])
    setLoading(false)
    setError(null)
  }, [cancelInFlight])

  const clearError = useCallback(() => {
    setError(null)
  }, [])

  return {
    messages,
    loading,
    error,
    ask,
    newConversation,
    clearError,
  }
}
