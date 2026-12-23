import { useEffect, useRef, useState } from 'react'
import { CloseIcon, PlusIcon, SendIcon, SparkleIcon } from './Icons.jsx'
import ChatMessage from './ChatMessage.jsx'
import '../styles/assistant.css'

function AssistantPanel({
  messages,
  loading,
  error,
  onAsk,
  onNewConversation,
  onClearError,
  hiddenOnMobile,
}) {
  const [question, setQuestion] = useState('')
  const threadRef = useRef(null)
  const shouldAutoScrollRef = useRef(true)

  useEffect(() => {
    const el = threadRef.current
    if (!el || !shouldAutoScrollRef.current) return
    el.scrollTo({ top: el.scrollHeight, behavior: 'smooth' })
  }, [messages, loading])

  function handleThreadScroll() {
    const el = threadRef.current
    if (!el) return
    const distanceFromBottom = el.scrollHeight - el.scrollTop - el.clientHeight
    shouldAutoScrollRef.current = distanceFromBottom < 80
  }

  async function handleSubmit(event) {
    event.preventDefault()
    if (loading) return

    const trimmed = question.trim()
    if (!trimmed) {
      await onAsk('')
      return
    }

    shouldAutoScrollRef.current = true
    setQuestion('')
    await onAsk(trimmed)
  }

  function handleNewConversation() {
    shouldAutoScrollRef.current = true
    setQuestion('')
    onNewConversation()
  }

  return (
    <aside
      className={`assistant-panel${hiddenOnMobile ? ' panel-hidden-mobile' : ''}`}
      aria-label="AI Assistant"
    >
      <header className="assistant-header">
        <div className="assistant-header-left">
          <span className="assistant-header-avatar" aria-hidden="true">
            <SparkleIcon size={18} />
          </span>
          <div className="assistant-header-info">
            <h2 className="assistant-title">AI Assistant</h2>
            <span className="assistant-status">
              <span className="assistant-status-dot" aria-hidden="true" />
              RAG Active
            </span>
          </div>
        </div>
        <button
          type="button"
          className="assistant-new-btn"
          aria-label="New conversation"
          title="New conversation"
          onClick={handleNewConversation}
        >
          <PlusIcon size={17} />
        </button>
      </header>

      <div
        ref={threadRef}
        className="assistant-thread panel-scroll"
        onScroll={handleThreadScroll}
      >
        {messages.length === 0 && !loading ? (
          <div className="assistant-empty-state">
            <span className="assistant-empty-icon" aria-hidden="true">
              <SparkleIcon size={20} />
            </span>
            <p className="assistant-empty-title">Ask your knowledge base</p>
            <p className="assistant-empty-text">
              Each question is answered independently using your indexed PDFs,
              with verified inline source citations.
            </p>
          </div>
        ) : null}

        {messages.map((message) => (
          <ChatMessage key={message.id} message={message} />
        ))}

        {loading ? (
          <div className="chat-message" role="status" aria-live="polite">
            <span className="chat-avatar is-assistant" aria-hidden="true">
              <SparkleIcon size={14} />
            </span>
            <div className="chat-body-wrap">
              <div className="chat-card-assistant chat-thinking">
                <span>Thinking</span>
                <span className="thinking-dots" aria-hidden="true">
                  <span />
                  <span />
                  <span />
                </span>
              </div>
            </div>
          </div>
        ) : null}

      </div>

      <div className="assistant-composer">
        {error ? (
          <div className="assistant-error-banner" role="alert">
            <span className="assistant-error-text">{error}</span>
            <button
              type="button"
              className="assistant-error-close"
              aria-label="Dismiss error"
              onClick={onClearError}
            >
              <CloseIcon size={13} />
            </button>
          </div>
        ) : null}

        <form className="composer-box" onSubmit={handleSubmit}>
          <input
            type="text"
            className="composer-input"
            placeholder="Ask a question about your documents..."
            aria-label="Ask a question about your documents"
            value={question}
            disabled={loading}
            onChange={(event) => {
              setQuestion(event.target.value)
              if (error) onClearError()
            }}
          />
          <button
            type="submit"
            className="composer-send-btn"
            aria-label="Send question"
            title={loading ? 'Generating answer...' : 'Send question'}
            disabled={loading}
          >
            <SendIcon size={15} />
          </button>
        </form>
        <p className="composer-disclaimer">
          Each question is answered independently from your indexed PDFs.
        </p>
      </div>
    </aside>
  )
}

export default AssistantPanel
