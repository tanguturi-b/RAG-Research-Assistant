import { useRef, useState } from 'react'
import { SparkleIcon, UserIcon } from './Icons.jsx'

const CITATION_TOKEN_PATTERN = /(\[S[1-9]\d*\])/g

function renderAnswerWithCitations(
  text,
  validSourceIds,
  activeSourceId,
  onCitationClick,
) {
  const parts = String(text || '').split(CITATION_TOKEN_PATTERN)

  return parts.map((part, index) => {
    if (part.startsWith('[S') && part.endsWith(']')) {
      const sourceId = part.slice(1, -1)
      if (validSourceIds.has(sourceId)) {
        const isActive = activeSourceId === sourceId
        return (
          <button
            key={`${sourceId}-${index}`}
            type="button"
            className={`citation-chip is-clickable${isActive ? ' is-active' : ''}`}
            aria-label={`Highlight source ${sourceId}`}
            aria-pressed={isActive}
            onClick={() => onCitationClick(sourceId)}
          >
            {part}
          </button>
        )
      }
    }

    return <span key={index}>{part}</span>
  })
}

function ChatMessage({ message }) {
  const [activeSourceId, setActiveSourceId] = useState(null)
  const sourceRefs = useRef({})

  if (message.role === 'user') {
    return (
      <div className="chat-message is-user">
        <div className="chat-body-wrap is-user">
          <div className="chat-bubble-user">{message.content}</div>
          {message.timestamp ? (
            <span className="chat-timestamp is-user">{message.timestamp}</span>
          ) : null}
        </div>
        <span className="chat-avatar is-user" aria-hidden="true">
          <UserIcon size={14} />
        </span>
      </div>
    )
  }

  const citations = Array.isArray(message.citations) ? message.citations : []
  const validSourceIds = new Set(
    citations
      .map((citation) => citation?.source_id)
      .filter((id) => typeof id === 'string' && id.length > 0),
  )

  const isError = Boolean(message.isError)
  const isInsufficient =
    !isError &&
    citations.length === 0 &&
    typeof message.content === 'string' &&
    message.content.trim() === 'Insufficient evidence'

  function handleCitationClick(sourceId) {
    setActiveSourceId((current) => {
      const next = current === sourceId ? null : sourceId
      if (next && sourceRefs.current[next]) {
        sourceRefs.current[next].scrollIntoView({
          behavior: 'smooth',
          block: 'nearest',
        })
      }
      return next
    })
  }

  return (
    <div className="chat-message">
      <span className="chat-avatar is-assistant" aria-hidden="true">
        <SparkleIcon size={14} />
      </span>
      <div className="chat-body-wrap">
        <div
          className={`chat-card-assistant${isError ? ' is-error' : ''}${
            isInsufficient ? ' is-insufficient' : ''
          }`}
          role={isError ? 'alert' : undefined}
        >
          <p className="chat-text">
            {isError
              ? message.content
              : renderAnswerWithCitations(
                  message.content,
                  validSourceIds,
                  activeSourceId,
                  handleCitationClick,
                )}
          </p>

          {isInsufficient ? (
            <p className="chat-insufficient-note">
              No cited support was found in your indexed documents.
            </p>
          ) : null}

          {!isError && citations.length > 0 ? (
            <div className="citation-sources">
              <p className="citation-sources-label">Sources</p>
              <div className="citation-source-list">
                {citations.map((citation, index) => {
                  const sourceId = citation.source_id || `S${index + 1}`
                  const isActive = activeSourceId === sourceId
                  const docName = citation.document_name || 'Unknown document'
                  return (
                    <button
                      key={`${sourceId}-${citation.document_id ?? 'doc'}-${citation.page_number ?? 0}-${citation.chunk_index ?? index}`}
                      ref={(node) => {
                        if (node) {
                          sourceRefs.current[sourceId] = node
                        } else {
                          delete sourceRefs.current[sourceId]
                        }
                      }}
                      type="button"
                      className={`citation-source-item${isActive ? ' is-active' : ''}`}
                      aria-pressed={isActive}
                      onClick={() => handleCitationClick(sourceId)}
                    >
                      <span className="citation-source-badge">
                        [{sourceId}]
                      </span>
                      <span className="citation-source-name" title={docName}>
                        {docName}
                      </span>
                      <span className="citation-source-meta">
                        p. {citation.page_number ?? '—'} &middot; chunk{' '}
                        {citation.chunk_index ?? '—'}
                      </span>
                    </button>
                  )
                })}
              </div>
            </div>
          ) : null}
        </div>

        {message.timestamp ? (
          <span className="chat-timestamp">{message.timestamp}</span>
        ) : null}
      </div>
    </div>
  )
}

export default ChatMessage
