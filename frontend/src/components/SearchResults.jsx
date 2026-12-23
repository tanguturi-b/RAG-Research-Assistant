import { CloseIcon, DocumentIcon } from './Icons.jsx'

function formatScore(score) {
  if (typeof score !== 'number' || !Number.isFinite(score)) {
    return '—'
  }
  return score.toFixed(4)
}

function getRetrieverBadges(retrieverRanks) {
  if (!retrieverRanks || typeof retrieverRanks !== 'object') {
    return []
  }

  const badges = []
  if (typeof retrieverRanks.semantic === 'number') {
    badges.push({
      key: 'semantic',
      label: `Semantic #${retrieverRanks.semantic}`,
    })
  }
  if (typeof retrieverRanks.keyword === 'number') {
    badges.push({
      key: 'keyword',
      label: `BM25 #${retrieverRanks.keyword}`,
    })
  }
  return badges
}

function SearchResults({
  submittedQuery,
  retrievalMethod,
  results,
  searching,
  onClear,
}) {
  return (
    <div className="search-results" role="region" aria-label="Search results">
      <div className="search-results-header">
        <div className="search-results-summary">
          <span className="search-results-title">
            {searching
              ? `Searching for "${submittedQuery}"...`
              : `${results.length} ${results.length === 1 ? 'result' : 'results'} for "${submittedQuery}"`}
          </span>
          <span className="search-method-badge">
            {retrievalMethod || 'hybrid'}
          </span>
        </div>

        <button
          type="button"
          className="search-clear-link"
          onClick={onClear}
        >
          <CloseIcon size={13} />
          <span>Clear search</span>
        </button>
      </div>

      {searching ? (
        <div className="doc-state-box" role="status" aria-live="polite">
          Searching indexed documents...
        </div>
      ) : results.length === 0 ? (
        <div className="doc-state-box" role="status">
          No matching passages found for &ldquo;{submittedQuery}&rdquo;.
        </div>
      ) : (
        <div className="search-results-list">
          {results.map((result) => {
            const chunk = result.chunk || {}
            const key = `${chunk.document_id ?? 'doc'}-${chunk.page_number ?? 0}-${chunk.chunk_index ?? 0}`
            const documentName = chunk.document_name || 'Unknown document'
            const rankBadges = getRetrieverBadges(result.retriever_ranks)

            return (
              <article key={key} className="search-card">
                <div className="search-card-top">
                  <div className="search-card-doc">
                    <span className="search-doc-icon" aria-hidden="true">
                      <DocumentIcon size={15} />
                    </span>
                    <span className="search-doc-name" title={documentName}>
                      {documentName}
                    </span>
                    <span className="search-doc-meta">
                      p. {chunk.page_number ?? '—'} &middot; chunk{' '}
                      {chunk.chunk_index ?? '—'}
                    </span>
                    {chunk.section_title ? (
                      <span
                        className="search-section-badge"
                        title={chunk.section_title}
                      >
                        {chunk.section_title}
                      </span>
                    ) : null}
                  </div>

                  <div className="search-card-scores">
                    <span
                      className="search-score-badge"
                      title="Reciprocal Rank Fusion relevance score"
                    >
                      Score {formatScore(result.score)}
                    </span>
                  </div>
                </div>

                <p className="search-card-text">{chunk.text || ''}</p>

                {rankBadges.length > 0 ? (
                  <div className="search-card-ranks">
                    {rankBadges.map((badge) => (
                      <span key={badge.key} className="search-rank-badge">
                        {badge.label}
                      </span>
                    ))}
                  </div>
                ) : null}
              </article>
            )
          })}
        </div>
      )}
    </div>
  )
}

export default SearchResults
