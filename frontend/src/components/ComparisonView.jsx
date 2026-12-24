import { useMemo, useState } from 'react'
import { CloseIcon, DocumentIcon, SearchIcon } from './Icons.jsx'

const METHOD_KEYS = ['bm25', 'semantic', 'hybrid_rrf', 'reranked']

const METHOD_DISPLAY_LABELS = {
  bm25: 'BM25',
  semantic: 'Semantic',
  hybrid_rrf: 'Hybrid RRF',
  reranked: 'Hybrid + Cross-Encoder',
}

function formatScore(value, decimals = 4) {
  if (typeof value !== 'number' || !Number.isFinite(value)) return '—'
  return value.toFixed(decimals)
}

function formatMs(value) {
  if (typeof value !== 'number' || !Number.isFinite(value)) return '—'
  if (value < 1) return `${value.toFixed(2)} ms`
  if (value < 100) return `${value.toFixed(1)} ms`
  return `${Math.round(value)} ms`
}

function shortDocId(docId) {
  if (typeof docId !== 'string' || !docId) return null
  return docId.slice(0, 6)
}

function getRetrieverBadges(retrieverRanks) {
  if (!retrieverRanks || typeof retrieverRanks !== 'object') return []
  const badges = []
  if (typeof retrieverRanks.keyword === 'number') {
    badges.push({ key: 'keyword', label: `BM25 #${retrieverRanks.keyword}` })
  }
  if (typeof retrieverRanks.semantic === 'number') {
    badges.push({
      key: 'semantic',
      label: `Semantic #${retrieverRanks.semantic}`,
    })
  }
  return badges
}

function ComparisonView({
  status,
  query,
  onQueryChange,
  corpus,
  onCorpusChange,
  topK,
  onTopKChange,
  candidateK,
  onCandidateKChange,
  result,
  comparing,
  error,
  onRun,
  onClear,
  onClearError,
}) {
  const [highlightedKey, setHighlightedKey] = useState(null)
  const [expandedCards, setExpandedCards] = useState(() => new Set())

  const overlapCounts = useMemo(() => {
    const counts = new Map()
    if (!result?.methods) return counts
    for (const key of METHOD_KEYS) {
      const items = result.methods[key]?.results || []
      const seenInMethod = new Set()
      for (const item of items) {
        const id = item.identity_key
        if (!id || seenInMethod.has(id)) continue
        seenInMethod.add(id)
        counts.set(id, (counts.get(id) || 0) + 1)
      }
    }
    return counts
  }, [result])

  const hybridRankByKey = useMemo(() => {
    const ranks = new Map()
    const items = result?.methods?.hybrid_rrf?.results || []
    for (const item of items) {
      if (item.identity_key && !ranks.has(item.identity_key)) {
        ranks.set(item.identity_key, item.rank)
      }
    }
    return ranks
  }, [result])

  const maxLatency = useMemo(() => {
    if (!result?.methods) return 0
    return Math.max(
      ...METHOD_KEYS.map((key) => {
        const val = result.methods[key]?.total_latency_ms
        return typeof val === 'number' && Number.isFinite(val) ? val : 0
      }),
      0,
    )
  }, [result])

  function handleSubmit(event) {
    event.preventDefault()
    setExpandedCards(new Set())
    setHighlightedKey(null)
    onRun()
  }

  function toggleExpanded(cardKey) {
    setExpandedCards((prev) => {
      const next = new Set(prev)
      if (next.has(cardKey)) {
        next.delete(cardKey)
      } else {
        next.add(cardKey)
      }
      return next
    })
  }

  const candidateInvalid = Number(candidateK) < Number(topK)
  const showBenchColdHint =
    corpus === 'benchmark' && status?.benchmark?.index_loaded === false
  const hasDuplicateDisplayIds =
    result?.diagnostics?.corpus_has_duplicate_display_identities === true

  return (
    <div className="lab-view">
      <form className="lab-controls-card" onSubmit={handleSubmit}>
        <div className="lab-query-row">
          <div className="kb-search-wrap lab-query-wrap">
            <span className="kb-search-icon">
              <SearchIcon size={15} />
            </span>
            <input
              type="text"
              className="kb-search-input lab-query-input"
              placeholder="Enter a research question to compare all 4 retrieval methods..."
              aria-label="Comparison query"
              value={query}
              onChange={(event) => {
                onQueryChange(event.target.value)
                if (error) onClearError()
              }}
            />
            {query ? (
              <button
                type="button"
                className="kb-search-clear-btn"
                aria-label="Clear query"
                onClick={() => {
                  onQueryChange('')
                  if (error) onClearError()
                }}
              >
                <CloseIcon size={14} />
              </button>
            ) : null}
          </div>

          <button
            type="submit"
            className="kb-search-submit-btn lab-run-btn"
            disabled={comparing || candidateInvalid}
          >
            {comparing ? 'Comparing...' : 'Run Comparison'}
          </button>
        </div>

        <div className="lab-params-row">
          <div className="lab-param-group">
            <span className="lab-param-label">Corpus</span>
            <div className="lab-segmented" role="radiogroup" aria-label="Corpus selector">
              <button
                type="button"
                role="radio"
                aria-checked={corpus === 'live'}
                className={`lab-seg-btn${corpus === 'live' ? ' is-active' : ''}`}
                onClick={() => onCorpusChange('live')}
              >
                Live
              </button>
              <button
                type="button"
                role="radio"
                aria-checked={corpus === 'benchmark'}
                className={`lab-seg-btn${corpus === 'benchmark' ? ' is-active' : ''}`}
                onClick={() => onCorpusChange('benchmark')}
              >
                Benchmark
              </button>
            </div>
          </div>

          <label className="lab-param-group">
            <span className="lab-param-label">top_k</span>
            <input
              type="number"
              min={1}
              max={20}
              className="lab-number-input"
              value={topK}
              onChange={(event) => onTopKChange(Number(event.target.value))}
            />
          </label>

          <label className="lab-param-group">
            <span className="lab-param-label">candidate_k</span>
            <input
              type="number"
              min={1}
              max={100}
              className={`lab-number-input${candidateInvalid ? ' is-invalid' : ''}`}
              value={candidateK}
              onChange={(event) => onCandidateKChange(Number(event.target.value))}
            />
          </label>

          {result ? (
            <button
              type="button"
              className="search-clear-link lab-clear-results-btn"
              onClick={() => {
                setHighlightedKey(null)
                setExpandedCards(new Set())
                onClear()
              }}
            >
              <CloseIcon size={13} />
              <span>Clear results</span>
            </button>
          ) : null}
        </div>

        {candidateInvalid ? (
          <p className="lab-helper-text is-error" role="alert">
            candidate_k ({candidateK}) must be greater than or equal to top_k ({topK}).
          </p>
        ) : showBenchColdHint ? (
          <p className="lab-helper-text">
            First benchmark comparison builds the isolated in-memory index (322 chunks) and caches it for subsequent queries.
          </p>
        ) : null}
      </form>

      {error ? (
        <div className="kb-banner is-error" role="alert">
          <span className="kb-banner-content">{error}</span>
          <button
            type="button"
            className="kb-banner-close"
            aria-label="Dismiss comparison error"
            onClick={onClearError}
          >
            <CloseIcon size={14} />
          </button>
        </div>
      ) : null}

      {comparing && !result ? (
        <div className="doc-state-box lab-loading-box" role="status" aria-live="polite">
          Running BM25, Semantic, Hybrid RRF, and Cross-Encoder comparison...
        </div>
      ) : null}

      {!result && !comparing ? (
        <div className="doc-state-box lab-empty-box">
          <p className="lab-empty-title">Ready to compare retrieval pipelines</p>
          <p className="lab-empty-text">
            Enter a query above and choose <strong>Live</strong> (your uploaded PDFs) or{' '}
            <strong>Benchmark</strong> (the isolated 3-paper research corpus) to inspect scores,
            overlap, reranking shifts, and latency side by side.
          </p>
        </div>
      ) : null}

      {result ? (
        <div className={`lab-results-wrap${comparing ? ' is-refreshing' : ''}`}>
          {result.diagnostics?.warnings?.length > 0 ? (
            <div className="kb-banner is-warning" role="alert">
              <div className="kb-banner-content">
                <strong>Comparison Diagnostics</strong>
                <ul className="kb-banner-list">
                  {result.diagnostics.warnings.map((warning, idx) => (
                    <li key={idx}>{warning}</li>
                  ))}
                </ul>
              </div>
            </div>
          ) : null}

          <div className="lab-summary-grid">
            <div className="lab-summary-card">
              <p className="lab-card-eyebrow">Candidate Pool</p>
              <div className="lab-chip-grid">
                <span className="lab-meta-chip">
                  Corpus: <strong>{result.corpus}</strong> ({result.corpus_chunk_count})
                </span>
                <span className="lab-meta-chip">
                  Semantic: <strong>{result.candidate_pool.semantic_candidates}</strong>
                </span>
                <span className="lab-meta-chip">
                  BM25: <strong>{result.candidate_pool.bm25_candidates}</strong>
                </span>
                <span className="lab-meta-chip">
                  Unique Fused: <strong>{result.candidate_pool.unique_fused_candidates}</strong>
                </span>
                <span className="lab-meta-chip">
                  Dupes Removed: <strong>{result.candidate_pool.duplicates_removed}</strong>
                </span>
                <span className="lab-meta-chip">
                  CE Input: <strong>{result.candidate_pool.cross_encoder_input_count}</strong>
                </span>
                <span className="lab-meta-chip">
                  RRF k: <strong>{result.rrf_k}</strong>
                </span>
              </div>
              {result.diagnostics?.bm25_shortfall > 0 ? (
                <p className="lab-summary-note">
                  BM25 shortfall: {result.diagnostics.bm25_shortfall} fewer than requested top_k ({result.top_k}).
                </p>
              ) : null}
            </div>

            <div className="lab-summary-card">
              <div className="lab-latency-header">
                <p className="lab-card-eyebrow">End-to-End Latency</p>
                <span className="lab-latency-total">
                  Total: {formatMs(result.timings_ms?.total_ms)}
                </span>
              </div>

              <div className="lab-latency-bars">
                {METHOD_KEYS.map((key) => {
                  const method = result.methods[key]
                  const value = method?.total_latency_ms
                  const hasValue = typeof value === 'number' && Number.isFinite(value)
                  const widthPct =
                    hasValue && maxLatency > 0
                      ? Math.max(4, Math.round((value / maxLatency) * 100))
                      : 0

                  return (
                    <div key={key} className="lab-latency-row">
                      <span className="lab-latency-label">
                        {METHOD_DISPLAY_LABELS[key]}
                      </span>
                      <div className="lab-latency-track">
                        {hasValue ? (
                          <div
                            className={`lab-latency-fill is-${key}`}
                            style={{ width: `${widthPct}%` }}
                          />
                        ) : null}
                      </div>
                      <span className="lab-latency-value">
                        {hasValue ? formatMs(value) : method?.status || '—'}
                      </span>
                    </div>
                  )
                })}
              </div>

              <div className="lab-stage-strip">
                <span>Embed {formatMs(result.timings_ms?.query_embedding_ms)}</span>
                <span>BM25 {formatMs(result.timings_ms?.bm25_search_ms)}</span>
                <span>Semantic {formatMs(result.timings_ms?.semantic_search_ms)}</span>
                <span>RRF {formatMs(result.timings_ms?.rrf_fusion_ms)}</span>
                <span>Rerank {formatMs(result.timings_ms?.rerank_ms)}</span>
              </div>
            </div>
          </div>

          <div className="lab-columns-header">
            <p className="lab-columns-hint">
              Hover or click any passage to highlight matching chunks across all four methods.
            </p>
            {highlightedKey ? (
              <button
                type="button"
                className="search-clear-link"
                onClick={() => setHighlightedKey(null)}
              >
                Clear highlight
              </button>
            ) : null}
          </div>

          <div className="lab-compare-grid">
            {METHOD_KEYS.map((methodKey) => {
              const method = result.methods[methodKey]
              if (!method) return null
              const items = method.results || []

              return (
                <section
                  key={methodKey}
                  className={`lab-method-col is-${methodKey}`}
                  aria-label={method.label || METHOD_DISPLAY_LABELS[methodKey]}
                >
                  <header className="lab-method-header">
                    <div className="lab-method-title-row">
                      <h2 className="lab-method-title">
                        {method.label || METHOD_DISPLAY_LABELS[methodKey]}
                      </h2>
                      <span className="lab-count-badge">
                        {method.returned_count}/{method.requested_top_k}
                      </span>
                    </div>
                    <div className="lab-method-meta-row">
                      <span
                        className="lab-score-type-pill"
                        title={method.score_description || method.score_type}
                      >
                        {method.score_type}
                      </span>
                      <span
                        className="lab-method-time"
                        title={
                          methodKey === 'hybrid_rrf' || methodKey === 'reranked'
                            ? `Stage: ${formatMs(method.latency_ms)} · End-to-end: ${formatMs(method.total_latency_ms)}`
                            : `Total: ${formatMs(method.total_latency_ms)}`
                        }
                      >
                        {method.total_latency_ms != null
                          ? formatMs(method.total_latency_ms)
                          : '—'}
                      </span>
                    </div>
                  </header>

                  <div className="lab-method-body">
                    {method.status === 'unavailable' ? (
                      <div className="lab-method-state is-warning" role="status">
                        <strong>Reranker Unavailable</strong>
                        <p>{method.error || 'Cross-encoder reranker is not loaded.'}</p>
                        <p className="lab-state-note">
                          Hybrid RRF results are not substituted.
                        </p>
                      </div>
                    ) : method.status === 'error' ? (
                      <div className="lab-method-state is-error" role="alert">
                        <strong>Execution Error</strong>
                        <p>{method.error || 'Method execution failed.'}</p>
                        <p className="lab-state-note">
                          Hybrid RRF results are not substituted.
                        </p>
                      </div>
                    ) : items.length === 0 ? (
                      <div className="lab-method-state" role="status">
                        {method.status === 'empty_pool'
                          ? 'Candidate pool is empty.'
                          : methodKey === 'bm25'
                            ? 'No lexical matches found for this query.'
                            : 'No results returned.'}
                      </div>
                    ) : (
                      items.map((item) => {
                        const chunk = item.chunk || {}
                        const cardKey = `${methodKey}-${item.identity_key}-${item.rank}`
                        const overlapCount = overlapCounts.get(item.identity_key) || 1
                        const isHighlighted =
                          highlightedKey !== null &&
                          highlightedKey === item.identity_key
                        const isExpanded = expandedCards.has(cardKey)
                        const rankBadges = getRetrieverBadges(item.retriever_ranks)
                        const docPrefix = shortDocId(chunk.document_id)

                        // Compute rank shift vs Hybrid RRF for the reranked column
                        let deltaBadge = null
                        if (methodKey === 'reranked') {
                          const hybridRank = hybridRankByKey.get(item.identity_key)
                          if (hybridRank == null) {
                            deltaBadge = { label: 'New in top-K', cls: 'is-up' }
                          } else {
                            const delta = hybridRank - item.rank
                            if (delta > 0) {
                              deltaBadge = { label: `↑ +${delta}`, cls: 'is-up' }
                            } else if (delta < 0) {
                              deltaBadge = { label: `↓ ${delta}`, cls: 'is-down' }
                            } else {
                              deltaBadge = { label: '= same', cls: 'is-same' }
                            }
                          }
                        }

                        const secondary = item.secondary_scores || {}
                        const secondaryParts = []
                        if (methodKey !== 'hybrid_rrf' && typeof secondary.rrf_score === 'number') {
                          secondaryParts.push(`RRF ${formatScore(secondary.rrf_score, 4)}`)
                        }
                        if (methodKey !== 'bm25' && typeof secondary.bm25_score === 'number') {
                          secondaryParts.push(`BM25 ${formatScore(secondary.bm25_score, 2)}`)
                        }
                        if (methodKey !== 'semantic' && typeof secondary.semantic_score === 'number') {
                          secondaryParts.push(`Sem ${formatScore(secondary.semantic_score, 3)}`)
                        }

                        const text = chunk.text || ''
                        const needsToggle = text.length > 260

                        return (
                          <article
                            key={cardKey}
                            className={`lab-result-card${
                              isHighlighted ? ' is-highlighted' : ''
                            }${overlapCount > 1 ? ' is-shared' : ''}`}
                            onMouseEnter={() => setHighlightedKey(item.identity_key)}
                            onMouseLeave={() => setHighlightedKey(null)}
                            onClick={() =>
                              setHighlightedKey((prev) =>
                                prev === item.identity_key ? null : item.identity_key,
                              )
                            }
                          >
                            <div className="lab-result-top">
                              <div className="lab-result-rank-wrap">
                                <span className="lab-rank-pill">#{item.rank}</span>
                                {deltaBadge ? (
                                  <span className={`lab-delta-pill ${deltaBadge.cls}`}>
                                    {deltaBadge.label}
                                  </span>
                                ) : null}
                                {overlapCount > 1 ? (
                                  <span
                                    className="lab-overlap-pill"
                                    title={`Appears in ${overlapCount} of 4 method result lists`}
                                  >
                                    {overlapCount}/4
                                  </span>
                                ) : null}
                              </div>
                              <span
                                className="search-score-badge lab-primary-score"
                                title={method.score_description || method.score_type}
                              >
                                {formatScore(item.score, methodKey === 'bm25' ? 2 : 4)}
                              </span>
                            </div>

                            <div className="lab-result-source">
                              <span className="lab-doc-icon" aria-hidden="true">
                                <DocumentIcon size={13} />
                              </span>
                              <span
                                className="lab-doc-name"
                                title={chunk.document_name || 'Unknown document'}
                              >
                                {chunk.document_name || 'Unknown document'}
                              </span>
                              {hasDuplicateDisplayIds && docPrefix ? (
                                <span
                                  className="lab-docid-tag"
                                  title={`document_id: ${chunk.document_id}`}
                                >
                                  #{docPrefix}
                                </span>
                              ) : null}
                            </div>

                            <div className="lab-result-meta">
                              <span>
                                p. {chunk.page_number ?? '—'} &middot; chunk{' '}
                                {chunk.chunk_index ?? '—'}
                              </span>
                              {chunk.section_title ? (
                                <span
                                  className="lab-section-chip"
                                  title={chunk.section_title}
                                >
                                  {chunk.section_title}
                                </span>
                              ) : null}
                            </div>

                            <p
                              className={`lab-result-text${
                                isExpanded ? ' is-expanded' : ''
                              }`}
                            >
                              {text}
                            </p>

                            {needsToggle ? (
                              <button
                                type="button"
                                className="lab-expand-btn"
                                onClick={(event) => {
                                  event.stopPropagation()
                                  toggleExpanded(cardKey)
                                }}
                              >
                                {isExpanded ? 'Show less' : 'Show full passage'}
                              </button>
                            ) : null}

                            {rankBadges.length > 0 || secondaryParts.length > 0 ? (
                              <div className="lab-result-footer">
                                {rankBadges.map((badge) => (
                                  <span key={badge.key} className="lab-mini-badge">
                                    {badge.label}
                                  </span>
                                ))}
                                {secondaryParts.map((label) => (
                                  <span key={label} className="lab-mini-badge is-score">
                                    {label}
                                  </span>
                                ))}
                              </div>
                            ) : null}
                          </article>
                        )
                      })
                    )}
                  </div>
                </section>
              )
            })}
          </div>
        </div>
      ) : null}
    </div>
  )
}

export default ComparisonView
