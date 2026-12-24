import { useMemo, useState } from 'react'
import { DocumentIcon } from './Icons.jsx'

const METHOD_KEYS = ['bm25', 'semantic', 'hybrid_rrf', 'reranked']

const METHOD_DISPLAY_LABELS = {
  bm25: 'BM25',
  semantic: 'Semantic',
  hybrid_rrf: 'Hybrid RRF',
  reranked: 'Hybrid + Cross-Encoder',
}

function formatMetric(value) {
  if (typeof value !== 'number' || !Number.isFinite(value)) return '—'
  return value.toFixed(4)
}

function identityToKey(identity) {
  if (!Array.isArray(identity)) return ''
  return `${identity[0] ?? ''}:${identity[1] ?? ''}:${identity[2] ?? ''}`
}

function BenchmarkView({
  summary,
  loading,
  error,
  onRetry,
  selectedQuestionId,
  questionDetail,
  questionLoading,
  questionError,
  onSelectQuestion,
}) {
  const [cutoff, setCutoff] = useState('5')
  const [highlightedId, setHighlightedId] = useState(null)
  const [expandedCards, setExpandedCards] = useState(() => new Set())

  const availableCutoffs = summary?.cutoffs || [1, 3, 5]

  const bestPerMetric = useMemo(() => {
    const best = { precision: -1, recall: -1, reciprocal_rank: -1, ndcg: -1 }
    if (!summary?.methods) return best
    for (const key of METHOD_KEYS) {
      const macro = summary.methods[key]?.macro_average
      if (!macro) continue
      for (const metric of Object.keys(best)) {
        const val = macro[metric]?.[cutoff]
        if (typeof val === 'number' && val > best[metric]) {
          best[metric] = val
        }
      }
    }
    return best
  }, [summary, cutoff])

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

  if (loading && !summary) {
    return (
      <div className="doc-state-box lab-loading-box" role="status" aria-live="polite">
        Loading precomputed benchmark reports...
      </div>
    )
  }

  if (error && !summary) {
    return (
      <div className="kb-banner is-error" role="alert">
        <span className="kb-banner-content">{error}</span>
        <button type="button" className="kb-banner-action" onClick={onRetry}>
          Retry
        </button>
      </div>
    )
  }

  if (!summary) {
    return null
  }

  const rerankedMeta = summary.methods?.reranked?.metadata || {}

  return (
    <div className="lab-view">
      <div className="lab-disclosure-banner" role="note">
        <strong>Evaluation note:</strong> This precomputed benchmark contains{' '}
        <strong>{summary.question_count} manually evaluated questions</strong> across{' '}
        {summary.corpus_chunk_count ?? '—'} chunks from the three benchmark research papers.
        Metrics reflect saved offline runs and should be interpreted as directional evidence
        rather than a large-scale benchmark.
      </div>

      {summary.warnings?.length > 0 ? (
        <div className="kb-banner is-warning" role="alert">
          <div className="kb-banner-content">
            <ul className="kb-banner-list lab-warning-list-compact">
              {summary.warnings.map((warning, idx) => (
                <li key={idx}>{warning}</li>
              ))}
            </ul>
          </div>
        </div>
      ) : null}

      <div className="lab-bench-top-card">
        <div className="lab-bench-top-header">
          <div>
            <p className="lab-card-eyebrow">Macro Averages (Precomputed)</p>
            <div className="lab-chip-grid">
              <span className="lab-meta-chip">
                Questions: <strong>{summary.question_count}</strong>
              </span>
              <span className="lab-meta-chip">
                Chunks: <strong>{summary.corpus_chunk_count ?? '—'}</strong>
              </span>
              {rerankedMeta.candidate_k ? (
                <span className="lab-meta-chip">
                  candidate_k: <strong>{rerankedMeta.candidate_k}</strong>
                </span>
              ) : null}
              {rerankedMeta.model_name ? (
                <span className="lab-meta-chip" title="Cross-encoder reranker model">
                  Model: <strong>{rerankedMeta.model_name}</strong>
                </span>
              ) : null}
            </div>
          </div>

          <div className="lab-param-group">
            <span className="lab-param-label">Cutoff</span>
            <div className="lab-segmented" role="radiogroup" aria-label="Evaluation cutoff K">
              {availableCutoffs.map((k) => {
                const kStr = String(k)
                return (
                  <button
                    key={kStr}
                    type="button"
                    role="radio"
                    aria-checked={cutoff === kStr}
                    className={`lab-seg-btn${cutoff === kStr ? ' is-active' : ''}`}
                    onClick={() => setCutoff(kStr)}
                  >
                    K={k}
                  </button>
                )
              })}
            </div>
          </div>
        </div>

        <div className="lab-metrics-table-wrap">
          <table className="lab-metrics-table">
            <thead>
              <tr>
                <th>Method</th>
                <th>Score Type</th>
                <th className="is-num">Precision@{cutoff}</th>
                <th className="is-num">Recall@{cutoff}</th>
                <th className="is-num">MRR@{cutoff}</th>
                <th className="is-num">nDCG@{cutoff}</th>
              </tr>
            </thead>
            <tbody>
              {METHOD_KEYS.map((key) => {
                const method = summary.methods[key]
                if (!method) return null
                const macro = method.macro_average
                const isOk = method.status === 'ok' && macro

                return (
                  <tr key={key}>
                    <td className="lab-table-method">
                      {method.label || METHOD_DISPLAY_LABELS[key]}
                    </td>
                    <td>
                      <span
                        className="lab-score-type-pill"
                        title={method.score_description || method.score_type}
                      >
                        {method.score_type}
                      </span>
                    </td>
                    {isOk ? (
                      <>
                        {(['precision', 'recall', 'reciprocal_rank', 'ndcg']).map(
                          (metricName) => {
                            const val = macro[metricName]?.[cutoff]
                            const isBest =
                              typeof val === 'number' &&
                              bestPerMetric[metricName] > 0 &&
                              Math.abs(val - bestPerMetric[metricName]) < 1e-9
                            return (
                              <td
                                key={metricName}
                                className={`is-num${isBest ? ' is-best' : ''}`}
                              >
                                {formatMetric(val)}
                              </td>
                            )
                          },
                        )}
                      </>
                    ) : (
                      <td colSpan={4} className="lab-table-error">
                        {method.status}: {method.error || 'Report unavailable.'}
                      </td>
                    )}
                  </tr>
                )
              })}
            </tbody>
          </table>
        </div>

        <div className="lab-metric-bars-grid">
          {(['ndcg', 'recall']).map((metricName) => {
            const label = metricName === 'ndcg' ? `nDCG@${cutoff}` : `Recall@${cutoff}`
            return (
              <div key={metricName} className="lab-metric-bar-card">
                <p className="lab-card-eyebrow">{label} Comparison</p>
                <div className="lab-latency-bars">
                  {METHOD_KEYS.map((key) => {
                    const method = summary.methods[key]
                    const val = method?.macro_average?.[metricName]?.[cutoff]
                    const hasVal = typeof val === 'number' && Number.isFinite(val)
                    const widthPct = hasVal ? Math.max(2, Math.round(val * 100)) : 0
                    return (
                      <div key={key} className="lab-latency-row">
                        <span className="lab-latency-label">
                          {METHOD_DISPLAY_LABELS[key]}
                        </span>
                        <div className="lab-latency-track">
                          {hasVal ? (
                            <div
                              className={`lab-latency-fill is-${key}`}
                              style={{ width: `${widthPct}%` }}
                            />
                          ) : null}
                        </div>
                        <span className="lab-latency-value">
                          {hasVal ? formatMetric(val) : '—'}
                        </span>
                      </div>
                    )
                  })}
                </div>
              </div>
            )
          })}
        </div>
      </div>

      <div className="lab-bench-inspector">
        <aside className="lab-question-list-card" aria-label="Benchmark questions">
          <p className="lab-card-eyebrow lab-q-list-title">
            Questions ({summary.questions.length})
          </p>
          <div className="lab-question-list">
            {summary.questions.map((q) => {
              const isSelected = q.question_id === selectedQuestionId
              return (
                <button
                  key={q.question_id}
                  type="button"
                  className={`lab-question-item${isSelected ? ' is-active' : ''}`}
                  onClick={() => {
                    setHighlightedId(null)
                    setExpandedCards(new Set())
                    onSelectQuestion(q.question_id)
                  }}
                >
                  <div className="lab-question-item-top">
                    <span className="lab-qid-pill">{q.question_id}</span>
                    <span className="lab-q-rel-count">
                      {q.relevant_chunk_count} rel
                    </span>
                  </div>
                  <p className="lab-question-item-text">{q.question}</p>
                  <span className="lab-question-item-src">
                    {q.source_document} &middot; p.{' '}
                    {(q.supporting_page_numbers || []).join(', ') || '—'}
                  </span>
                </button>
              )
            })}
          </div>
        </aside>

        <div className="lab-question-detail-wrap">
          {questionLoading ? (
            <div className="doc-state-box" role="status" aria-live="polite">
              Loading question comparison...
            </div>
          ) : questionError ? (
            <div className="kb-banner is-error" role="alert">
              <span className="kb-banner-content">{questionError}</span>
            </div>
          ) : !questionDetail ? (
            <div className="doc-state-box">
              Select a benchmark question to inspect all four methods.
            </div>
          ) : (
            <div className="lab-question-detail">
              <div className="lab-q-meta-card">
                <div className="lab-q-meta-top">
                  <span className="lab-qid-pill is-large">
                    {questionDetail.question_id}
                  </span>
                  <span className="lab-doc-meta-text">
                    {questionDetail.source_document} &middot; supporting pages:{' '}
                    {(questionDetail.supporting_page_numbers || []).join(', ') || '—'}
                  </span>
                </div>
                <h2 className="lab-q-heading">{questionDetail.question}</h2>
                {questionDetail.reference_answer ? (
                  <p className="lab-q-ref">
                    <strong>Reference answer:</strong> {questionDetail.reference_answer}
                  </p>
                ) : null}
                {questionDetail.relevant_chunks?.length > 0 ? (
                  <div className="lab-chip-grid">
                    {questionDetail.relevant_chunks.map((rc, idx) => (
                      <span key={idx} className="lab-meta-chip is-relevant-chip">
                        Relevant: {rc[0]} p.{rc[1]} #{rc[2]}
                      </span>
                    ))}
                  </div>
                ) : null}
              </div>

              <div className="lab-compare-grid">
                {METHOD_KEYS.map((methodKey) => {
                  const method = questionDetail.methods[methodKey]
                  if (!method) return null
                  const qMetrics = method.metrics?.[cutoff]
                  const items = method.results || []

                  return (
                    <section
                      key={methodKey}
                      className={`lab-method-col is-${methodKey}`}
                      aria-label={method.label || METHOD_DISPLAY_LABELS[methodKey]}
                    >
                      <header className="lab-method-header">
                        <div className="lab-method-title-row">
                          <h3 className="lab-method-title">
                            {method.label || METHOD_DISPLAY_LABELS[methodKey]}
                          </h3>
                          <span
                            className="lab-score-type-pill"
                            title={method.score_description || method.score_type}
                          >
                            {method.score_type}
                          </span>
                        </div>
                        {qMetrics ? (
                          <div className="lab-q-method-metrics">
                            <span>P@{cutoff} {formatMetric(qMetrics.precision)}</span>
                            <span>R@{cutoff} {formatMetric(qMetrics.recall)}</span>
                            <span>RR@{cutoff} {formatMetric(qMetrics.reciprocal_rank)}</span>
                            <span>nDCG@{cutoff} {formatMetric(qMetrics.ndcg)}</span>
                          </div>
                        ) : null}
                      </header>

                      <div className="lab-method-body">
                        {method.status !== 'ok' ? (
                          <div className="lab-method-state is-error" role="alert">
                            <strong>Unavailable</strong>
                            <p>{method.error || 'Report unavailable.'}</p>
                          </div>
                        ) : (
                          items.map((item) => {
                            const chunk = item.chunk
                            const idKey = identityToKey(item.identity)
                            const cardKey = `bench-${questionDetail.question_id}-${methodKey}-${item.rank}`
                            const isExpanded = expandedCards.has(cardKey)
                            const isHighlighted =
                              highlightedId !== null && highlightedId === idKey
                            const text = chunk?.text || ''
                            const needsToggle = text.length > 220

                            return (
                              <article
                                key={cardKey}
                                className={`lab-result-card${
                                  item.is_relevant ? ' is-relevant' : ''
                                }${isHighlighted ? ' is-highlighted' : ''}`}
                                onMouseEnter={() => setHighlightedId(idKey)}
                                onMouseLeave={() => setHighlightedId(null)}
                                onClick={() =>
                                  setHighlightedId((prev) =>
                                    prev === idKey ? null : idKey,
                                  )
                                }
                              >
                                <div className="lab-result-top">
                                  <div className="lab-result-rank-wrap">
                                    <span className="lab-rank-pill">#{item.rank}</span>
                                    {item.is_relevant ? (
                                      <span className="lab-relevant-badge">
                                        Relevant
                                      </span>
                                    ) : null}
                                  </div>
                                  <span
                                    className="search-score-badge lab-primary-score"
                                    title={method.score_description || method.score_type}
                                  >
                                    {formatMetric(item.score)}
                                  </span>
                                </div>

                                <div className="lab-result-source">
                                  <span className="lab-doc-icon" aria-hidden="true">
                                    <DocumentIcon size={13} />
                                  </span>
                                  <span
                                    className="lab-doc-name"
                                    title={item.identity?.[0] || 'Unknown document'}
                                  >
                                    {item.identity?.[0] || 'Unknown document'}
                                  </span>
                                </div>

                                <div className="lab-result-meta">
                                  <span>
                                    p. {item.identity?.[1] ?? '—'} &middot; chunk{' '}
                                    {item.identity?.[2] ?? '—'}
                                  </span>
                                  {chunk?.section_title ? (
                                    <span
                                      className="lab-section-chip"
                                      title={chunk.section_title}
                                    >
                                      {chunk.section_title}
                                    </span>
                                  ) : null}
                                </div>

                                {text ? (
                                  <>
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
                                  </>
                                ) : (
                                  <p className="lab-result-text is-muted">
                                    Passage text unavailable.
                                  </p>
                                )}

                                {item.secondary_scores?.rrf_score != null &&
                                methodKey === 'reranked' ? (
                                  <div className="lab-result-footer">
                                    <span className="lab-mini-badge is-score">
                                      RRF {formatMetric(item.secondary_scores.rrf_score)}
                                    </span>
                                  </div>
                                ) : null}
                                {item.retriever_ranks &&
                                Object.keys(item.retriever_ranks).length > 0 ? (
                                  <div className="lab-result-footer">
                                    {typeof item.retriever_ranks.keyword === 'number' ? (
                                      <span className="lab-mini-badge">
                                        BM25 #{item.retriever_ranks.keyword}
                                      </span>
                                    ) : null}
                                    {typeof item.retriever_ranks.semantic === 'number' ? (
                                      <span className="lab-mini-badge">
                                        Semantic #{item.retriever_ranks.semantic}
                                      </span>
                                    ) : null}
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
          )}
        </div>
      </div>
    </div>
  )
}

export default BenchmarkView
