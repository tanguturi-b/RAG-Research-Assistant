import { useEffect, useState } from 'react'
import { FlaskIcon, RefreshIcon } from './Icons.jsx'
import ComparisonView from './ComparisonView.jsx'
import BenchmarkView from './BenchmarkView.jsx'
import { useRetrievalLab } from '../hooks/useRetrievalLab.js'
import '../styles/retrieval-lab.css'

function RetrievalLabPanel({ hiddenOnMobile }) {
  const [activeTab, setActiveTab] = useState('compare')
  const lab = useRetrievalLab()

  useEffect(() => {
    if (activeTab === 'benchmarks' && !lab.benchmarkSummary && !lab.benchmarkLoading) {
      lab.loadBenchmarkSummary()
    }
  }, [activeTab, lab.benchmarkSummary, lab.benchmarkLoading, lab.loadBenchmarkSummary])

  const liveStatus = lab.status?.live
  const benchStatus = lab.status?.benchmark
  const rerankerStatus = lab.status?.reranker

  let rerankerDotClass = 'is-muted'
  let rerankerText = 'Reranker: Checking...'
  if (rerankerStatus) {
    if (rerankerStatus.available) {
      rerankerDotClass = 'is-ok'
      rerankerText = rerankerStatus.model_dir_name
        ? `Reranker: ${rerankerStatus.model_dir_name}`
        : 'Reranker: Available'
    } else {
      rerankerDotClass = 'is-warning'
      rerankerText = 'Reranker: Unavailable'
    }
  } else if (lab.statusError) {
    rerankerDotClass = 'is-error'
    rerankerText = 'Reranker: Unknown'
  }

  return (
    <section
      className={`lab-panel panel-scroll${hiddenOnMobile ? ' panel-hidden-mobile' : ''}`}
      aria-label="Retrieval Lab"
    >
      <div className="lab-content">
        <header className="lab-header">
          <div className="lab-header-top">
            <div className="lab-title-group">
              <span className="lab-title-icon" aria-hidden="true">
                <FlaskIcon size={18} />
              </span>
              <div>
                <h1 className="lab-heading">Retrieval Lab</h1>
                <p className="lab-subtitle">
                  Compare BM25, Semantic, Hybrid RRF, and Cross-Encoder reranking side by side.
                </p>
              </div>
            </div>

            <button
              type="button"
              className="lab-refresh-btn"
              disabled={lab.statusLoading}
              onClick={() => lab.refreshStatus()}
              title="Refresh corpus and reranker status"
            >
              <RefreshIcon size={14} />
              <span>{lab.statusLoading ? 'Refreshing...' : 'Refresh Status'}</span>
            </button>
          </div>

          <div className="lab-status-strip" role="status" aria-live="polite">
            <span className="lab-status-pill">
              <span
                className={`lab-status-dot ${
                  liveStatus
                    ? liveStatus.ready
                      ? 'is-ok'
                      : 'is-warning'
                    : 'is-muted'
                }`}
                aria-hidden="true"
              />
              <span>
                Live:{' '}
                {liveStatus
                  ? `${liveStatus.chunk_count} chunks`
                  : 'Checking...'}
              </span>
            </span>

            <span className="lab-status-pill">
              <span
                className={`lab-status-dot ${
                  benchStatus
                    ? benchStatus.available
                      ? 'is-ok'
                      : 'is-error'
                    : 'is-muted'
                }`}
                aria-hidden="true"
              />
              <span>
                Benchmark:{' '}
                {benchStatus
                  ? benchStatus.available
                    ? `${benchStatus.chunk_count ?? 0} chunks · ${
                        benchStatus.index_loaded ? 'Cached' : 'Lazy init'
                      }`
                    : 'Unavailable'
                  : 'Checking...'}
              </span>
            </span>

            <span
              className="lab-status-pill"
              title={rerankerStatus?.reason || 'Cross-encoder reranker status'}
            >
              <span
                className={`lab-status-dot ${rerankerDotClass}`}
                aria-hidden="true"
              />
              <span>{rerankerText}</span>
            </span>
          </div>

          {lab.statusError ? (
            <div className="kb-banner is-error lab-inline-banner" role="alert">
              <span className="kb-banner-content">{lab.statusError}</span>
            </div>
          ) : null}

          <div className="lab-tabs" role="tablist" aria-label="Retrieval Lab sections">
            <button
              type="button"
              role="tab"
              aria-selected={activeTab === 'compare'}
              className={`lab-tab-btn${activeTab === 'compare' ? ' is-active' : ''}`}
              onClick={() => setActiveTab('compare')}
            >
              Live Comparison
            </button>
            <button
              type="button"
              role="tab"
              aria-selected={activeTab === 'benchmarks'}
              className={`lab-tab-btn${activeTab === 'benchmarks' ? ' is-active' : ''}`}
              onClick={() => setActiveTab('benchmarks')}
            >
              Benchmark Reports
            </button>
          </div>
        </header>

        {activeTab === 'compare' ? (
          <ComparisonView
            status={lab.status}
            query={lab.query}
            onQueryChange={lab.setQuery}
            corpus={lab.corpus}
            onCorpusChange={lab.setCorpus}
            topK={lab.topK}
            onTopKChange={lab.setTopK}
            candidateK={lab.candidateK}
            onCandidateKChange={lab.setCandidateK}
            result={lab.comparisonResult}
            comparing={lab.comparing}
            error={lab.compareError}
            onRun={lab.runComparison}
            onClear={lab.clearComparison}
            onClearError={lab.clearCompareError}
          />
        ) : (
          <BenchmarkView
            summary={lab.benchmarkSummary}
            loading={lab.benchmarkLoading}
            error={lab.benchmarkError}
            onRetry={() => lab.loadBenchmarkSummary({ force: true })}
            selectedQuestionId={lab.selectedQuestionId}
            questionDetail={lab.questionDetail}
            questionLoading={lab.questionLoading}
            questionError={lab.questionError}
            onSelectQuestion={lab.selectBenchmarkQuestion}
          />
        )}
      </div>
    </section>
  )
}

export default RetrievalLabPanel
