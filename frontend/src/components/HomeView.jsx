import {
  DocumentIcon,
  EyeIcon,
  FlaskIcon,
  RefreshIcon,
  SparkleIcon,
} from './Icons.jsx'
import '../styles/workspace-views.css'

function getStatusClass(rawStatus) {
  if (rawStatus === 'completed') return 'is-indexed'
  if (rawStatus === 'processing') return 'is-processing'
  return 'is-failed'
}

function HomeView({
  documents,
  loading,
  loadError,
  startupStatus,
  startupError,
  labStatus,
  labStatusLoading,
  labStatusError,
  onRefreshAll,
  onNavigate,
  onPreviewDocument,
}) {
  const indexedCount = documents.filter((d) => d.rawStatus === 'completed').length
  const processingCount = documents.filter((d) => d.rawStatus === 'processing').length
  const failedCount = documents.filter((d) => d.rawStatus === 'failed').length
  const recentDocuments = documents.slice(0, 5)

  const liveChunkCount =
    typeof labStatus?.live?.chunk_count === 'number'
      ? labStatus.live.chunk_count
      : documents.reduce((sum, doc) => sum + (doc.chunks || 0), 0)

  const chunkSourceNote =
    typeof labStatus?.live?.chunk_count === 'number'
      ? 'Live vector index'
      : documents.length > 0
        ? 'From document records'
        : 'No indexed chunks yet'

  const backendReachable = !loadError && (!startupError || Boolean(labStatus))
  const rerankerAvailable = labStatus?.reranker?.available === true

  let backendLabel = 'Checking...'
  let backendDotClass = 'is-muted'
  if (!loading || startupStatus || labStatus) {
    if (loadError && startupError && labStatusError) {
      backendLabel = 'Unavailable'
      backendDotClass = 'is-error'
    } else if (loadError || startupError || labStatusError) {
      backendLabel = 'Partial'
      backendDotClass = 'is-warning'
    } else {
      backendLabel = 'Connected'
      backendDotClass = 'is-ok'
    }
  }

  return (
    <section className="wv-panel panel-scroll" aria-label="Home Dashboard">
      <div className="wv-content">
        <header className="wv-header">
          <div>
            <h1 className="wv-heading">Home</h1>
            <p className="wv-subtitle">
              Overview of your indexed research library and local retrieval stack.
            </p>
          </div>

          <button
            type="button"
            className="lab-refresh-btn"
            disabled={loading || labStatusLoading}
            onClick={onRefreshAll}
            aria-label="Refresh dashboard data"
          >
            <RefreshIcon size={14} />
            <span>{loading || labStatusLoading ? 'Refreshing...' : 'Refresh'}</span>
          </button>
        </header>

        {loadError ? (
          <div className="kb-banner is-error" role="alert">
            <span className="kb-banner-content">{loadError}</span>
          </div>
        ) : null}

        <div className="wv-stats-grid" role="region" aria-label="Library statistics">
          <article className="wv-stat-card">
            <span className="wv-stat-label">Uploaded Documents</span>
            <span className="wv-stat-value">
              {loading && documents.length === 0 ? '—' : documents.length}
            </span>
            <span className="wv-stat-meta">
              {indexedCount} indexed
              {processingCount > 0 ? ` · ${processingCount} processing` : ''}
              {failedCount > 0 ? ` · ${failedCount} failed` : ''}
            </span>
          </article>

          <article className="wv-stat-card">
            <span className="wv-stat-label">Indexed Chunks</span>
            <span className="wv-stat-value">
              {loading && !labStatus && documents.length === 0 ? '—' : liveChunkCount}
            </span>
            <span className="wv-stat-meta">{chunkSourceNote}</span>
          </article>

          <article className="wv-stat-card">
            <span className="wv-stat-label">Backend Status</span>
            <span className="wv-stat-status">
              <span className={`lab-status-dot ${backendDotClass}`} aria-hidden="true" />
              <span>{backendLabel}</span>
            </span>
            <span className="wv-stat-meta">
              {startupStatus
                ? `${startupStatus.restoredDocuments} restored · ${startupStatus.skippedDocuments} skipped`
                : startupError
                  ? 'Restoration status unavailable'
                  : 'Checking restoration...'}
            </span>
          </article>

          <article className="wv-stat-card">
            <span className="wv-stat-label">Cross-Encoder Reranker</span>
            <span className="wv-stat-status">
              <span
                className={`lab-status-dot ${
                  labStatus
                    ? rerankerAvailable
                      ? 'is-ok'
                      : 'is-warning'
                    : labStatusError
                      ? 'is-error'
                      : 'is-muted'
                }`}
                aria-hidden="true"
              />
              <span>
                {labStatus
                  ? rerankerAvailable
                    ? 'Available'
                    : 'Unavailable'
                  : labStatusError
                    ? 'Unknown'
                    : 'Checking...'}
              </span>
            </span>
            <span className="wv-stat-meta">
              {labStatus?.reranker?.model_dir_name ||
                labStatus?.reranker?.reason ||
                (backendReachable ? 'Status checked via Retrieval Lab' : 'Backend unreachable')}
            </span>
          </article>
        </div>

        <div className="wv-section">
          <h2 className="wv-section-title">Quick Actions</h2>
          <div className="wv-actions-grid">
            <button
              type="button"
              className="wv-action-card"
              onClick={() => onNavigate('documents')}
            >
              <span className="wv-action-icon is-blue" aria-hidden="true">
                <DocumentIcon size={18} />
              </span>
              <div className="wv-action-body">
                <span className="wv-action-title">My Documents</span>
                <span className="wv-action-desc">
                  Upload PDFs, search passages, and manage your library.
                </span>
              </div>
            </button>

            <button
              type="button"
              className="wv-action-card"
              onClick={() => onNavigate('assistant')}
            >
              <span className="wv-action-icon is-charcoal" aria-hidden="true">
                <SparkleIcon size={18} />
              </span>
              <div className="wv-action-body">
                <span className="wv-action-title">Research Assistant</span>
                <span className="wv-action-desc">
                  Ask grounded questions with inline source citations.
                </span>
              </div>
            </button>

            <button
              type="button"
              className="wv-action-card"
              onClick={() => onNavigate('lab')}
            >
              <span className="wv-action-icon is-green" aria-hidden="true">
                <FlaskIcon size={18} />
              </span>
              <div className="wv-action-body">
                <span className="wv-action-title">Retrieval Lab</span>
                <span className="wv-action-desc">
                  Compare BM25, Semantic, Hybrid RRF, and Cross-Encoder results.
                </span>
              </div>
            </button>
          </div>
        </div>

        <div className="wv-section">
          <div className="wv-section-header">
            <h2 className="wv-section-title">Recent Documents</h2>
            {documents.length > 0 ? (
              <button
                type="button"
                className="search-clear-link"
                onClick={() => onNavigate('documents')}
              >
                View all ({documents.length})
              </button>
            ) : null}
          </div>

          {loading && documents.length === 0 ? (
            <div className="doc-state-box" role="status" aria-live="polite">
              Loading recent documents...
            </div>
          ) : recentDocuments.length === 0 ? (
            <div className="doc-state-box" role="status">
              No documents uploaded yet. Open{' '}
              <button
                type="button"
                className="wv-inline-link"
                onClick={() => onNavigate('documents')}
              >
                My Documents
              </button>{' '}
              to upload your first PDF.
            </div>
          ) : (
            <div className="wv-recent-list" role="region" aria-label="Recent documents">
              {recentDocuments.map((doc) => {
                const isProcessing = doc.rawStatus === 'processing'
                const isFailed = doc.rawStatus === 'failed'
                return (
                  <article key={doc.id} className="wv-recent-row">
                    <div className="doc-file-cell">
                      <span
                        className={`doc-icon-tile${isProcessing ? ' is-processing' : ''}${
                          isFailed ? ' is-failed' : ''
                        }`}
                      >
                        <DocumentIcon size={16} />
                      </span>
                      <div className="doc-filename-group">
                        <span className="doc-filename" title={doc.filename}>
                          {doc.filename}
                        </span>
                        <span className="wv-recent-sub">
                          {doc.pages} pages &middot; {doc.chunks} chunks &middot; {doc.added}
                        </span>
                      </div>
                    </div>

                    <div className="wv-recent-right">
                      <span className={`status-pill ${getStatusClass(doc.rawStatus)}`}>
                        {doc.status}
                      </span>
                      <button
                        type="button"
                        className="doc-action-btn"
                        aria-label={`View ${doc.filename}`}
                        title="Preview document"
                        onClick={() => onPreviewDocument(doc)}
                      >
                        <EyeIcon size={15} />
                      </button>
                    </div>
                  </article>
                )
              })}
            </div>
          )}
        </div>
      </div>
    </section>
  )
}

export default HomeView
