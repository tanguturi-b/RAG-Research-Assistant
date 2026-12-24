import { useCallback, useEffect, useState } from 'react'
import pkg from '../../package.json'
import { requestJson } from '../api/client.js'
import { fetchStartupStatus } from '../api/documents.js'
import { fetchRetrievalLabStatus } from '../api/retrievalLab.js'
import { RefreshIcon } from './Icons.jsx'
import '../styles/workspace-views.css'

function formatTime(date) {
  if (!date) return '—'
  return date.toLocaleTimeString(undefined, {
    hour: '2-digit',
    minute: '2-digit',
    second: '2-digit',
  })
}

function SettingsView({
  startupStatus,
  startupError,
  labStatus,
  labStatusError,
  onSyncStatuses,
}) {
  const [checking, setChecking] = useState(false)
  const [backendMessage, setBackendMessage] = useState(null)
  const [backendOk, setBackendOk] = useState(null)
  const [backendLatencyMs, setBackendLatencyMs] = useState(null)
  const [backendError, setBackendError] = useState(null)
  const [localStartup, setLocalStartup] = useState(startupStatus)
  const [localLab, setLocalLab] = useState(labStatus)
  const [lastChecked, setLastChecked] = useState(null)

  const checkConnection = useCallback(async () => {
    setChecking(true)
    setBackendError(null)
    const started = performance.now()

    const [homeRes, startupRes, labRes] = await Promise.allSettled([
      requestJson('/', { method: 'GET' }),
      fetchStartupStatus(),
      fetchRetrievalLabStatus(),
    ])

    const elapsed = Math.round(performance.now() - started)
    setBackendLatencyMs(elapsed)
    setLastChecked(new Date())

    if (homeRes.status === 'fulfilled') {
      setBackendOk(true)
      setBackendMessage(homeRes.value?.message || 'Backend API responded.')
    } else {
      setBackendOk(false)
      setBackendMessage(null)
      setBackendError(homeRes.reason?.message || 'Backend API unreachable.')
    }

    if (startupRes.status === 'fulfilled') {
      setLocalStartup(startupRes.value)
    }
    if (labRes.status === 'fulfilled') {
      setLocalLab(labRes.value)
    }

    if (typeof onSyncStatuses === 'function') {
      onSyncStatuses({
        startup: startupRes.status === 'fulfilled' ? startupRes.value : undefined,
        lab: labRes.status === 'fulfilled' ? labRes.value : undefined,
      })
    }

    setChecking(false)
  }, [onSyncStatuses])

  useEffect(() => {
    checkConnection()
  }, [checkConnection])

  const effectiveStartup = localStartup || startupStatus
  const effectiveLab = localLab || labStatus

  let connectionDot = 'is-muted'
  let connectionText = 'Checking...'
  if (backendOk === true) {
    connectionDot = 'is-ok'
    connectionText = 'Connected'
  } else if (backendOk === false) {
    connectionDot = 'is-error'
    connectionText = 'Unreachable'
  }

  return (
    <section className="wv-panel panel-scroll" aria-label="Settings">
      <div className="wv-content wv-content-narrow">
        <header className="wv-header">
          <div>
            <h1 className="wv-heading">Settings</h1>
            <p className="wv-subtitle">
              Application details, backend connectivity, and read-only local model status.
            </p>
          </div>

          <button
            type="button"
            className="lab-refresh-btn"
            disabled={checking}
            onClick={checkConnection}
            aria-label="Check backend connection"
          >
            <RefreshIcon size={14} />
            <span>{checking ? 'Checking...' : 'Check Connection'}</span>
          </button>
        </header>

        {backendError ? (
          <div className="kb-banner is-error" role="alert">
            <span className="kb-banner-content">{backendError}</span>
          </div>
        ) : null}

        <div className="wv-info-grid">
          <section className="wv-info-card" aria-label="Backend connection">
            <h2 className="wv-card-title">Backend Connection</h2>
            <dl className="wv-dl">
              <div className="wv-dl-row">
                <dt>Status</dt>
                <dd className="wv-dd-status">
                  <span className={`lab-status-dot ${connectionDot}`} aria-hidden="true" />
                  <span>{connectionText}</span>
                </dd>
              </div>
              <div className="wv-dl-row">
                <dt>API Response</dt>
                <dd>{backendMessage || (backendError ? 'Unavailable' : '—')}</dd>
              </div>
              <div className="wv-dl-row">
                <dt>Round-trip Latency</dt>
                <dd className="wv-mono">
                  {typeof backendLatencyMs === 'number' ? `${backendLatencyMs} ms` : '—'}
                </dd>
              </div>
              <div className="wv-dl-row">
                <dt>Last Checked</dt>
                <dd className="wv-mono">{formatTime(lastChecked)}</dd>
              </div>
              <div className="wv-dl-row">
                <dt>Startup Restoration</dt>
                <dd>
                  {effectiveStartup
                    ? `${effectiveStartup.restoredDocuments} restored · ${effectiveStartup.skippedDocuments} skipped`
                    : startupError
                      ? 'Unavailable'
                      : '—'}
                </dd>
              </div>
            </dl>
          </section>

          <section className="wv-info-card" aria-label="Application information">
            <h2 className="wv-card-title">Application</h2>
            <dl className="wv-dl">
              <div className="wv-dl-row">
                <dt>Name</dt>
                <dd>Research Intelligence Assistant</dd>
              </div>
              <div className="wv-dl-row">
                <dt>Frontend Version</dt>
                <dd className="wv-mono">{pkg.version}</dd>
              </div>
              <div className="wv-dl-row">
                <dt>API Proxy Prefix</dt>
                <dd className="wv-mono">/api</dd>
              </div>
              <div className="wv-dl-row">
                <dt>Live Indexed Chunks</dt>
                <dd className="wv-mono">
                  {typeof effectiveLab?.live?.chunk_count === 'number'
                    ? effectiveLab.live.chunk_count
                    : '—'}
                </dd>
              </div>
              <div className="wv-dl-row">
                <dt>Benchmark Corpus</dt>
                <dd>
                  {effectiveLab?.benchmark
                    ? effectiveLab.benchmark.available
                      ? `${effectiveLab.benchmark.chunk_count ?? 0} chunks (${
                          effectiveLab.benchmark.index_loaded ? 'cached' : 'lazy init'
                        })`
                      : 'Unavailable'
                    : labStatusError
                      ? 'Unavailable'
                      : '—'}
                </dd>
              </div>
            </dl>
          </section>

          <section className="wv-info-card wv-info-card-wide" aria-label="Local models">
            <h2 className="wv-card-title">Local Models &amp; Runtime</h2>
            <dl className="wv-dl">
              <div className="wv-dl-row">
                <dt>Cross-Encoder Reranker</dt>
                <dd className="wv-dd-status">
                  <span
                    className={`lab-status-dot ${
                      effectiveLab?.reranker
                        ? effectiveLab.reranker.available
                          ? 'is-ok'
                          : 'is-warning'
                        : 'is-muted'
                    }`}
                    aria-hidden="true"
                  />
                  <span>
                    {effectiveLab?.reranker
                      ? effectiveLab.reranker.available
                        ? effectiveLab.reranker.model_dir_name || 'Available'
                        : `Unavailable (${effectiveLab.reranker.reason || 'not loaded'})`
                      : 'Status unavailable'}
                  </span>
                </dd>
              </div>
              <div className="wv-dl-row">
                <dt>Embedding &amp; LLM Models</dt>
                <dd>Configured server-side on the local backend stack</dd>
              </div>
              <div className="wv-dl-row">
                <dt>PDF File Preview</dt>
                <dd>
                  Enabled for uploaded and previously stored PDFs via inline browser viewing and
                  download.
                </dd>
              </div>
            </dl>
            <p className="wv-note">
              Runtime configuration is read-only in this interface and managed on the backend
              without exposing local filesystem paths.
            </p>
          </section>
        </div>
      </div>
    </section>
  )
}

export default SettingsView
