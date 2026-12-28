import { useCallback, useEffect, useState } from 'react'
import {
  fetchDocumentPdfBlob,
  getDocumentFileUrl,
} from '../api/documents.js'
import { CloseIcon, DocumentIcon } from './Icons.jsx'
import '../styles/workspace-views.css'

function isPdfFilename(filename) {
  return typeof filename === 'string' && filename.toLowerCase().endsWith('.pdf')
}

function DocumentPreviewModal({ doc, previewUrl, initialPage = null, onClose }) {
  const [viewerError, setViewerError] = useState(false)
  const [fetchedUrl, setFetchedUrl] = useState(null)
  const [loadingPdf, setLoadingPdf] = useState(false)
  const [fetchError, setFetchError] = useState(null)
  const [retryToken, setRetryToken] = useState(0)

  const docId = doc?.id || null
  const isPdf = doc ? isPdfFilename(doc.filename) : false

  const handleRetry = useCallback(() => {
    setViewerError(false)
    setFetchError(null)
    setRetryToken((prev) => prev + 1)
  }, [])

  useEffect(() => {
    setViewerError(false)
    setFetchError(null)
    setFetchedUrl(null)
    setLoadingPdf(false)

    if (!docId || !isPdf || previewUrl) {
      return undefined
    }

    const controller = new AbortController()
    let createdUrl = null
    let cancelled = false

    setLoadingPdf(true)

    fetchDocumentPdfBlob(docId, { signal: controller.signal })
      .then((blob) => {
        if (cancelled) return
        createdUrl = URL.createObjectURL(blob)
        setFetchedUrl(createdUrl)
        setFetchError(null)
      })
      .catch((error) => {
        if (cancelled || error?.name === 'AbortError') return
        setFetchError(error?.message || 'Unable to load the original PDF.')
      })
      .finally(() => {
        if (!cancelled) {
          setLoadingPdf(false)
        }
      })

    return () => {
      cancelled = true
      controller.abort()
      if (createdUrl) {
        URL.revokeObjectURL(createdUrl)
      }
    }
  }, [docId, isPdf, previewUrl, retryToken])

  useEffect(() => {
    if (!doc) return undefined
    function handleKeyDown(event) {
      if (event.key === 'Escape') {
        onClose()
      }
    }
    window.addEventListener('keydown', handleKeyDown)
    return () => window.removeEventListener('keydown', handleKeyDown)
  }, [doc, onClose])

  if (!doc) return null

  const activeUrl = previewUrl || fetchedUrl
  const canEmbedPdf = isPdf && Boolean(activeUrl) && !viewerError && !fetchError
  const downloadHref = previewUrl || (isPdf ? getDocumentFileUrl(doc.id, { download: true }) : null)

  return (
    <div
      className="modal-backdrop wv-preview-backdrop"
      role="presentation"
      onClick={(event) => {
        if (event.target === event.currentTarget) {
          onClose()
        }
      }}
    >
      <div
        className="wv-preview-dialog"
        role="dialog"
        aria-modal="true"
        aria-labelledby="doc-preview-title"
      >
        <header className="wv-preview-header">
          <div className="wv-preview-title-wrap">
            <span className="doc-icon-tile">
              <DocumentIcon size={16} />
            </span>
            <div className="wv-preview-title-group">
              <h2 id="doc-preview-title" className="wv-preview-title" title={doc.filename}>
                {doc.filename}
              </h2>
              <span className="wv-preview-meta">
                {doc.pages} {doc.pages === 1 ? 'page' : 'pages'} &middot; {doc.chunks}{' '}
                {doc.chunks === 1 ? 'chunk' : 'chunks'} &middot; {doc.status} &middot; Added{' '}
                {doc.added}
              </span>
            </div>
          </div>

          <div className="wv-preview-actions">
            {isPdf && downloadHref && !fetchError ? (
              <a
                href={downloadHref}
                download={doc.filename}
                className="modal-btn is-secondary wv-preview-download"
              >
                Download PDF
              </a>
            ) : null}
            <button
              type="button"
              className="wv-preview-close"
              aria-label="Close document preview"
              onClick={onClose}
            >
              <CloseIcon size={17} />
            </button>
          </div>
        </header>

        <div className="wv-preview-body">
          {!isPdf ? (
            <div className="wv-preview-fallback" role="status">
              <p className="wv-preview-fallback-title">Unsupported document format</p>
              <p className="wv-preview-fallback-text">
                Embedded preview is only supported for PDF documents.
              </p>
            </div>
          ) : loadingPdf ? (
            <div className="wv-preview-fallback" role="status" aria-live="polite">
              <p className="wv-preview-fallback-title">Loading PDF preview...</p>
              <p className="wv-preview-fallback-text">
                Retrieving the original PDF document from the backend.
              </p>
            </div>
          ) : fetchError ? (
            <div className="wv-preview-fallback is-error" role="alert">
              <p className="wv-preview-fallback-title">Unable to preview PDF</p>
              <p className="wv-preview-fallback-text">{fetchError}</p>
              <button
                type="button"
                className="modal-btn is-secondary"
                onClick={handleRetry}
              >
                Retry
              </button>
            </div>
          ) : viewerError ? (
            <div className="wv-preview-fallback is-error" role="alert">
              <p className="wv-preview-fallback-title">PDF preview failed to load</p>
              <p className="wv-preview-fallback-text">
                Your browser could not display this PDF inline. Try downloading it using the
                button above.
              </p>
            </div>
          ) : canEmbedPdf ? (
            <iframe
              key={`${doc.id}-${initialPage || 'start'}`}
              src={`${activeUrl}#${
                initialPage && initialPage > 0 ? `page=${initialPage}&` : ''
              }toolbar=1&navpanes=0`}
              title={`PDF preview of ${doc.filename}`}
              className="wv-pdf-iframe"
              onError={() => setViewerError(true)}
            />
          ) : null}
        </div>
      </div>
    </div>
  )
}

export default DocumentPreviewModal
