import { useMemo } from 'react'
import { annotateDocuments } from '../utils/documentFormatters.js'
import {
  ChevronDownIcon,
  DocumentIcon,
  EyeIcon,
  TrashIcon,
} from './Icons.jsx'

function getStatusClass(rawStatus) {
  if (rawStatus === 'completed') return 'is-indexed'
  if (rawStatus === 'processing') return 'is-processing'
  return 'is-failed'
}

function DocumentLibrary({
  documents,
  loading,
  loadError,
  deletingId,
  onRequestDelete,
  onPreviewDocument,
}) {
  const annotatedDocs = useMemo(
    () => annotateDocuments(documents),
    [documents],
  )

  if (loading) {
    return (
      <div className="doc-state-box" role="status" aria-live="polite">
        Loading documents...
      </div>
    )
  }

  if (loadError) {
    return null
  }

  if (documents.length === 0) {
    return (
      <div className="doc-state-box" role="status">
        No documents indexed yet. Upload a PDF to get started.
      </div>
    )
  }

  return (
    <div className="doc-table" role="region" aria-label="Document library">
      <div className="doc-table-head" aria-hidden="true">
        <span className="doc-head-sortable">
          File Name
          <ChevronDownIcon size={12} />
        </span>
        <span>Pages</span>
        <span>Status</span>
        <span className="doc-col-added">Added</span>
        <span className="doc-table-head-align-right">Actions</span>
      </div>

      {annotatedDocs.map((doc) => {
        const isProcessing = doc.rawStatus === 'processing'
        const isFailed = doc.rawStatus === 'failed'
        const isDeleting = deletingId === doc.id
        const deleteDisabled = isProcessing || deletingId !== null

        return (
          <article key={doc.id} className="doc-row">
            <div className="doc-file-cell">
              <span
                className={`doc-icon-tile${isProcessing ? ' is-processing' : ''}${
                  isFailed ? ' is-failed' : ''
                }`}
              >
                <DocumentIcon size={17} />
              </span>
              <div className="doc-filename-group">
                <span className="doc-filename" title={doc.filename}>
                  {doc.filename}
                </span>
                <span className="doc-meta-sub">
                  {doc.pages} pages &middot; {doc.added}
                  {doc.displayDiscriminator ? ` · ${doc.displayDiscriminator}` : ''}
                </span>
                {doc.isContentDuplicate ? (
                  <span
                    className="doc-dup-badge is-duplicate"
                    title={`Identical PDF content (SHA-256: ${doc.contentHash})`}
                  >
                    Duplicate content ({doc.duplicateContentCount} copies)
                  </span>
                ) : doc.isSameNameDifferentContent ? (
                  <span
                    className="doc-dup-badge is-distinct"
                    title={`Same filename as another document, different content (SHA-256: ${doc.contentHash || 'legacy'})`}
                  >
                    Distinct content
                  </span>
                ) : null}
                {isFailed && doc.errorMessage ? (
                  <span className="doc-error-sub" title={doc.errorMessage}>
                    {doc.errorMessage}
                  </span>
                ) : null}
              </div>
            </div>

            <span className="doc-pages">{doc.pages}</span>

            <div className="doc-row-footer">
              <div className="doc-status-cell">
                <span className={`status-pill ${getStatusClass(doc.rawStatus)}`}>
                  {doc.status}
                </span>
              </div>

              <span className="doc-added doc-col-added">{doc.added}</span>

              <div className="doc-actions">
                <button
                  type="button"
                  className="doc-action-btn"
                  aria-label={`View ${doc.filename}`}
                  title="Preview document"
                  onClick={() => onPreviewDocument?.(doc)}
                >
                  <EyeIcon size={15} />
                </button>
                <button
                  type="button"
                  className="doc-action-btn is-danger"
                  aria-label={`Delete ${doc.filename}`}
                  title={
                    isProcessing
                      ? 'Cannot delete while processing'
                      : isDeleting
                        ? 'Deleting...'
                        : 'Delete document'
                  }
                  disabled={deleteDisabled}
                  onClick={() => onRequestDelete(doc)}
                >
                  <TrashIcon size={15} />
                </button>
              </div>
            </div>
          </article>
        )
      })}
    </div>
  )
}

export default DocumentLibrary
