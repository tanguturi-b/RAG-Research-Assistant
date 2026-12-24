import { useRef, useState } from 'react'
import {
  ChevronRightIcon,
  CloseIcon,
  GridIcon,
  PlusIcon,
  SearchIcon,
} from './Icons.jsx'
import UploadDropzone from './UploadDropzone.jsx'
import DocumentLibrary from './DocumentLibrary.jsx'
import SearchResults from './SearchResults.jsx'
import ConfirmDeleteModal from './ConfirmDeleteModal.jsx'
import { useSearch } from '../hooks/useSearch.js'
import '../styles/knowledge-base.css'

function KnowledgeBasePanel({
  documents,
  loading,
  loadError,
  onRetryLoad,
  startupStatus,
  uploading,
  uploadProgress,
  uploadPhase,
  uploadError,
  uploadSuccess,
  onUpload,
  onClearUploadFeedback,
  deletingId,
  deleteError,
  onDelete,
  onClearDeleteError,
  onPreviewDocument,
  hiddenOnMobile,
}) {
  const fileInputRef = useRef(null)
  const [pendingDelete, setPendingDelete] = useState(null)
  const {
    query,
    setQuery,
    submittedQuery,
    results,
    retrievalMethod,
    searching,
    searchError,
    hasSearched,
    submitSearch,
    clearSearch,
    clearSearchError,
  } = useSearch({ topK: 5 })

  const showSearchResults = searching || hasSearched

  function handleSearchSubmit(event) {
    event.preventDefault()
    submitSearch(query)
  }

  const hasRestorationIssues =
    startupStatus &&
    (startupStatus.skippedDocuments > 0 ||
      startupStatus.corruptDocuments.length > 0)

  async function handleConfirmDelete() {
    if (!pendingDelete) return
    await onDelete(pendingDelete.id)
    setPendingDelete(null)
  }

  return (
    <section
      className={`kb-panel panel-scroll${hiddenOnMobile ? ' panel-hidden-mobile' : ''}`}
      aria-label="Knowledge Base"
    >
      <div className="kb-content">
        <header className="kb-header">
          <h1 className="kb-heading">Knowledge Base</h1>
        </header>

        <UploadDropzone
          fileInputRef={fileInputRef}
          uploading={uploading}
          uploadProgress={uploadProgress}
          uploadPhase={uploadPhase}
          onFileSelect={onUpload}
        />

        {hasRestorationIssues ? (
          <div className="kb-banner is-warning" role="alert">
            <div className="kb-banner-content">
              <strong>
                Startup restoration skipped {startupStatus.skippedDocuments}{' '}
                {startupStatus.skippedDocuments === 1 ? 'document' : 'documents'}
              </strong>
              {startupStatus.corruptDocuments.length > 0 ? (
                <ul className="kb-banner-list">
                  {startupStatus.corruptDocuments.map((item, index) => (
                    <li key={item.document_id || index}>
                      <code>{item.document_id || 'unknown'}</code>:{' '}
                      {item.reason}
                    </li>
                  ))}
                </ul>
              ) : null}
            </div>
          </div>
        ) : null}

        {uploadSuccess ? (
          <div className="kb-banner is-success" role="status">
            <span className="kb-banner-content">{uploadSuccess}</span>
            <button
              type="button"
              className="kb-banner-close"
              aria-label="Dismiss upload notice"
              onClick={onClearUploadFeedback}
            >
              <CloseIcon size={14} />
            </button>
          </div>
        ) : null}

        {uploadError ? (
          <div className="kb-banner is-error" role="alert">
            <span className="kb-banner-content">{uploadError}</span>
            <button
              type="button"
              className="kb-banner-close"
              aria-label="Dismiss upload error"
              onClick={onClearUploadFeedback}
            >
              <CloseIcon size={14} />
            </button>
          </div>
        ) : null}

        {deleteError ? (
          <div className="kb-banner is-error" role="alert">
            <span className="kb-banner-content">{deleteError}</span>
            <button
              type="button"
              className="kb-banner-close"
              aria-label="Dismiss delete error"
              onClick={onClearDeleteError}
            >
              <CloseIcon size={14} />
            </button>
          </div>
        ) : null}

        {loadError ? (
          <div className="kb-banner is-error" role="alert">
            <span className="kb-banner-content">{loadError}</span>
            <button
              type="button"
              className="kb-banner-action"
              onClick={onRetryLoad}
            >
              Retry
            </button>
          </div>
        ) : null}

        <div className="kb-toolbar">
          <div className="kb-breadcrumb" aria-label="Breadcrumb">
            <span>Home</span>
            <ChevronRightIcon size={13} />
            <span className="kb-breadcrumb-current">Knowledge Base</span>
          </div>

          <div className="kb-toolbar-actions">
            <button
              type="button"
              className="kb-view-toggle"
              aria-label="Toggle grid view"
              title="Grid view"
            >
              <GridIcon size={16} />
            </button>
            <button
              type="button"
              className="kb-add-btn"
              disabled={uploading}
              onClick={() => fileInputRef.current?.click()}
            >
              <PlusIcon size={14} />
              <span>{uploading ? 'Uploading...' : 'Upload PDF'}</span>
            </button>
          </div>
        </div>

        <form className="kb-search-form" onSubmit={handleSearchSubmit}>
          <div className="kb-search-wrap">
            <span className="kb-search-icon">
              <SearchIcon size={15} />
            </span>
            <input
              type="search"
              className="kb-search-input"
              placeholder="Search across indexed documents..."
              aria-label="Search across indexed documents"
              value={query}
              onChange={(event) => {
                setQuery(event.target.value)
                if (searchError) clearSearchError()
              }}
            />
            {query || showSearchResults ? (
              <button
                type="button"
                className="kb-search-clear-btn"
                aria-label="Clear search"
                title="Clear search"
                onClick={clearSearch}
              >
                <CloseIcon size={14} />
              </button>
            ) : null}
          </div>
          <button
            type="submit"
            className="kb-search-submit-btn"
            disabled={searching}
          >
            {searching ? 'Searching...' : 'Search'}
          </button>
        </form>

        {searchError ? (
          <div className="kb-banner is-error" role="alert">
            <span className="kb-banner-content">{searchError}</span>
            <button
              type="button"
              className="kb-banner-close"
              aria-label="Dismiss search error"
              onClick={clearSearchError}
            >
              <CloseIcon size={14} />
            </button>
          </div>
        ) : null}

        {showSearchResults ? (
          <SearchResults
            submittedQuery={submittedQuery}
            retrievalMethod={retrievalMethod}
            results={results}
            searching={searching}
            onClear={clearSearch}
          />
        ) : (
          <DocumentLibrary
            documents={documents}
            loading={loading}
            loadError={loadError}
            deletingId={deletingId}
            onRequestDelete={(doc) => {
              onClearDeleteError()
              setPendingDelete(doc)
            }}
            onPreviewDocument={onPreviewDocument}
          />
        )}
      </div>

      <ConfirmDeleteModal
        document={pendingDelete}
        deleting={pendingDelete !== null && deletingId === pendingDelete.id}
        onCancel={() => setPendingDelete(null)}
        onConfirm={handleConfirmDelete}
      />
    </section>
  )
}

export default KnowledgeBasePanel
