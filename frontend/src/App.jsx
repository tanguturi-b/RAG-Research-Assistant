import { useCallback, useEffect, useState } from 'react'
import Sidebar from './components/Sidebar.jsx'
import KnowledgeBasePanel from './components/KnowledgeBasePanel.jsx'
import AssistantPanel from './components/AssistantPanel.jsx'
import RetrievalLabPanel from './components/RetrievalLabPanel.jsx'
import PaperComparisonPanel from './components/PaperComparisonPanel.jsx'
import HomeView from './components/HomeView.jsx'
import SettingsView from './components/SettingsView.jsx'
import DocumentPreviewModal from './components/DocumentPreviewModal.jsx'
import { MenuIcon } from './components/Icons.jsx'
import { useDocuments } from './hooks/useDocuments.js'
import { useAssistant } from './hooks/useAssistant.js'
import { fetchRetrievalLabStatus } from './api/retrievalLab.js'

function App() {
  const [sidebarOpen, setSidebarOpen] = useState(false)
  const [activeView, setActiveView] = useState('documents')
  const [mobilePanel, setMobilePanel] = useState('documents')
  const [previewDoc, setPreviewDoc] = useState(null)
  const [previewPage, setPreviewPage] = useState(null)

  const handleOpenPreview = useCallback((doc, page = null) => {
    setPreviewDoc(doc)
    setPreviewPage(typeof page === 'number' && page > 0 ? page : null)
  }, [])

  const [labStatus, setLabStatus] = useState(null)
  const [labStatusLoading, setLabStatusLoading] = useState(false)
  const [labStatusError, setLabStatusError] = useState(null)

  const {
    documents,
    loading,
    loadError,
    refreshDocuments,
    startupStatus,
    startupError,
    loadStartupStatus,
    setStartupStatus,
    setStartupError,
    previewUrls,
    uploading,
    uploadProgress,
    uploadPhase,
    uploadError,
    uploadSuccess,
    handleUpload,
    clearUploadFeedback,
    deletingId,
    deleteError,
    handleDelete,
    clearDeleteError,
  } = useDocuments()
  const {
    messages,
    loading: assistantLoading,
    error: assistantError,
    ask,
    newConversation,
    clearError: clearAssistantError,
  } = useAssistant({ topK: 5 })

  const refreshLabStatus = useCallback(async ({ signal } = {}) => {
    setLabStatusLoading(true)
    setLabStatusError(null)
    try {
      const data = await fetchRetrievalLabStatus({ signal })
      setLabStatus(data)
      return data
    } catch (error) {
      if (error?.name === 'AbortError') return null
      setLabStatusError(error?.message || 'Unable to load stack status.')
      return null
    } finally {
      if (!signal?.aborted) {
        setLabStatusLoading(false)
      }
    }
  }, [])

  useEffect(() => {
    const controller = new AbortController()
    refreshLabStatus({ signal: controller.signal })
    return () => controller.abort()
  }, [refreshLabStatus])

  const handleRefreshHome = useCallback(async () => {
    await Promise.allSettled([
      refreshDocuments(),
      loadStartupStatus(),
      refreshLabStatus(),
    ])
  }, [refreshDocuments, loadStartupStatus, refreshLabStatus])

  const handleSyncStatuses = useCallback(
    ({ startup, lab }) => {
      if (startup !== undefined) {
        setStartupStatus(startup)
        setStartupError(null)
      }
      if (lab !== undefined) {
        setLabStatus(lab)
        setLabStatusError(null)
      }
    },
    [setStartupStatus, setStartupError],
  )

  function handleSelectView(view) {
    setActiveView(view)
    if (view === 'documents') {
      setMobilePanel('documents')
    } else if (view === 'assistant') {
      setMobilePanel('assistant')
    } else {
      setMobilePanel(view)
    }
    if (view === 'home') {
      refreshLabStatus()
    }
  }

  const shellClass = `workspace-shell is-${activeView}-view`
  const showKbOnMobile = activeView === 'documents' && mobilePanel === 'documents'
  const showAssistantOnMobile =
    activeView === 'assistant' ||
    (activeView === 'documents' && mobilePanel === 'assistant')

  return (
    <div className={shellClass}>
      <div className="mobile-topbar">
        <div className="mobile-topbar-left">
          <button
            type="button"
            className="mobile-menu-btn"
            aria-label="Open navigation"
            onClick={() => setSidebarOpen(true)}
          >
            <MenuIcon size={18} />
          </button>
          <span className="mobile-brand">Research Intelligence Assistant</span>
        </div>

        <div className="mobile-tab-switch" role="tablist" aria-label="Workspace panels">
          <button
            type="button"
            role="tab"
            aria-selected={activeView === 'home'}
            className={`mobile-tab-btn${activeView === 'home' ? ' is-active' : ''}`}
            onClick={() => handleSelectView('home')}
          >
            Home
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={activeView === 'documents' && mobilePanel === 'documents'}
            className={`mobile-tab-btn${activeView === 'documents' && mobilePanel === 'documents' ? ' is-active' : ''}`}
            onClick={() => {
              setActiveView('documents')
              setMobilePanel('documents')
            }}
          >
            Docs
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={
              activeView === 'assistant' ||
              (activeView === 'documents' && mobilePanel === 'assistant')
            }
            className={`mobile-tab-btn${
              activeView === 'assistant' ||
              (activeView === 'documents' && mobilePanel === 'assistant')
                ? ' is-active'
                : ''
            }`}
            onClick={() => handleSelectView('assistant')}
          >
            Chat
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={activeView === 'compare'}
            className={`mobile-tab-btn${activeView === 'compare' ? ' is-active' : ''}`}
            onClick={() => handleSelectView('compare')}
          >
            Compare
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={activeView === 'lab'}
            className={`mobile-tab-btn${activeView === 'lab' ? ' is-active' : ''}`}
            onClick={() => handleSelectView('lab')}
          >
            Lab
          </button>
        </div>
      </div>

      <div
        className={`sidebar-backdrop${sidebarOpen ? ' is-open' : ''}`}
        aria-hidden="true"
        onClick={() => setSidebarOpen(false)}
      />

      <Sidebar
        isOpen={sidebarOpen}
        onClose={() => setSidebarOpen(false)}
        startupStatus={startupStatus}
        startupError={startupError}
        activeView={activeView}
        onSelectView={handleSelectView}
      />

      {activeView === 'home' ? (
        <HomeView
          documents={documents}
          loading={loading}
          loadError={loadError}
          startupStatus={startupStatus}
          startupError={startupError}
          labStatus={labStatus}
          labStatusLoading={labStatusLoading}
          labStatusError={labStatusError}
          onRefreshAll={handleRefreshHome}
          onNavigate={handleSelectView}
          onPreviewDocument={handleOpenPreview}
        />
      ) : null}

      <KnowledgeBasePanel
        documents={documents}
        loading={loading}
        loadError={loadError}
        onRetryLoad={() => refreshDocuments()}
        startupStatus={startupStatus}
        uploading={uploading}
        uploadProgress={uploadProgress}
        uploadPhase={uploadPhase}
        uploadError={uploadError}
        uploadSuccess={uploadSuccess}
        onUpload={handleUpload}
        onClearUploadFeedback={clearUploadFeedback}
        deletingId={deletingId}
        deleteError={deleteError}
        onDelete={handleDelete}
        onClearDeleteError={clearDeleteError}
        onPreviewDocument={handleOpenPreview}
        hiddenOnMobile={!showKbOnMobile}
      />

      <AssistantPanel
        messages={messages}
        loading={assistantLoading}
        error={assistantError}
        onAsk={ask}
        onNewConversation={newConversation}
        onClearError={clearAssistantError}
        hiddenOnMobile={!showAssistantOnMobile}
      />

      {activeView === 'compare' ? (
        <PaperComparisonPanel
          documents={documents}
          uploading={uploading}
          uploadProgress={uploadProgress}
          uploadPhase={uploadPhase}
          uploadError={uploadError}
          onUpload={handleUpload}
          onPreviewDocument={handleOpenPreview}
        />
      ) : null}

      {activeView === 'lab' ? (
        <RetrievalLabPanel hiddenOnMobile={activeView !== 'lab'} />
      ) : null}

      {activeView === 'settings' ? (
        <SettingsView
          startupStatus={startupStatus}
          startupError={startupError}
          labStatus={labStatus}
          labStatusError={labStatusError}
          onSyncStatuses={handleSyncStatuses}
        />
      ) : null}

      <DocumentPreviewModal
        doc={previewDoc}
        previewUrl={previewDoc ? previewUrls[previewDoc.id] || null : null}
        initialPage={previewPage}
        onClose={() => {
          setPreviewDoc(null)
          setPreviewPage(null)
        }}
      />
    </div>
  )
}

export default App
