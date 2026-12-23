import { useState } from 'react'
import Sidebar from './components/Sidebar.jsx'
import KnowledgeBasePanel from './components/KnowledgeBasePanel.jsx'
import AssistantPanel from './components/AssistantPanel.jsx'
import { MenuIcon } from './components/Icons.jsx'
import { useDocuments } from './hooks/useDocuments.js'
import { useAssistant } from './hooks/useAssistant.js'

function App() {
  const [sidebarOpen, setSidebarOpen] = useState(false)
  const [mobilePanel, setMobilePanel] = useState('documents')
  const {
    documents,
    loading,
    loadError,
    refreshDocuments,
    startupStatus,
    startupError,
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

  return (
    <div className="workspace-shell">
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
            aria-selected={mobilePanel === 'documents'}
            className={`mobile-tab-btn${mobilePanel === 'documents' ? ' is-active' : ''}`}
            onClick={() => setMobilePanel('documents')}
          >
            Knowledge Base
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={mobilePanel === 'assistant'}
            className={`mobile-tab-btn${mobilePanel === 'assistant' ? ' is-active' : ''}`}
            onClick={() => setMobilePanel('assistant')}
          >
            Assistant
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
      />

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
        hiddenOnMobile={mobilePanel !== 'documents'}
      />

      <AssistantPanel
        messages={messages}
        loading={assistantLoading}
        error={assistantError}
        onAsk={ask}
        onNewConversation={newConversation}
        onClearError={clearAssistantError}
        hiddenOnMobile={mobilePanel !== 'assistant'}
      />
    </div>
  )
}

export default App
