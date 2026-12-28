import {
  CloseIcon,
  CompareIcon,
  DocumentIcon,
  FlaskIcon,
  HomeIcon,
  LogoMark,
  SettingsIcon,
  SparkleIcon,
} from './Icons.jsx'
import { SYSTEM_TAGS } from '../utils/placeholderData.js'
import '../styles/sidebar.css'

const NAV_ITEMS = [
  { id: 'home', label: 'Home', icon: HomeIcon },
  { id: 'documents', label: 'My Documents', icon: DocumentIcon },
  { id: 'compare', label: 'Research Paper Comparison', icon: CompareIcon },
  { id: 'lab', label: 'Retrieval Lab', icon: FlaskIcon },
  { id: 'assistant', label: 'Research Assistant', icon: SparkleIcon },
]

function Sidebar({
  isOpen,
  onClose,
  startupStatus,
  startupError,
  activeView = 'documents',
  onSelectView,
}) {
  const hasSkipped =
    startupStatus &&
    (startupStatus.skippedDocuments > 0 ||
      startupStatus.corruptDocuments.length > 0)

  let restorationLabel = 'Checking status...'
  let restorationDotClass = 'is-muted'
  if (startupStatus) {
    restorationLabel = `${startupStatus.restoredDocuments} restored · ${startupStatus.skippedDocuments} skipped`
    restorationDotClass = hasSkipped ? 'is-warning' : 'is-ok'
  } else if (startupError) {
    restorationLabel = 'Status unavailable'
    restorationDotClass = 'is-error'
  }

  return (
    <aside
      className={`sidebar${isOpen ? ' is-open' : ''}`}
      aria-label="Primary navigation"
    >
      <div className="sidebar-top">
        <div className="sidebar-brand">
          <span className="sidebar-logo">
            <LogoMark size={18} />
          </span>
          <div className="sidebar-brand-text">
            <span className="sidebar-title">
              Research Intelligence Assistant
            </span>
          </div>
        </div>
        <button
          type="button"
          className="sidebar-close-btn"
          aria-label="Close navigation"
          onClick={onClose}
        >
          <CloseIcon size={17} />
        </button>
      </div>

      <div className="sidebar-body panel-scroll">
        <div className="sidebar-section">
          <p className="sidebar-section-label">Workspace</p>
          <nav className="sidebar-nav">
            {NAV_ITEMS.map((item) => {
              const Icon = item.icon
              const isActive = activeView === item.id
              return (
                <button
                  key={item.id}
                  type="button"
                  className={`sidebar-nav-item${isActive ? ' is-active' : ''}`}
                  aria-current={isActive ? 'page' : undefined}
                  onClick={() => {
                    if (typeof onSelectView === 'function') {
                      onSelectView(item.id)
                    }
                    onClose?.()
                  }}
                >
                  <span className="sidebar-nav-icon">
                    <Icon size={17} />
                  </span>
                  <span>{item.label}</span>
                </button>
              )
            })}
          </nav>
        </div>

        <div className="sidebar-section">
          <p className="sidebar-section-label">System</p>
          <ul className="sidebar-tag-list">
            {SYSTEM_TAGS.map((tag) => (
              <li key={tag.id} className="sidebar-tag-item">
                <span className="sidebar-tag-dot" aria-hidden="true" />
                <span>{tag.label}</span>
              </li>
            ))}
            <li
              className="sidebar-tag-item"
              title={startupError || 'Backend startup restoration status'}
            >
              <span
                className={`sidebar-tag-dot ${restorationDotClass}`}
                aria-hidden="true"
              />
              <span>{restorationLabel}</span>
            </li>
          </ul>
        </div>
      </div>

      <div className="sidebar-footer">
        <button
          type="button"
          className={`sidebar-nav-item${activeView === 'settings' ? ' is-active' : ''}`}
          aria-current={activeView === 'settings' ? 'page' : undefined}
          onClick={() => {
            if (typeof onSelectView === 'function') {
              onSelectView('settings')
            }
            onClose?.()
          }}
        >
          <span className="sidebar-nav-icon">
            <SettingsIcon size={17} />
          </span>
          <span>Settings</span>
        </button>
      </div>
    </aside>
  )
}

export default Sidebar
