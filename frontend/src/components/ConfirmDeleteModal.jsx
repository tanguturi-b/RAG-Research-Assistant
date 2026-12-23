import { useEffect } from 'react'

function ConfirmDeleteModal({ document, deleting, onCancel, onConfirm }) {
  useEffect(() => {
    if (!document) return undefined

    function handleKeyDown(event) {
      if (event.key === 'Escape' && !deleting) {
        onCancel()
      }
    }

    window.addEventListener('keydown', handleKeyDown)
    return () => window.removeEventListener('keydown', handleKeyDown)
  }, [document, deleting, onCancel])

  if (!document) return null

  return (
    <div
      className="modal-backdrop"
      role="presentation"
      onClick={() => {
        if (!deleting) onCancel()
      }}
    >
      <div
        className="modal-card"
        role="dialog"
        aria-modal="true"
        aria-labelledby="confirm-delete-title"
        onClick={(event) => event.stopPropagation()}
      >
        <h3 id="confirm-delete-title" className="modal-title">
          Delete document?
        </h3>
        <p className="modal-body">
          This will permanently remove{' '}
          <span className="modal-filename">{document.filename}</span> along with
          its indexed chunks and embeddings.
        </p>
        <div className="modal-actions">
          <button
            type="button"
            className="modal-btn is-secondary"
            onClick={onCancel}
            disabled={deleting}
          >
            Cancel
          </button>
          <button
            type="button"
            className="modal-btn is-danger"
            onClick={onConfirm}
            disabled={deleting}
          >
            {deleting ? 'Deleting...' : 'Delete'}
          </button>
        </div>
      </div>
    </div>
  )
}

export default ConfirmDeleteModal
