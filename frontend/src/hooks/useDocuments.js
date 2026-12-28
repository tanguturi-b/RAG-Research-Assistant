import { useCallback, useEffect, useRef, useState } from 'react'
import {
  deleteDocument,
  fetchDocuments,
  fetchStartupStatus,
  uploadPdf,
} from '../api/documents.js'

export function useDocuments() {
  const [documents, setDocuments] = useState([])
  const [totalDocuments, setTotalDocuments] = useState(0)
  const [loading, setLoading] = useState(true)
  const [loadError, setLoadError] = useState(null)

  const [startupStatus, setStartupStatus] = useState(null)
  const [startupError, setStartupError] = useState(null)

  const [uploading, setUploading] = useState(false)
  const [uploadProgress, setUploadProgress] = useState(0)
  const [uploadPhase, setUploadPhase] = useState('idle')
  const [uploadError, setUploadError] = useState(null)
  const [uploadSuccess, setUploadSuccess] = useState(null)

  const [deletingId, setDeletingId] = useState(null)
  const [deleteError, setDeleteError] = useState(null)

  // Ephemeral browser-memory PDF preview URLs for files uploaded in this session.
  const [previewUrls, setPreviewUrls] = useState({})
  const previewUrlsRef = useRef({})

  const refreshDocuments = useCallback(async ({ signal, silent = false } = {}) => {
    if (!silent) {
      setLoading(true)
      setLoadError(null)
    }

    try {
      const result = await fetchDocuments({ signal })
      setDocuments(result.documents)
      setTotalDocuments(result.totalDocuments)
      setLoadError(null)
      return true
    } catch (error) {
      if (error?.name === 'AbortError') {
        return false
      }
      if (!silent) {
        setLoadError(error.message || 'Failed to load documents.')
      }
      return false
    } finally {
      if (!silent && !signal?.aborted) {
        setLoading(false)
      }
    }
  }, [])

  const loadStartupStatus = useCallback(async ({ signal } = {}) => {
    try {
      const status = await fetchStartupStatus({ signal })
      setStartupStatus(status)
      setStartupError(null)
    } catch (error) {
      if (error?.name === 'AbortError') {
        return
      }
      setStartupStatus(null)
      setStartupError(error.message || 'Startup status unavailable.')
    }
  }, [])

  useEffect(() => {
    const controller = new AbortController()
    refreshDocuments({ signal: controller.signal })
    loadStartupStatus({ signal: controller.signal })
    return () => controller.abort()
  }, [refreshDocuments, loadStartupStatus])

  useEffect(() => {
    return () => {
      Object.values(previewUrlsRef.current).forEach((url) => {
        if (url && typeof URL !== 'undefined' && typeof URL.revokeObjectURL === 'function') {
          URL.revokeObjectURL(url)
        }
      })
      previewUrlsRef.current = {}
    }
  }, [])

  const registerPreviewFile = useCallback((documentId, file) => {
    if (
      !documentId ||
      !file ||
      typeof URL === 'undefined' ||
      typeof URL.createObjectURL !== 'function'
    ) {
      return
    }
    const previousUrl = previewUrlsRef.current[documentId]
    if (previousUrl) {
      URL.revokeObjectURL(previousUrl)
    }
    const nextUrl = URL.createObjectURL(file)
    previewUrlsRef.current[documentId] = nextUrl
    setPreviewUrls((prev) => ({ ...prev, [documentId]: nextUrl }))
  }, [])

  const revokePreviewFile = useCallback((documentId) => {
    const existingUrl = previewUrlsRef.current[documentId]
    if (!existingUrl) return
    if (typeof URL !== 'undefined' && typeof URL.revokeObjectURL === 'function') {
      URL.revokeObjectURL(existingUrl)
    }
    delete previewUrlsRef.current[documentId]
    setPreviewUrls((prev) => {
      const next = { ...prev }
      delete next[documentId]
      return next
    })
  }, [])

  const clearUploadFeedback = useCallback(() => {
    setUploadError(null)
    setUploadSuccess(null)
  }, [])

  const clearDeleteError = useCallback(() => {
    setDeleteError(null)
  }, [])

  const handleUpload = useCallback(
    async (file) => {
      if (!file || uploading) return

      setUploadError(null)
      setUploadSuccess(null)

      if (!file.name || !file.name.toLowerCase().endsWith('.pdf')) {
        setUploadError('Please select a PDF file (.pdf).')
        return
      }

      if (file.size === 0) {
        setUploadError('The selected PDF file is empty.')
        return
      }

      setUploading(true)
      setUploadProgress(0)
      setUploadPhase('uploading')

      try {
        const result = await uploadPdf(file, {
          onProgress: ({ phase, percent }) => {
            setUploadPhase(phase)
            setUploadProgress(percent)
          },
        })

        if (result?.duplicate) {
          setUploadSuccess(
            result.message ||
              `Identical PDF already exists in your Knowledge Base as "${result.filename}". No duplicate copy was created.`,
          )
        } else {
          if (result?.document_id) {
            registerPreviewFile(result.document_id, file)
          }
          setUploadSuccess(
            `Uploaded "${result.filename}" (${result.total_pages} pages, ${result.total_chunks} chunks indexed).`,
          )
        }
        await refreshDocuments({ silent: true })
        setLoadError(null)
        return result
      } catch (error) {
        setUploadError(error.message || 'PDF upload failed.')
        // Backend registers failed PDFs in SQLite; refresh when server responded.
        if (error?.status >= 400) {
          await refreshDocuments({ silent: true })
        }
        return null
      } finally {
        setUploading(false)
        setUploadProgress(0)
        setUploadPhase('idle')
      }
    },
    [uploading, refreshDocuments, registerPreviewFile],
  )

  const handleDelete = useCallback(
    async (documentId) => {
      if (!documentId || deletingId) return false

      setDeleteError(null)
      setDeletingId(documentId)

      try {
        await deleteDocument(documentId)
        revokePreviewFile(documentId)
        await refreshDocuments({ silent: true })
        setLoadError(null)
        return true
      } catch (error) {
        setDeleteError(error.message || 'Failed to delete document.')
        return false
      } finally {
        setDeletingId(null)
      }
    },
    [deletingId, refreshDocuments, revokePreviewFile],
  )

  return {
    documents,
    totalDocuments,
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
  }
}
