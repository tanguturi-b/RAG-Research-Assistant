import { API_BASE, ApiError, extractErrorMessage, requestJson } from './client.js'
import { mapDocument } from '../utils/documentFormatters.js'

export async function fetchDocuments({ signal } = {}) {
  const data = await requestJson('/documents', {
    method: 'GET',
    signal,
  })

  if (!data || !Array.isArray(data.documents)) {
    throw new ApiError('Unexpected response format from /documents.', 500)
  }

  return {
    totalDocuments:
      typeof data.total_documents === 'number'
        ? data.total_documents
        : data.documents.length,
    documents: data.documents.map(mapDocument),
  }
}

export function uploadPdf(file, { onProgress } = {}) {
  return new Promise((resolve, reject) => {
    const formData = new FormData()
    formData.append('file', file)

    const xhr = new XMLHttpRequest()
    xhr.open('POST', `${API_BASE}/upload-pdf`)

    xhr.upload.addEventListener('progress', (event) => {
      if (event.lengthComputable && typeof onProgress === 'function') {
        const percent = Math.min(
          100,
          Math.max(0, Math.round((event.loaded / event.total) * 100)),
        )
        onProgress({ phase: 'uploading', percent })
      }
    })

    xhr.upload.addEventListener('load', () => {
      if (typeof onProgress === 'function') {
        onProgress({ phase: 'processing', percent: 100 })
      }
    })

    xhr.addEventListener('load', () => {
      let data = null
      try {
        data = xhr.responseText ? JSON.parse(xhr.responseText) : null
      } catch {
        data = xhr.responseText || null
      }

      if (xhr.status >= 200 && xhr.status < 300) {
        resolve(data)
        return
      }

      reject(
        new ApiError(
          extractErrorMessage(data, `Upload failed with status ${xhr.status}.`),
          xhr.status,
        ),
      )
    })

    xhr.addEventListener('error', () => {
      reject(
        new ApiError(
          'Unable to upload PDF. Ensure the FastAPI backend is running on port 8000.',
          0,
        ),
      )
    })

    xhr.addEventListener('abort', () => {
      reject(new ApiError('Upload was cancelled.', 0))
    })

    xhr.send(formData)
  })
}

export async function deleteDocument(documentId) {
  return requestJson(`/documents/${encodeURIComponent(documentId)}`, {
    method: 'DELETE',
  })
}

export async function fetchStartupStatus({ signal } = {}) {
  const data = await requestJson('/startup-status', {
    method: 'GET',
    signal,
  })

  if (!data || typeof data !== 'object') {
    throw new ApiError('Unexpected response format from /startup-status.', 500)
  }

  return {
    restoredDocuments:
      typeof data.restored_documents === 'number' ? data.restored_documents : 0,
    skippedDocuments:
      typeof data.skipped_documents === 'number' ? data.skipped_documents : 0,
    corruptDocuments: Array.isArray(data.corrupt_documents)
      ? data.corrupt_documents
      : [],
  }
}
