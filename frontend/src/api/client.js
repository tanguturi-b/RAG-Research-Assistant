export const API_BASE = '/api'

export class ApiError extends Error {
  constructor(message, status = 0) {
    super(message)
    this.name = 'ApiError'
    this.status = status
  }
}

export function extractErrorMessage(data, fallback) {
  if (!data) return fallback
  if (typeof data === 'string' && data.trim()) return data.trim()

  if (typeof data === 'object') {
    const detail = data.detail
    if (typeof detail === 'string' && detail.trim()) {
      return detail.trim()
    }
    if (Array.isArray(detail) && detail.length > 0) {
      const first = detail[0]
      if (typeof first === 'string' && first.trim()) return first.trim()
      if (first && typeof first.msg === 'string' && first.msg.trim()) {
        return first.msg.trim()
      }
    }
    if (typeof data.message === 'string' && data.message.trim()) {
      return data.message.trim()
    }
  }

  return fallback
}

export async function requestJson(path, options = {}) {
  const url = `${API_BASE}${path}`
  let response

  try {
    response = await fetch(url, options)
  } catch (error) {
    if (error?.name === 'AbortError') {
      throw error
    }
    throw new ApiError(
      'Unable to reach the backend server. Ensure FastAPI is running on port 8000.',
      0,
    )
  }

  const contentType = response.headers.get('content-type') || ''
  let data = null

  if (contentType.includes('application/json')) {
    try {
      data = await response.json()
    } catch {
      data = null
    }
  } else {
    try {
      const text = await response.text()
      data = text || null
    } catch {
      data = null
    }
  }

  if (!response.ok) {
    throw new ApiError(
      extractErrorMessage(data, `Request failed with status ${response.status}.`),
      response.status,
    )
  }

  return data
}
