const STATUS_LABELS = {
  completed: 'Indexed',
  processing: 'Processing',
  failed: 'Failed',
}

export function mapDocumentStatus(status) {
  if (typeof status !== 'string') return 'Failed'
  const normalized = status.toLowerCase()
  return STATUS_LABELS[normalized] || status
}

export function formatUploadedAt(isoString) {
  if (!isoString || typeof isoString !== 'string') {
    return '—'
  }

  const date = new Date(isoString)
  if (Number.isNaN(date.getTime())) {
    return '—'
  }

  const now = new Date()
  const startOfToday = new Date(now.getFullYear(), now.getMonth(), now.getDate())
  const startOfTarget = new Date(
    date.getFullYear(),
    date.getMonth(),
    date.getDate(),
  )
  const diffDays = Math.round(
    (startOfToday.getTime() - startOfTarget.getTime()) / (1000 * 60 * 60 * 24),
  )

  if (diffDays === 0) return 'Today'
  if (diffDays === 1) return 'Yesterday'

  const sameYear = date.getFullYear() === now.getFullYear()
  return date.toLocaleDateString(undefined, {
    month: 'short',
    day: 'numeric',
    ...(sameYear ? {} : { year: 'numeric' }),
  })
}

export function mapDocument(raw) {
  const rawStatus =
    typeof raw.status === 'string' ? raw.status.toLowerCase() : 'failed'
  const contentHash =
    typeof raw.content_hash === 'string' && raw.content_hash.trim()
      ? raw.content_hash.trim().toLowerCase()
      : null

  return {
    id: raw.document_id,
    filename: raw.filename,
    pages: typeof raw.total_pages === 'number' ? raw.total_pages : 0,
    chunks: typeof raw.total_chunks === 'number' ? raw.total_chunks : 0,
    status: mapDocumentStatus(rawStatus),
    rawStatus,
    added: formatUploadedAt(raw.uploaded_at),
    uploadedAt: raw.uploaded_at || null,
    errorMessage: raw.error_message || null,
    contentHash,
  }
}

export function annotateDocuments(documents = []) {
  const nameCounts = new Map()
  const hashCounts = new Map()

  for (const doc of documents) {
    const nameKey = String(doc.filename || '').trim().toLowerCase()
    if (nameKey) {
      nameCounts.set(nameKey, (nameCounts.get(nameKey) || 0) + 1)
    }
    if (doc.contentHash) {
      hashCounts.set(doc.contentHash, (hashCounts.get(doc.contentHash) || 0) + 1)
    }
  }

  return documents.map((doc) => {
    const nameKey = String(doc.filename || '').trim().toLowerCase()
    const hasSameFilename = (nameCounts.get(nameKey) || 0) > 1
    const duplicateContentCount = doc.contentHash
      ? hashCounts.get(doc.contentHash) || 1
      : 1
    const isContentDuplicate = duplicateContentCount > 1
    const shortHash = doc.contentHash ? doc.contentHash.slice(0, 8) : null
    const shortId = String(doc.id || '').slice(0, 8)
    const needsDiscriminator = hasSameFilename || isContentDuplicate
    const displayDiscriminator = needsDiscriminator
      ? shortHash
        ? `SHA ${shortHash} · ID ${shortId}`
        : `ID ${shortId}`
      : null

    return {
      ...doc,
      hasSameFilename,
      duplicateContentCount,
      isContentDuplicate,
      isSameNameDifferentContent: hasSameFilename && !isContentDuplicate,
      shortHash,
      shortId,
      displayDiscriminator,
    }
  })
}
