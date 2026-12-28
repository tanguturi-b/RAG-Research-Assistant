import { useCallback, useEffect, useRef, useState } from 'react'
import {
  compareResearchPapers,
  fetchPaperComparisonConfig,
} from '../api/paperComparison.js'

const DEFAULT_MIN_PAPERS = 2
const DEFAULT_MAX_PAPERS = 5

export function usePaperComparison({ documents = [] } = {}) {
  const [minPapers, setMinPapers] = useState(DEFAULT_MIN_PAPERS)
  const [maxPapers, setMaxPapers] = useState(DEFAULT_MAX_PAPERS)
  const [ollamaModel, setOllamaModel] = useState(null)
  const [configError, setConfigError] = useState(null)

  const [selectedIds, setSelectedIds] = useState([])
  const [researchObjective, setResearchObjective] = useState('')
  const [selectionError, setSelectionError] = useState(null)

  const [comparing, setComparing] = useState(false)
  const [compareError, setCompareError] = useState(null)
  const [result, setResult] = useState(null)

  const abortRef = useRef(null)

  const loadConfig = useCallback(async ({ signal } = {}) => {
    setConfigError(null)
    try {
      const cfg = await fetchPaperComparisonConfig({ signal })
      setMinPapers(cfg.minPapers)
      setMaxPapers(cfg.maxPapers)
      setOllamaModel(cfg.ollamaModel)
      return cfg
    } catch (error) {
      if (error?.name === 'AbortError') return null
      setConfigError(error?.message || 'Unable to load comparison limits.')
      return null
    }
  }, [])

  useEffect(() => {
    const controller = new AbortController()
    loadConfig({ signal: controller.signal })
    return () => controller.abort()
  }, [loadConfig])

  // Remove deleted documents automatically from selection.
  useEffect(() => {
    if (!Array.isArray(documents)) return
    const existingIds = new Set(documents.map((doc) => doc.id))
    setSelectedIds((prev) => {
      const filtered = prev.filter((id) => existingIds.has(id))
      return filtered.length === prev.length ? prev : filtered
    })
  }, [documents])

  useEffect(() => {
    return () => {
      abortRef.current?.abort()
    }
  }, [])

  const findSelectedContentDuplicate = useCallback(
    (candidateDoc) => {
      if (!candidateDoc || !candidateDoc.contentHash) return null
      const docMap = new Map(documents.map((d) => [d.id, d]))
      for (let i = 0; i < selectedIds.length; i += 1) {
        const existingId = selectedIds[i]
        if (existingId === candidateDoc.id) continue
        const existingDoc = docMap.get(existingId)
        if (
          existingDoc?.contentHash &&
          existingDoc.contentHash === candidateDoc.contentHash
        ) {
          return { doc: existingDoc, label: `P${i + 1}` }
        }
      }
      return null
    },
    [documents, selectedIds],
  )

  const togglePaper = useCallback(
    (doc) => {
      if (!doc || !doc.id) return
      setSelectionError(null)

      if (doc.rawStatus !== 'completed') {
        setSelectionError(
          `"${doc.filename}" is not ready for comparison (status: ${doc.status}).`,
        )
        return
      }

      if (selectedIds.includes(doc.id)) {
        setSelectedIds((prev) => prev.filter((id) => id !== doc.id))
        return
      }

      const duplicateMatch = findSelectedContentDuplicate(doc)
      if (duplicateMatch) {
        setSelectionError(
          `"${doc.filename}" has identical PDF content to ${duplicateMatch.label} ("${duplicateMatch.doc.filename}") and cannot be selected twice.`,
        )
        return
      }

      if (selectedIds.length >= maxPapers) {
        setSelectionError(
          `You can select at most ${maxPapers} papers per comparison session.`,
        )
        return
      }

      setSelectedIds((prev) => (prev.includes(doc.id) ? prev : [...prev, doc.id]))
    },
    [findSelectedContentDuplicate, maxPapers, selectedIds],
  )

  const addPaperId = useCallback(
    (docId, { contentHash = null, filename = null } = {}) => {
      if (!docId) return false
      setSelectionError(null)
      if (selectedIds.includes(docId)) {
        setSelectionError('That paper is already selected.')
        return false
      }
      const docMap = new Map(documents.map((d) => [d.id, d]))
      const candidateHash =
        contentHash || docMap.get(docId)?.contentHash || null
      if (candidateHash) {
        for (let i = 0; i < selectedIds.length; i += 1) {
          const existing = docMap.get(selectedIds[i])
          if (existing?.contentHash && existing.contentHash === candidateHash) {
            setSelectionError(
              `"${filename || docMap.get(docId)?.filename || 'Uploaded PDF'}" has identical PDF content to P${i + 1} ("${existing.filename}") and is already selected.`,
            )
            return false
          }
        }
      }
      if (selectedIds.length >= maxPapers) {
        setSelectionError(
          `Paper is in your Knowledge Base, but the selection limit (${maxPapers}) is reached.`,
        )
        return false
      }
      setSelectedIds((prev) => (prev.includes(docId) ? prev : [...prev, docId]))
      return true
    },
    [documents, maxPapers, selectedIds],
  )

  const removePaper = useCallback((docId) => {
    setSelectionError(null)
    setSelectedIds((prev) => prev.filter((id) => id !== docId))
  }, [])

  const clearSelection = useCallback(() => {
    setSelectionError(null)
    setSelectedIds([])
  }, [])

  const cancelComparison = useCallback(() => {
    abortRef.current?.abort()
    abortRef.current = null
    setComparing(false)
  }, [])

  const runComparison = useCallback(async () => {
    setSelectionError(null)
    setCompareError(null)

    if (selectedIds.length < minPapers) {
      setCompareError(
        `Select at least ${minPapers} indexed papers before comparing.`,
      )
      return null
    }
    if (selectedIds.length > maxPapers) {
      setCompareError(
        `You can compare at most ${maxPapers} papers per session.`,
      )
      return null
    }

    abortRef.current?.abort()
    const controller = new AbortController()
    abortRef.current = controller

    setComparing(true)
    try {
      const data = await compareResearchPapers(
        { documentIds: selectedIds, researchObjective },
        { signal: controller.signal },
      )
      setResult(data)
      return data
    } catch (error) {
      if (error?.name === 'AbortError') return null
      setCompareError(error?.message || 'Unable to generate paper comparison.')
      return null
    } finally {
      if (abortRef.current === controller) {
        abortRef.current = null
      }
      if (!controller.signal.aborted) {
        setComparing(false)
      }
    }
  }, [selectedIds, minPapers, maxPapers, researchObjective])

  return {
    minPapers,
    maxPapers,
    ollamaModel,
    configError,
    selectedIds,
    researchObjective,
    setResearchObjective,
    selectionError,
    setSelectionError,
    comparing,
    compareError,
    setCompareError,
    result,
    setResult,
    togglePaper,
    addPaperId,
    findSelectedContentDuplicate,
    removePaper,
    clearSelection,
    runComparison,
    cancelComparison,
  }
}
