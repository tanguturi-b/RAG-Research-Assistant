import { useCallback, useEffect, useRef, useState } from 'react'
import { searchDocuments } from '../api/search.js'

export function useSearch({ topK = 5 } = {}) {
  const [query, setQuery] = useState('')
  const [submittedQuery, setSubmittedQuery] = useState('')
  const [results, setResults] = useState([])
  const [retrievalMethod, setRetrievalMethod] = useState('hybrid')
  const [searching, setSearching] = useState(false)
  const [searchError, setSearchError] = useState(null)
  const [hasSearched, setHasSearched] = useState(false)

  const abortRef = useRef(null)

  const cancelInFlight = useCallback(() => {
    if (abortRef.current) {
      abortRef.current.abort()
      abortRef.current = null
    }
  }, [])

  useEffect(() => cancelInFlight, [cancelInFlight])

  const submitSearch = useCallback(
    async (rawQuery) => {
      const value = (rawQuery ?? query).trim()
      if (!value) {
        setSearchError('Please enter a search question.')
        return false
      }

      cancelInFlight()
      const controller = new AbortController()
      abortRef.current = controller

      setSearching(true)
      setSearchError(null)
      setSubmittedQuery(value)

      try {
        const data = await searchDocuments(value, {
          topK,
          signal: controller.signal,
        })

        if (abortRef.current !== controller) {
          return false
        }

        setResults(data.results)
        setRetrievalMethod(data.retrievalMethod)
        setHasSearched(true)
        return true
      } catch (error) {
        if (error?.name === 'AbortError' || abortRef.current !== controller) {
          return false
        }
        setSearchError(error.message || 'Search failed.')
        return false
      } finally {
        if (abortRef.current === controller) {
          abortRef.current = null
          setSearching(false)
        }
      }
    },
    [query, topK, cancelInFlight],
  )

  const clearSearch = useCallback(() => {
    cancelInFlight()
    setQuery('')
    setSubmittedQuery('')
    setResults([])
    setRetrievalMethod('hybrid')
    setSearching(false)
    setSearchError(null)
    setHasSearched(false)
  }, [cancelInFlight])

  const clearSearchError = useCallback(() => {
    setSearchError(null)
  }, [])

  return {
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
  }
}
