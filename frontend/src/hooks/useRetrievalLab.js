import { useCallback, useEffect, useRef, useState } from 'react'
import {
  compareRetrieval,
  fetchBenchmarkQuestion,
  fetchBenchmarkSummary,
  fetchRetrievalLabStatus,
} from '../api/retrievalLab.js'

export function useRetrievalLab() {
  // Status
  const [status, setStatus] = useState(null)
  const [statusLoading, setStatusLoading] = useState(false)
  const [statusError, setStatusError] = useState(null)
  const statusAbortRef = useRef(null)

  // Live Comparison
  const [query, setQuery] = useState('')
  const [corpus, setCorpus] = useState('live')
  const [topK, setTopK] = useState(5)
  const [candidateK, setCandidateK] = useState(20)
  const [comparisonResult, setComparisonResult] = useState(null)
  const [comparing, setComparing] = useState(false)
  const [compareError, setCompareError] = useState(null)
  const compareAbortRef = useRef(null)

  // Benchmark Reports
  const [benchmarkSummary, setBenchmarkSummary] = useState(null)
  const [benchmarkLoading, setBenchmarkLoading] = useState(false)
  const [benchmarkError, setBenchmarkError] = useState(null)
  const benchmarkAbortRef = useRef(null)

  const [selectedQuestionId, setSelectedQuestionId] = useState(null)
  const [questionDetail, setQuestionDetail] = useState(null)
  const [questionLoading, setQuestionLoading] = useState(false)
  const [questionError, setQuestionError] = useState(null)
  const questionAbortRef = useRef(null)
  const questionCacheRef = useRef(new Map())

  const refreshStatus = useCallback(async () => {
    if (statusAbortRef.current) {
      statusAbortRef.current.abort()
    }
    const controller = new AbortController()
    statusAbortRef.current = controller

    setStatusLoading(true)
    setStatusError(null)
    try {
      const data = await fetchRetrievalLabStatus({ signal: controller.signal })
      if (statusAbortRef.current !== controller) return null
      setStatus(data)
      return data
    } catch (error) {
      if (error?.name === 'AbortError' || statusAbortRef.current !== controller) {
        return null
      }
      setStatusError(error?.message || 'Unable to load Retrieval Lab status.')
      return null
    } finally {
      if (statusAbortRef.current === controller) {
        statusAbortRef.current = null
        setStatusLoading(false)
      }
    }
  }, [])

  useEffect(() => {
    refreshStatus()
    return () => {
      statusAbortRef.current?.abort()
      compareAbortRef.current?.abort()
      benchmarkAbortRef.current?.abort()
      questionAbortRef.current?.abort()
    }
  }, [refreshStatus])

  const runComparison = useCallback(
    async (overrides = {}) => {
      const effectiveQuery = (overrides.query ?? query).trim()
      const effectiveCorpus = overrides.corpus ?? corpus
      const effectiveTopK = Number(overrides.topK ?? topK)
      const effectiveCandidateK = Number(overrides.candidateK ?? candidateK)

      if (!effectiveQuery) {
        setCompareError('Please enter a query to compare retrieval methods.')
        return false
      }
      if (!Number.isInteger(effectiveTopK) || effectiveTopK < 1 || effectiveTopK > 20) {
        setCompareError('top_k must be an integer between 1 and 20.')
        return false
      }
      if (
        !Number.isInteger(effectiveCandidateK) ||
        effectiveCandidateK < 1 ||
        effectiveCandidateK > 100
      ) {
        setCompareError('candidate_k must be an integer between 1 and 100.')
        return false
      }
      if (effectiveCandidateK < effectiveTopK) {
        setCompareError('candidate_k must be greater than or equal to top_k.')
        return false
      }

      if (compareAbortRef.current) {
        compareAbortRef.current.abort()
      }
      const controller = new AbortController()
      compareAbortRef.current = controller

      setComparing(true)
      setCompareError(null)

      try {
        const data = await compareRetrieval(
          {
            query: effectiveQuery,
            corpus: effectiveCorpus,
            topK: effectiveTopK,
            candidateK: effectiveCandidateK,
          },
          { signal: controller.signal },
        )
        if (compareAbortRef.current !== controller) return false
        setComparisonResult(data)
        if (effectiveCorpus === 'benchmark') {
          refreshStatus()
        }
        return true
      } catch (error) {
        if (error?.name === 'AbortError' || compareAbortRef.current !== controller) {
          return false
        }
        setCompareError(error?.message || 'Retrieval comparison failed.')
        return false
      } finally {
        if (compareAbortRef.current === controller) {
          compareAbortRef.current = null
          setComparing(false)
        }
      }
    },
    [query, corpus, topK, candidateK, refreshStatus],
  )

  const clearComparison = useCallback(() => {
    if (compareAbortRef.current) {
      compareAbortRef.current.abort()
      compareAbortRef.current = null
    }
    setComparisonResult(null)
    setCompareError(null)
    setComparing(false)
  }, [])

  const clearCompareError = useCallback(() => {
    setCompareError(null)
  }, [])

  const selectBenchmarkQuestion = useCallback(async (questionId) => {
    if (!questionId) return false
    setSelectedQuestionId(questionId)
    setQuestionError(null)

    const cached = questionCacheRef.current.get(questionId)
    if (cached) {
      if (questionAbortRef.current) {
        questionAbortRef.current.abort()
        questionAbortRef.current = null
      }
      setQuestionDetail(cached)
      setQuestionLoading(false)
      return true
    }

    if (questionAbortRef.current) {
      questionAbortRef.current.abort()
    }
    const controller = new AbortController()
    questionAbortRef.current = controller
    setQuestionLoading(true)

    try {
      const data = await fetchBenchmarkQuestion(questionId, {
        signal: controller.signal,
      })
      if (questionAbortRef.current !== controller) return false
      questionCacheRef.current.set(questionId, data)
      setQuestionDetail(data)
      return true
    } catch (error) {
      if (error?.name === 'AbortError' || questionAbortRef.current !== controller) {
        return false
      }
      setQuestionDetail(null)
      setQuestionError(error?.message || 'Unable to load benchmark question details.')
      return false
    } finally {
      if (questionAbortRef.current === controller) {
        questionAbortRef.current = null
        setQuestionLoading(false)
      }
    }
  }, [])

  const loadBenchmarkSummary = useCallback(
    async ({ force = false } = {}) => {
      if (benchmarkSummary && !force) {
        return benchmarkSummary
      }
      if (benchmarkAbortRef.current) {
        benchmarkAbortRef.current.abort()
      }
      const controller = new AbortController()
      benchmarkAbortRef.current = controller

      setBenchmarkLoading(true)
      setBenchmarkError(null)
      if (force) {
        questionCacheRef.current.clear()
      }

      try {
        const data = await fetchBenchmarkSummary({ signal: controller.signal })
        if (benchmarkAbortRef.current !== controller) return null
        setBenchmarkSummary(data)
        const nextId =
          selectedQuestionId &&
          data.questions.some((q) => q.question_id === selectedQuestionId)
            ? selectedQuestionId
            : data.questions[0]?.question_id || null
        if (nextId) {
          selectBenchmarkQuestion(nextId)
        }
        return data
      } catch (error) {
        if (
          error?.name === 'AbortError' ||
          benchmarkAbortRef.current !== controller
        ) {
          return null
        }
        setBenchmarkError(
          error?.message || 'Unable to load precomputed benchmark reports.',
        )
        return null
      } finally {
        if (benchmarkAbortRef.current === controller) {
          benchmarkAbortRef.current = null
          setBenchmarkLoading(false)
        }
      }
    },
    [benchmarkSummary, selectedQuestionId, selectBenchmarkQuestion],
  )

  return {
    status,
    statusLoading,
    statusError,
    refreshStatus,

    query,
    setQuery,
    corpus,
    setCorpus,
    topK,
    setTopK,
    candidateK,
    setCandidateK,
    comparisonResult,
    comparing,
    compareError,
    runComparison,
    clearComparison,
    clearCompareError,

    benchmarkSummary,
    benchmarkLoading,
    benchmarkError,
    loadBenchmarkSummary,
    selectedQuestionId,
    questionDetail,
    questionLoading,
    questionError,
    selectBenchmarkQuestion,
  }
}
