import { ApiError, requestJson } from './client.js'

export async function fetchRetrievalLabStatus({ signal } = {}) {
  const data = await requestJson('/retrieval-lab/status', {
    method: 'GET',
    signal,
  })

  if (
    !data ||
    typeof data !== 'object' ||
    !data.live ||
    !data.benchmark ||
    !data.reranker
  ) {
    throw new ApiError(
      'Unexpected response format from /retrieval-lab/status.',
      500,
    )
  }

  return data
}

export async function compareRetrieval(
  { query, corpus = 'live', topK = 5, candidateK = 20, rerankerBatchSize = 8 },
  { signal } = {},
) {
  const data = await requestJson('/retrieval-lab/compare', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      query,
      corpus,
      top_k: topK,
      candidate_k: candidateK,
      reranker_batch_size: rerankerBatchSize,
    }),
    signal,
  })

  if (
    !data ||
    typeof data !== 'object' ||
    !data.methods ||
    typeof data.methods !== 'object' ||
    !data.timings_ms ||
    !data.candidate_pool
  ) {
    throw new ApiError(
      'Unexpected response format from /retrieval-lab/compare.',
      500,
    )
  }

  return data
}

export async function fetchBenchmarkSummary({ signal } = {}) {
  const data = await requestJson('/retrieval-lab/benchmarks', {
    method: 'GET',
    signal,
  })

  if (
    !data ||
    typeof data !== 'object' ||
    !data.methods ||
    !Array.isArray(data.questions)
  ) {
    throw new ApiError(
      'Unexpected response format from /retrieval-lab/benchmarks.',
      500,
    )
  }

  return data
}

export async function fetchBenchmarkQuestion(questionId, { signal } = {}) {
  const data = await requestJson(
    `/retrieval-lab/benchmarks/${encodeURIComponent(questionId)}`,
    {
      method: 'GET',
      signal,
    },
  )

  if (!data || typeof data !== 'object' || !data.methods) {
    throw new ApiError(
      'Unexpected response format from /retrieval-lab/benchmarks/{question_id}.',
      500,
    )
  }

  return data
}
