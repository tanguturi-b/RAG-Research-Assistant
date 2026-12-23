import { ApiError, requestJson } from './client.js'

export async function searchDocuments(question, { topK = 5, signal } = {}) {
  const data = await requestJson('/search', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      question,
      top_k: topK,
    }),
    signal,
  })

  if (!data || !Array.isArray(data.results)) {
    throw new ApiError('Unexpected response format from /search.', 500)
  }

  return {
    question: typeof data.question === 'string' ? data.question : question,
    retrievalMethod:
      typeof data.retrieval_method === 'string'
        ? data.retrieval_method
        : 'hybrid',
    results: data.results,
  }
}
