import { ApiError, requestJson } from './client.js'

export async function askQuestion(question, { topK = 5, signal } = {}) {
  const data = await requestJson('/answer', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      question,
      top_k: topK,
    }),
    signal,
  })

  if (!data || typeof data.answer !== 'string' || !Array.isArray(data.citations)) {
    throw new ApiError('Unexpected response format from /answer.', 500)
  }

  return {
    answer: data.answer,
    citations: data.citations,
  }
}
