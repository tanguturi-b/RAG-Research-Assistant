import { ApiError, requestJson } from './client.js'

export async function fetchPaperComparisonConfig({ signal } = {}) {
  const data = await requestJson('/paper-comparison/config', {
    method: 'GET',
    signal,
  })

  if (!data || typeof data !== 'object') {
    throw new ApiError(
      'Unexpected response format from /paper-comparison/config.',
      500,
    )
  }

  return {
    minPapers: typeof data.min_papers === 'number' ? data.min_papers : 2,
    maxPapers: typeof data.max_papers === 'number' ? data.max_papers : 5,
    ollamaModel: typeof data.ollama_model === 'string' ? data.ollama_model : null,
    maxUploadMb: typeof data.max_upload_mb === 'number' ? data.max_upload_mb : 15,
  }
}

export async function compareResearchPapers(
  { documentIds, researchObjective = '' },
  { signal } = {},
) {
  const payload = {
    document_ids: documentIds,
  }
  const trimmed =
    typeof researchObjective === 'string' ? researchObjective.trim() : ''
  if (trimmed) {
    payload.research_objective = trimmed
  }

  const data = await requestJson('/paper-comparison/compare', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
    signal,
  })

  if (
    !data ||
    typeof data !== 'object' ||
    !Array.isArray(data.papers) ||
    !Array.isArray(data.comparison_table) ||
    !data.synthesis
  ) {
    throw new ApiError(
      'Unexpected response format from /paper-comparison/compare.',
      500,
    )
  }

  return data
}
