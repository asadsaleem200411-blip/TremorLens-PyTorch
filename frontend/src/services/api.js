const API_BASE_URL = (
  import.meta.env.VITE_API_URL || 'http://127.0.0.1:8000/api/v1'
).replace(/\/+$/, '')

async function apiRequest(endpoint, options = {}) {
  const controller = new AbortController()
  const timeoutId = setTimeout(() => controller.abort(), 15000)

  try {
    const response = await fetch(`${API_BASE_URL}${endpoint}`, {
      ...options,
      signal: controller.signal,
      headers: {
        Accept: 'application/json',
        ...options.headers,
      },
    })

    const data = await response.json().catch(() => null)

    if (!response.ok) {
      const detail =
        data?.detail || data?.message || `Request failed (${response.status})`

      throw new Error(
        typeof detail === 'string' ? detail : JSON.stringify(detail),
      )
    }

    return data
  } catch (error) {
    if (error.name === 'AbortError') {
      throw new Error('Request timed out. Please check the API connection.', { cause: error })
    }

    throw error
  } finally {
    clearTimeout(timeoutId)
  }
}

export const api = {
  health: () => apiRequest('/health'),

  readiness: () => apiRequest('/ready'),

  predict: (input) =>
    apiRequest('/predict', {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
      },
      body: JSON.stringify(input),
    }),

  cacheStats: () => apiRequest('/cache/stats'),
}

export { API_BASE_URL }

