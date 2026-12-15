const RAW_API_BASE_URL = (import.meta.env.VITE_API_BASE_URL || '').trim().replace(/\/+$/, '')

export const API_STATUS = {
  NOT_CONNECTED: 'not_connected',
  CHECKING: 'checking',
  CONNECTED: 'connected',
  MODEL_NOT_LOADED: 'model_not_loaded',
  UNAVAILABLE: 'unavailable',
}

export function isBackendConfigured() {
  return RAW_API_BASE_URL.length > 0
}

function readFileAsBase64(file, signal) {
  return new Promise((resolve, reject) => {
    if (signal?.aborted) {
      reject(new DOMException('Aborted', 'AbortError'))
      return
    }

    const reader = new FileReader()

    const onAbort = () => {
      reader.abort()
      reject(new DOMException('Aborted', 'AbortError'))
    }

    signal?.addEventListener('abort', onAbort, { once: true })

    reader.onload = () => {
      signal?.removeEventListener('abort', onAbort)
      const result = typeof reader.result === 'string' ? reader.result : ''
      const base64 = result.includes(',') ? result.split(',')[1] : result
      if (!base64) {
        reject(new Error('Could not encode selected image file.'))
        return
      }
      resolve(base64)
    }

    reader.onerror = () => {
      signal?.removeEventListener('abort', onAbort)
      reject(new Error('Failed to read image file for upload.'))
    }

    reader.readAsDataURL(file)
  })
}

/**
 * Checks backend availability only when VITE_API_BASE_URL is explicitly configured.
 * Reports honestly whether the API is reachable and whether model weights are loaded.
 */
export async function checkBackendHealth({ signal } = {}) {
  if (!isBackendConfigured()) {
    return {
      status: API_STATUS.NOT_CONNECTED,
      configured: false,
      detail: 'No backend API endpoint is configured.',
      trainingSummary: null,
    }
  }

  try {
    const response = await fetch(`${RAW_API_BASE_URL}/health`, {
      method: 'GET',
      headers: { Accept: 'application/json' },
      signal,
    })

    if (!response.ok) {
      return {
        status: API_STATUS.UNAVAILABLE,
        configured: true,
        detail: `Health check returned HTTP ${response.status}.`,
        backbone: null,
        trainingSummary: null,
      }
    }

    const payload = await response.json()
    if (!payload?.connected) {
      return {
        status: API_STATUS.UNAVAILABLE,
        configured: true,
        detail: 'Backend responded, but did not report connected status.',
        backbone: null,
        trainingSummary: null,
      }
    }

    if (payload?.modelLoaded === false) {
      return {
        status: API_STATUS.MODEL_NOT_LOADED,
        configured: true,
        detail: 'Backend API is reachable, but no trained model checkpoint is loaded.',
        backbone: null,
        trainingSummary: null,
      }
    }

    return {
      status: API_STATUS.CONNECTED,
      configured: true,
      detail: 'Backend API and multimodal model are ready.',
      backbone: typeof payload?.backbone === 'string' ? payload.backbone : null,
      trainingSummary: payload?.trainingSummary || null,
    }
  } catch (err) {
    if (err?.name === 'AbortError') {
      throw err
    }
    return {
      status: API_STATUS.UNAVAILABLE,
      configured: true,
      detail: 'Could not reach the configured backend API.',
      backbone: null,
      trainingSummary: null,
    }
  }
}

/**
 * Sends a validated image + non-identifying study metadata to the multimodal backend.
 */
export async function analyzeImageRequest(file, metadata, { signal } = {}) {
  if (!isBackendConfigured()) {
    throw new Error('Backend API is not connected. Analysis is unavailable.')
  }

  const imageBase64 = await readFileAsBase64(file, signal)
  const sanitizedAge =
    metadata?.age === '' || metadata?.age === null || metadata?.age === undefined
      ? null
      : Number(metadata.age)

  const response = await fetch(`${RAW_API_BASE_URL}/analyze`, {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
      Accept: 'application/json',
    },
    body: JSON.stringify({
      imageBase64,
      filename: file.name,
      metadata: {
        age: Number.isFinite(sanitizedAge) ? sanitizedAge : null,
        sex: metadata?.sex || 'Unknown',
        viewPosition: metadata?.viewPosition || 'Unknown',
        projection:
          metadata?.viewPosition === 'Lateral'
            ? 'Unknown'
            : metadata?.projection || 'Unknown',
      },
    }),
    signal,
  })

  if (!response.ok) {
    let serverMessage = ''
    try {
      const errBody = await response.json()
      serverMessage = errBody?.detail || errBody?.message || ''
    } catch {
      // Ignore non-JSON error bodies
    }
    throw new Error(
      serverMessage || `Analysis request failed (HTTP ${response.status}).`,
    )
  }

  const data = await response.json()
  const rawScores = Array.isArray(data?.scores) ? data.scores : []
  const scores = rawScores
    .filter(
      (item) =>
        item &&
        typeof item.label === 'string' &&
        typeof item.score === 'number' &&
        Number.isFinite(item.score),
    )
    .map((item) => ({
      label: item.label,
      score: Math.min(1, Math.max(0, item.score)),
    }))

  if (scores.length === 0) {
    throw new Error('Backend response did not include valid model scores.')
  }

  const explanation =
    data?.explanation && typeof data.explanation.imageUrl === 'string'
      ? {
          imageUrl: data.explanation.imageUrl,
          targetLabel:
            typeof data.explanation.targetLabel === 'string'
              ? data.explanation.targetLabel
              : null,
          note:
            typeof data.explanation.note === 'string'
              ? data.explanation.note
              : 'Qualitative visualization returned by backend.',
        }
      : null

  return {
    scores,
    explanation,
    modelId: typeof data?.modelId === 'string' ? data.modelId : null,
    modalitiesUsed: Array.isArray(data?.modalitiesUsed)
      ? data.modalitiesUsed
      : ['image', 'tabular_metadata'],
  }
}

export const SAMPLE_PREVIEW_DATA = {
  isIllustrativeSample: true,
  scores: [
    { label: 'Pleural Effusion (sample label)', score: 0.42 },
    { label: 'Cardiomegaly (sample label)', score: 0.28 },
    { label: 'Consolidation (sample label)', score: 0.19 },
    { label: 'Atelectasis (sample label)', score: 0.14 },
    { label: 'Pneumothorax (sample label)', score: 0.05 },
  ],
}
