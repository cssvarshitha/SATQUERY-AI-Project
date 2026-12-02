import { authToken } from './auth.jsx'

const BASE = import.meta.env.VITE_API_BASE || ''

/* Attach the session token when there is one. The API accepts anonymous
   calls by default (so curl demos and /docs keep working) but records the
   caller when a token is present, and can be switched to hard-require it
   with SATQUERY_REQUIRE_AUTH. */
function authHeaders(extra = {}) {
  const t = authToken()
  return t ? { ...extra, Authorization: `Bearer ${t}` } : { ...extra }
}

async function jget(path) {
  const r = await fetch(`${BASE}${path}`, { headers: authHeaders() })
  if (!r.ok) throw new Error(`${r.status} ${r.statusText} on ${path}`)
  return r.json()
}

async function jpost(path, body) {
  const r = await fetch(`${BASE}${path}`, {
    method: 'POST',
    headers: authHeaders({ 'Content-Type': 'application/json' }),
    body: JSON.stringify(body),
  })
  if (!r.ok) {
    let detail = `${r.status} ${r.statusText}`
    try {
      const j = await r.json()
      if (j.detail) detail = j.detail
    } catch {
      /* body was not JSON */
    }
    throw new Error(detail)
  }
  return r.json()
}

export const api = {
  health: () => jget('/api/health'),
  catalog: () => jget('/api/catalog'),
  registry: () => jget('/api/registry'),
  model: () => jget('/api/model'),
  samples: () => jget('/api/samples'),
  scenes: () => jget('/api/scenes'),
  locate: (q) => jget(`/api/locate?q=${encodeURIComponent(q)}`),
  parse: (query) => jpost('/api/parse', { query }),
  query: (body) => jpost('/api/query', body),
  saveReport: (body) => jpost('/api/report', body),

  async upload(file) {
    const fd = new FormData()
    fd.append('file', file)
    const r = await fetch(`${BASE}/api/scenes/upload`, {
      method: 'POST',
      body: fd,
      headers: authHeaders(),
    })
    if (!r.ok) {
      let detail = `${r.status} ${r.statusText}`
      try {
        const j = await r.json()
        if (j.detail) detail = j.detail
      } catch {
        /* body was not JSON */
      }
      throw new Error(detail)
    }
    return r.json()
  },

  /**
   * Upload several images in one request.
   *
   * Nothing here throws for a file that turned out not to be satellite
   * imagery: that is a verdict, not a transport failure, and the caller needs
   * it alongside the files that did pass so it can show which is which. Only a
   * request that failed outright raises.
   */
  async uploadMany(files) {
    const fd = new FormData()
    for (const f of files) fd.append('files', f)
    const r = await fetch(`${BASE}/api/scenes/upload-multiple`, {
      method: 'POST',
      body: fd,
      headers: authHeaders(),
    })
    if (!r.ok) {
      let detail = `${r.status} ${r.statusText}`
      try {
        const j = await r.json()
        if (j.detail) detail = j.detail
      } catch {
        /* body was not JSON */
      }
      throw new Error(detail)
    }
    return r.json()
  },
}

/**
 * Download the formatted PDF report for a finished analysis.
 *
 * The whole result object is posted back rather than just its id. The report
 * then describes the result the user is actually looking at: re-running the
 * analysis server-side could legitimately return something different (a newer
 * acquisition, a different cloud state), and a PDF that disagrees with the
 * screen it was printed from would be worse than no PDF at all.
 */
export async function downloadReportPdf(result) {
  const r = await fetch(`${BASE}/api/report/pdf`, {
    method: 'POST',
    headers: authHeaders({ 'Content-Type': 'application/json' }),
    body: JSON.stringify(result),
  })
  if (!r.ok) {
    let detail = `${r.status} ${r.statusText}`
    try {
      const j = await r.json()
      if (j.detail) detail = j.detail
    } catch {
      /* body was not JSON */
    }
    throw new Error(detail)
  }

  const blob = await r.blob()
  const name =
    r.headers.get('X-Report-Filename') || `SatQuery_AI_report_${result.request_id}.pdf`
  const url = URL.createObjectURL(blob)
  const a = document.createElement('a')
  a.href = url
  a.download = name
  document.body.appendChild(a)
  a.click()
  document.body.removeChild(a)
  setTimeout(() => URL.revokeObjectURL(url), 2000)
  return name
}

/**
 * Stream a query, calling `onEvent` for each pipeline stage.
 *
 * Falls back to the non-streaming endpoint if SSE is unavailable, so the demo
 * still works behind a proxy that buffers responses.
 */
export async function streamQuery(body, onEvent, signal) {
  let response
  try {
    response = await fetch(`${BASE}/api/query/stream`, {
      method: 'POST',
      headers: authHeaders({
        'Content-Type': 'application/json',
        Accept: 'text/event-stream',
      }),
      body: JSON.stringify(body),
      signal,
    })
  } catch (err) {
    if (err.name === 'AbortError') throw err
    onEvent({ event: 'notice', message: 'Streaming unavailable — using the direct endpoint.' })
    return { result: await api.query(body) }
  }

  if (!response.ok || !response.body) {
    onEvent({ event: 'notice', message: 'Streaming unavailable — using the direct endpoint.' })
    return { result: await api.query(body) }
  }

  const reader = response.body.getReader()
  const decoder = new TextDecoder()
  let buffer = ''
  let result = null

  for (;;) {
    const { done, value } = await reader.read()
    if (done) break
    buffer += decoder.decode(value, { stream: true })
    const parts = buffer.split('\n\n')
    buffer = parts.pop() ?? ''
    for (const part of parts) {
      const line = part.split('\n').find((l) => l.startsWith('data: '))
      if (!line) continue
      let msg
      try {
        msg = JSON.parse(line.slice(6))
      } catch {
        continue
      }
      if (msg.event === 'result') result = msg.result
      onEvent(msg)
    }
  }
  return { result }
}
