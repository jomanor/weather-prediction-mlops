import { afterEach, describe, expect, it, vi } from 'vitest'
import { z } from 'zod'

import {
  ApiError,
  COLD_START_MESSAGE,
  REQUEST_TIMEOUT_MS,
  apiGet,
  apiGetWithDataAge,
  apiSend,
  parseDataAgeSeconds,
} from '@/api/client'
import {
  WARM_SNAPSHOT_PREFIX,
  clearWarmSnapshots,
  readWarmSnapshot,
  writeWarmSnapshot,
} from '@/api/cache'

/**
 * Transport contract for the freshness signal: `apiGet` keeps behaving exactly
 * as before (payload only) while `apiGetWithDataAge` additionally surfaces
 * `X-Data-Age-Seconds`, and never fails when the header is missing or junk.
 */

const schema = z.object({ count: z.number() })
const BODY = { count: 3 }

function jsonResponse(
  body: unknown = BODY,
  init: { status?: number; headers?: Record<string, string> } = {},
) {
  return new Response(JSON.stringify(body), {
    status: init.status ?? 200,
    headers: { 'Content-Type': 'application/json', ...init.headers },
  })
}

function stubFetch(response: Response) {
  const fetchMock = vi.fn(async () => response)
  vi.stubGlobal('fetch', fetchMock)
  return fetchMock
}

afterEach(() => {
  vi.unstubAllGlobals()
  vi.useRealTimers()
  localStorage.clear()
})

describe('apiGet (versioned /api/v1 contract)', () => {
  it('returns the parsed payload only, attaches a timeout AbortSignal, and defaults to /api/v1', async () => {
    const fetchMock = stubFetch(jsonResponse(BODY, { headers: { 'X-Data-Age-Seconds': '90' } }))
    await expect(apiGet('/weather/current', schema)).resolves.toEqual(BODY)
    expect(fetchMock).toHaveBeenCalledWith('/api/v1/weather/current', {
      signal: expect.any(AbortSignal),
      headers: { Accept: 'application/json' },
    })
  })

  it('replaces raw gateway 502/503/504 HTML errors with calm cold-start Spanish copy and marks them transient', async () => {
    for (const status of [502, 503, 504]) {
      vi.unstubAllGlobals()
      stubFetch(
        new Response('<html><body>Bad Gateway</body></html>', {
          status,
          headers: { 'Content-Type': 'text/html' },
        }),
      )
      let caught: unknown
      try {
        await apiGet('/weather/current', schema)
      } catch (err) {
        caught = err
      }
      expect(caught).toBeInstanceOf(ApiError)
      const apiErr = caught as ApiError
      expect(apiErr.status).toBe(status)
      expect(apiErr.isTransient).toBe(true)
      expect(apiErr.message).toBe(COLD_START_MESSAGE)
    }
  })

  it('aborts stalled requests at 28_000 ms and throws a transient 504 cold-start ApiError', async () => {
    expect(REQUEST_TIMEOUT_MS).toBe(28_000)
    vi.useFakeTimers()
    const fetchMock = vi.fn(
      (_url: string, init?: RequestInit) =>
        new Promise<Response>((_resolve, reject) => {
          init?.signal?.addEventListener('abort', () => {
            reject(new DOMException('Aborted', 'AbortError'))
          })
        }),
    )
    vi.stubGlobal('fetch', fetchMock)

    const promise = apiGet('/weather/current', schema)
    const expectation = expect(promise).rejects.toMatchObject({
      name: 'ApiError',
      status: 504,
      code: 'timeout',
      isTransient: true,
      message: COLD_START_MESSAGE,
    })
    await vi.advanceTimersByTimeAsync(REQUEST_TIMEOUT_MS)
    await expectation
  })

  it('rethrows caller-initiated AbortError without wrapping it as a timeout', async () => {
    const caller = new AbortController()
    const fetchMock = vi.fn(
      (_url: string, init?: RequestInit) =>
        new Promise<Response>((_resolve, reject) => {
          init?.signal?.addEventListener('abort', () => {
            reject(new DOMException('Caller aborted', 'AbortError'))
          })
        }),
    )
    vi.stubGlobal('fetch', fetchMock)

    const promise = apiGet('/weather/current', schema, { signal: caller.signal })
    caller.abort()
    await expect(promise).rejects.toMatchObject({ name: 'AbortError' })
  })

  it('distinguishes transient errors (0, 408, 502-504) from non-transient 4xx and schema errors', () => {
    for (const status of [0, 408, 502, 503, 504]) {
      expect(new ApiError('transient', status).isTransient, `status ${status}`).toBe(true)
    }
    for (const status of [400, 401, 403, 404, 422, 500]) {
      expect(new ApiError('non-transient', status).isTransient, `status ${status}`).toBe(false)
    }
    expect(new ApiError('bad schema', 0, null, { code: 'schema_mismatch' }).isTransient).toBe(false)
    expect(new ApiError('bad json', 0, null, { code: 'invalid_json' }).isTransient).toBe(false)
  })

  it('parses the frozen backend error envelope with code and requestId', async () => {
    stubFetch(
      jsonResponse(
        {
          error: {
            code: 'city_not_found',
            message: 'Estación desconocida: Atlantis',
            request_id: 'req-abc-123',
            fields: [{ loc: ['path', 'city'], msg: 'not found', type: 'value_error' }],
          },
        },
        { status: 404, headers: { 'X-Request-Id': 'req-abc-123' } },
      ),
    )
    let caught: unknown
    try {
      await apiGet('/weather/current/Atlantis', schema)
    } catch (err) {
      caught = err
    }
    expect(caught).toBeInstanceOf(ApiError)
    const apiErr = caught as ApiError
    expect(apiErr.status).toBe(404)
    expect(apiErr.isNotFound).toBe(true)
    expect(apiErr.message).toBe('Estación desconocida: Atlantis')
    expect(apiErr.code).toBe('city_not_found')
    expect(apiErr.requestId).toBe('req-abc-123')
    expect(apiErr.detail).toMatchObject({ code: 'city_not_found', request_id: 'req-abc-123' })
  })

  it('falls back to legacy { detail } error bodies and header X-Request-Id', async () => {
    stubFetch(
      jsonResponse({ detail: 'boom' }, { status: 500, headers: { 'X-Request-Id': 'req-legacy' } }),
    )
    await expect(apiGet('/weather/current', schema)).rejects.toMatchObject({
      name: 'ApiError',
      status: 500,
      message: 'boom',
      requestId: 'req-legacy',
      code: undefined,
    })
  })

  it('wraps non-JSON 200 proxy responses as a typed ApiError instead of SyntaxError', async () => {
    stubFetch(
      new Response('<html><body>Bad Gateway</body></html>', {
        status: 200,
        headers: { 'Content-Type': 'text/html', 'X-Request-Id': 'req-html' },
      }),
    )
    await expect(apiGet('/weather/current', schema)).rejects.toMatchObject({
      name: 'ApiError',
      status: 200,
      code: 'invalid_json',
      requestId: 'req-html',
    })
  })

  it('still returns null for a 404 when allowNotFound is set', async () => {
    stubFetch(
      jsonResponse(
        { error: { code: 'not_found', message: 'nope', request_id: 'req-404' } },
        { status: 404 },
      ),
    )
    await expect(apiGet('/weather/stats/x', schema, { allowNotFound: true })).resolves.toBeNull()
  })
})

describe('apiSend error envelope', () => {
  it('attaches code and requestId on non-ok write responses', async () => {
    stubFetch(
      jsonResponse(
        {
          error: {
            code: 'validation_error',
            message: 'Request validation failed',
            request_id: 'req-write-422',
          },
        },
        { status: 422 },
      ),
    )
    await expect(apiSend('POST', '/cities', schema, { body: {} })).rejects.toMatchObject({
      name: 'ApiError',
      status: 422,
      code: 'validation_error',
      requestId: 'req-write-422',
      message: 'Request validation failed',
    })
  })
})

describe('parseDataAgeSeconds', () => {
  it('accepts non-negative integers, with optional padding', () => {
    expect(parseDataAgeSeconds('0')).toBe(0)
    expect(parseDataAgeSeconds('120')).toBe(120)
    expect(parseDataAgeSeconds(' 42 ')).toBe(42)
  })

  it('rejects absent, negative, fractional and non-numeric values', () => {
    expect(parseDataAgeSeconds(null)).toBeNull()
    expect(parseDataAgeSeconds(undefined)).toBeNull()
    expect(parseDataAgeSeconds('')).toBeNull()
    expect(parseDataAgeSeconds('   ')).toBeNull()
    expect(parseDataAgeSeconds('-5')).toBeNull()
    expect(parseDataAgeSeconds('1.5')).toBeNull()
    expect(parseDataAgeSeconds('12s')).toBeNull()
    expect(parseDataAgeSeconds('abc')).toBeNull()
  })
})

describe('apiGetWithDataAge', () => {
  it('returns the payload and the server-reported age', async () => {
    stubFetch(jsonResponse(BODY, { headers: { 'X-Data-Age-Seconds': '1500' } }))
    await expect(apiGetWithDataAge('/weather/current', schema)).resolves.toEqual({
      data: BODY,
      dataAgeSeconds: 1500,
    })
  })

  it('reports null age when the header is absent (old backend, proxy)', async () => {
    stubFetch(jsonResponse(BODY))
    await expect(apiGetWithDataAge('/weather/current', schema)).resolves.toEqual({
      data: BODY,
      dataAgeSeconds: null,
    })
  })

  it('reports null age for junk values instead of throwing', async () => {
    for (const value of ['abc', '-5', '1.5', '']) {
      vi.unstubAllGlobals()
      stubFetch(jsonResponse(BODY, { headers: { 'X-Data-Age-Seconds': value } }))
      await expect(apiGetWithDataAge('/weather/current', schema)).resolves.toEqual({
        data: BODY,
        dataAgeSeconds: null,
      })
    }
  })

  it('keeps the 404 allowNotFound behaviour and has no age', async () => {
    stubFetch(jsonResponse({ detail: 'nope' }, { status: 404 }))
    await expect(
      apiGetWithDataAge('/weather/stats/x', schema, { allowNotFound: true }),
    ).resolves.toEqual({ data: null, dataAgeSeconds: null })
  })
})

describe('localStorage warm snapshot cache', () => {
  it('persists, validates, expires, and safely clears warm snapshots', () => {
    writeWarmSnapshot('cities', BODY, schema)
    const hit = readWarmSnapshot('cities', schema)
    expect(hit?.data).toEqual(BODY)
    expect(typeof hit?.updatedAt).toBe('number')

    /* Expired snapshots are dropped cleanly. */
    localStorage.setItem(
      `${WARM_SNAPSHOT_PREFIX}cities`,
      JSON.stringify({ version: 1, updatedAt: Date.now() - 48 * 3_600_000, data: BODY }),
    )
    expect(readWarmSnapshot('cities', schema)).toBeNull()
    expect(localStorage.getItem(`${WARM_SNAPSHOT_PREFIX}cities`)).toBeNull()

    /* Schema-incompatible or corrupt entries never crash. */
    localStorage.setItem(`${WARM_SNAPSHOT_PREFIX}cities`, '{corrupt')
    expect(readWarmSnapshot('cities', schema)).toBeNull()

    writeWarmSnapshot('cities', BODY, schema)
    clearWarmSnapshots()
    expect(readWarmSnapshot('cities', schema)).toBeNull()
  })
})
