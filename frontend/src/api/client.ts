import type { z } from 'zod'

/**
 * Base URL for the FastAPI service. Defaults to the versioned relative `/api/v1`,
 * which is proxied by Vite in development and by the Netlify edge redirect in
 * production, so the app never needs a hard-coded host.
 */
export const API_BASE = (import.meta.env.VITE_API_BASE_URL ?? '/api/v1').replace(/\/+$/, '')

/** Per-request timeout matching Netlify's ~26-30 s upstream proxy ceiling. */
export const REQUEST_TIMEOUT_MS = 28_000

/** Plain-Spanish message shown during Render free-tier cold starts / gateway 502-504s. */
export const COLD_START_MESSAGE = 'El servidor está arrancando, reintentando automáticamente…'

export interface ApiErrorMetadata {
  code?: string
  requestId?: string
}

export class ApiError extends Error {
  readonly status: number
  readonly detail: unknown
  readonly code?: string
  readonly requestId?: string

  constructor(
    message: string,
    status: number,
    detail?: unknown,
    metadata?: ApiErrorMetadata,
  ) {
    super(message)
    this.name = 'ApiError'
    this.status = status
    this.detail = detail
    this.code = metadata?.code
    this.requestId = metadata?.requestId
  }

  get isNotFound() {
    return this.status === 404
  }

  /** True for network/timeout/gateway blips that warrant exponential backoff retries. */
  get isTransient(): boolean {
    if (this.code === 'schema_mismatch' || this.code === 'invalid_json') return false
    return (
      this.status === 0 ||
      this.status === 408 ||
      this.status === 502 ||
      this.status === 503 ||
      this.status === 504
    )
  }
}

export interface RequestOptions {
  signal?: AbortSignal
  /** Treat a 404 as `null` instead of throwing. Useful for optional series. */
  allowNotFound?: boolean
  /** Override per-request timeout in ms (defaults to `REQUEST_TIMEOUT_MS`). */
  timeoutMs?: number
}

export interface WriteOptions extends RequestOptions {
  body?: unknown
}

function fallbackErrorMessage(status: number): string {
  if (status === 502 || status === 503 || status === 504) {
    return COLD_START_MESSAGE
  }
  return `La API respondió ${status}`
}

function isAbortError(cause: unknown): boolean {
  return (cause instanceof DOMException || cause instanceof Error) && cause.name === 'AbortError'
}

function createTimedSignal(callerSignal?: AbortSignal, timeoutMs = REQUEST_TIMEOUT_MS) {
  const controller = new AbortController()
  let timedOut = false

  const onCallerAbort = () => {
    controller.abort(callerSignal?.reason)
  }
  if (callerSignal) {
    if (callerSignal.aborted) {
      controller.abort(callerSignal.reason)
    } else {
      callerSignal.addEventListener('abort', onCallerAbort, { once: true })
    }
  }

  const timer = setTimeout(() => {
    timedOut = true
    controller.abort()
  }, timeoutMs)

  return {
    signal: controller.signal,
    didTimeout: () => timedOut,
    cleanup: () => {
      clearTimeout(timer)
      callerSignal?.removeEventListener('abort', onCallerAbort)
    },
  }
}

/** POST/DELETE/PUT against the API, parsing the (optional) response body. */
export async function apiSend<T>(
  method: 'POST' | 'DELETE' | 'PUT',
  path: string,
  schema: z.ZodType<T, z.ZodTypeDef, unknown> | null,
  { signal, body, allowNotFound = false, timeoutMs = REQUEST_TIMEOUT_MS }: WriteOptions = {},
): Promise<T | null> {
  const timed = createTimedSignal(signal, timeoutMs)
  try {
    let response: Response
    try {
      response = await fetch(`${API_BASE}${path}`, {
        method,
        signal: timed.signal,
        headers: {
          Accept: 'application/json',
          ...(body !== undefined ? { 'Content-Type': 'application/json' } : {}),
        },
        body: body !== undefined ? JSON.stringify(body) : undefined,
      })
    } catch (cause) {
      if (timed.didTimeout()) {
        throw new ApiError(COLD_START_MESSAGE, 504, cause, { code: 'timeout' })
      }
      if (isAbortError(cause)) throw cause
      throw new ApiError('No se pudo contactar con la API.', 0, cause)
    }

    if (response.status === 404 && allowNotFound) return null
    if (!response.ok) {
      const err = await readDetail(response)
      throw new ApiError(
        err.message ?? fallbackErrorMessage(response.status),
        response.status,
        err.detail,
        { code: err.code, requestId: err.requestId },
      )
    }
    if (!schema) return null

    const payload = await parseJsonBody(response, path)
    const parsed = schema.safeParse(payload)
    if (!parsed.success) {
      const issue = parsed.error.issues[0]
      throw new ApiError(
        `Respuesta inesperada de la API en ${path} (${issue?.path.join('.')}: ${issue?.message})`,
        0,
        parsed.error.issues,
        { code: 'schema_mismatch' },
      )
    }
    return parsed.data
  } finally {
    timed.cleanup()
  }
}

/**
 * One GET + schema validation, keeping the `Response` so a caller can read
 * headers. Shared by `apiGet` (payload only) and `apiGetWithDataAge`.
 */
async function getJson<T>(
  path: string,
  schema: z.ZodType<T, z.ZodTypeDef, unknown>,
  { signal, allowNotFound = false, timeoutMs = REQUEST_TIMEOUT_MS }: RequestOptions = {},
): Promise<{ data: T; response: Response }> {
  const timed = createTimedSignal(signal, timeoutMs)
  try {
    let response: Response
    try {
      response = await fetch(`${API_BASE}${path}`, {
        signal: timed.signal,
        headers: { Accept: 'application/json' },
      })
    } catch (cause) {
      if (timed.didTimeout()) {
        throw new ApiError(COLD_START_MESSAGE, 504, cause, { code: 'timeout' })
      }
      if (isAbortError(cause)) throw cause
      throw new ApiError('No se pudo contactar con la API.', 0, cause)
    }

    if (response.status === 404 && allowNotFound) {
      return { data: null as T, response }
    }

    if (!response.ok) {
      const err = await readDetail(response)
      throw new ApiError(
        err.message ?? fallbackErrorMessage(response.status),
        response.status,
        err.detail,
        { code: err.code, requestId: err.requestId },
      )
    }

    const payload = await parseJsonBody(response, path)
    const parsed = schema.safeParse(payload)
    if (!parsed.success) {
      const issue = parsed.error.issues[0]
      throw new ApiError(
        `Respuesta inesperada de la API en ${path} (${issue?.path.join('.')}: ${issue?.message})`,
        0,
        parsed.error.issues,
        { code: 'schema_mismatch' },
      )
    }
    return { data: parsed.data, response }
  } finally {
    timed.cleanup()
  }
}

export async function apiGet<T>(
  path: string,
  schema: z.ZodType<T, z.ZodTypeDef, unknown>,
  options: RequestOptions = {},
): Promise<T> {
  const { data } = await getJson(path, schema, options)
  return data
}

/** Response header the API sets on the endpoints that know the data's age. */
export const DATA_AGE_HEADER = 'X-Data-Age-Seconds'

export interface DataAgeResponse<T> {
  data: T
  /**
   * Age in whole seconds of the freshest observation at response time, or
   * `null` when the header is absent (older backend, stripped by a proxy) or
   * does not parse to a non-negative integer.
   *
   * Lower bound only, never live authority: `/weather/current` is served
   * `public, max-age=30` with a strong ETag, so a revalidation answers 304 and
   * the browser replays the cached body *and* this stored header on a response
   * that looks like a normal 200 (a 304 never reaches `fetch`). Consumers must
   * therefore treat it as a floor — see `effectiveAgeSeconds`, which keeps the
   * larger of this carried-forward value and the payload's own timestamps.
   */
  dataAgeSeconds: number | null
}

/** Strictly a non-negative integer: `'12.5'`, `'-3'`, `'abc'`, `''` all yield null. */
export function parseDataAgeSeconds(value: string | null | undefined): number | null {
  if (typeof value !== 'string') return null
  const trimmed = value.trim()
  if (!/^\d+$/.test(trimmed)) return null
  const parsed = Number(trimmed)
  return Number.isSafeInteger(parsed) ? parsed : null
}

/**
 * `apiGet` plus the server-computed data age, for the surfaces that render a
 * freshness signal. Additive: every other call site keeps calling `apiGet`.
 */
export async function apiGetWithDataAge<T>(
  path: string,
  schema: z.ZodType<T, z.ZodTypeDef, unknown>,
  options: RequestOptions = {},
): Promise<DataAgeResponse<T>> {
  const { data, response } = await getJson(path, schema, options)
  return {
    data,
    dataAgeSeconds: parseDataAgeSeconds(response.headers.get(DATA_AGE_HEADER)),
  }
}

const REQUEST_ID_HEADER = 'X-Request-Id'

interface ParsedErrorBody {
  message: string | null
  code?: string
  requestId?: string
  detail: unknown
}

async function parseJsonBody(response: Response, path: string): Promise<unknown> {
  try {
    return await response.json()
  } catch (cause) {
    throw new ApiError(
      `Respuesta no válida de la API en ${path} (se esperaba JSON).`,
      response.status,
      cause,
      {
        code: 'invalid_json',
        requestId: response.headers.get(REQUEST_ID_HEADER) ?? undefined,
      },
    )
  }
}

/**
 * Parses the backend's frozen `{ error: { code, message, request_id, fields? } }`
 * envelope, falling back to legacy `{ detail }` strings for older deployments.
 */
async function readDetail(response: Response): Promise<ParsedErrorBody> {
  const headerRequestId = response.headers.get(REQUEST_ID_HEADER) ?? undefined
  try {
    const body: unknown = await response.json()
    if (body && typeof body === 'object') {
      if ('error' in body) {
        const envelope = (body as { error: unknown }).error
        if (envelope && typeof envelope === 'object') {
          const record = envelope as Record<string, unknown>
          const message = typeof record.message === 'string' && record.message ? record.message : null
          const code = typeof record.code === 'string' && record.code ? record.code : undefined
          const requestId =
            typeof record.request_id === 'string' && record.request_id
              ? record.request_id
              : headerRequestId
          return { message, code, requestId, detail: envelope }
        }
      }
      if ('detail' in body) {
        const detail = (body as { detail: unknown }).detail
        return {
          message: typeof detail === 'string' && detail ? detail : null,
          requestId: headerRequestId,
          detail,
        }
      }
    }
  } catch {
    /* non-JSON error body */
  }
  return { message: null, requestId: headerRequestId, detail: null }
}
