import { act, renderHook } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { ApiError } from '@/api/client'
import type { AircraftCollection } from '@/api/schemas'
import { useAircraft } from '@/components/map/aircraft'

/** The hook's polling/gating, with an injected loader: no live network. */

const COLLECTION: AircraftCollection = {
  updated_at: '2026-12-13T12:00:00Z',
  source: 'opensky',
  aircraft: [
    {
      icao24: 'abc123',
      callsign: 'IBE123',
      lat: 39.6,
      lon: -3.5,
      altitude_m: 10_000,
      velocity_ms: 240,
      heading: 90,
      on_ground: false,
    },
  ],
}

const BOUNDS = {
  getWest: () => -4.24,
  getSouth: () => 39.44,
  getEast: () => -3.76,
  getNorth: () => 39.86,
}
const WIDE_BOUNDS = {
  getWest: () => -20,
  getSouth: () => 30,
  getEast: () => 5,
  getNorth: () => 45,
}

let visibility: DocumentVisibilityState = 'visible'
Object.defineProperty(document, 'visibilityState', {
  configurable: true,
  get: () => visibility,
})

function setVisibility(state: DocumentVisibilityState) {
  visibility = state
}

function loader() {
  return vi.fn(async (_bbox: string, _signal?: AbortSignal) => COLLECTION)
}

async function flush() {
  await act(async () => {
    await Promise.resolve()
  })
}

beforeEach(() => {
  visibility = 'visible'
  vi.useFakeTimers()
})

afterEach(() => {
  vi.useRealTimers()
})

describe('useAircraft fetch path', () => {
  it('fetches the rounded viewport once and exposes the payload', async () => {
    const load = loader()
    const { result } = renderHook(() => useAircraft(true, () => BOUNDS, load))

    await flush()

    expect(load).toHaveBeenCalledTimes(1)
    expect(load.mock.calls[0][0]).toBe('-4.2,39.4,-3.8,39.9')
    expect(result.current.status).toBe('ready')
    expect(result.current.data?.aircraft[0].icao24).toBe('abc123')
  })

  it('polls every 60 s while enabled', async () => {
    const load = loader()
    renderHook(() => useAircraft(true, () => BOUNDS, load))
    await flush()
    expect(load).toHaveBeenCalledTimes(1)

    await act(async () => {
      vi.advanceTimersByTime(59_000)
      await Promise.resolve()
    })
    expect(load).toHaveBeenCalledTimes(1)

    await act(async () => {
      vi.advanceTimersByTime(1_000)
      await Promise.resolve()
    })
    expect(load).toHaveBeenCalledTimes(2)
  })

  it('does not fetch while disabled', async () => {
    const load = loader()
    const { result } = renderHook(() => useAircraft(false, () => BOUNDS, load))
    await flush()

    await act(async () => {
      vi.advanceTimersByTime(120_000)
      await Promise.resolve()
    })
    expect(load).not.toHaveBeenCalled()
    expect(result.current.status).toBe('idle')
  })
})

describe('useAircraft visibility gating', () => {
  it('stays quiet on a hidden tab and pauses the poll until visible again', async () => {
    setVisibility('hidden')
    const load = loader()
    renderHook(() => useAircraft(true, () => BOUNDS, load))
    await flush()
    expect(load).not.toHaveBeenCalled()

    setVisibility('visible')
    await act(async () => {
      document.dispatchEvent(new Event('visibilitychange'))
      await Promise.resolve()
    })
    expect(load).toHaveBeenCalledTimes(1)

    setVisibility('hidden')
    await act(async () => {
      document.dispatchEvent(new Event('visibilitychange'))
      vi.advanceTimersByTime(180_000)
      await Promise.resolve()
    })
    expect(load).toHaveBeenCalledTimes(1)

    setVisibility('visible')
    await act(async () => {
      document.dispatchEvent(new Event('visibilitychange'))
      await Promise.resolve()
    })
    expect(load).toHaveBeenCalledTimes(2)
  })
})

describe('useAircraft refusals and failures', () => {
  it('skips a viewport wider than ten degrees without calling the API', async () => {
    const load = loader()
    const { result } = renderHook(() => useAircraft(true, () => WIDE_BOUNDS, load))
    await flush()

    await act(async () => {
      vi.advanceTimersByTime(120_000)
      await Promise.resolve()
    })
    expect(load).not.toHaveBeenCalled()
    expect(result.current.status).toBe('skipped')
  })

  it('refetches at once when the viewport becomes eligible (moveend)', async () => {
    const load = loader()
    let bounds = WIDE_BOUNDS
    const { result, rerender } = renderHook(
      ({ token }) => useAircraft(true, () => bounds, load, 60_000, token),
      { initialProps: { token: 0 } },
    )
    await flush()
    expect(result.current.status).toBe('skipped')
    expect(load).not.toHaveBeenCalled()

    /* Zooming into the 10° budget bumps the token: one immediate fetch. */
    bounds = BOUNDS
    rerender({ token: 1 })
    await flush()
    expect(load).toHaveBeenCalledTimes(1)
    expect(result.current.status).toBe('ready')
  })

  it('retries within seconds once the map reports bounds', async () => {
    /* The hook runs before MapLibre has bounds on a cold load; waiting the full
       poll interval left the layer blank for a minute. */
    const load = loader()
    let bounds: typeof BOUNDS | null = null
    const { result } = renderHook(() => useAircraft(true, () => bounds, load))
    await flush()
    expect(load).not.toHaveBeenCalled()
    expect(result.current.status).toBe('skipped')

    bounds = BOUNDS
    await act(async () => {
      vi.advanceTimersByTime(2_000)
      await Promise.resolve()
    })
    expect(load).toHaveBeenCalledTimes(1)
  })

  it('turns a 503 into the inline unavailable state', async () => {
    const load = vi.fn(async () => {
      throw new ApiError('OpenSky is unavailable (rate_limited)', 503)
    })
    const { result } = renderHook(() => useAircraft(true, () => BOUNDS, load))
    await flush()

    expect(result.current.status).toBe('unavailable')
    expect(result.current.data).toBeNull()
  })

  it('does not retry an absent endpoint on the poll interval', async () => {
    const load = vi.fn(async () => {
      throw new ApiError('Not found', 404)
    })
    const { result } = renderHook(() => useAircraft(true, () => BOUNDS, load))
    await flush()
    expect(load).toHaveBeenCalledTimes(1)

    /* An undeployed endpoint costs one request, not one a minute. */
    await act(async () => {
      vi.advanceTimersByTime(180_000)
      await Promise.resolve()
    })
    expect(load).toHaveBeenCalledTimes(1)
    expect(result.current.status).toBe('unavailable')
  })
})
