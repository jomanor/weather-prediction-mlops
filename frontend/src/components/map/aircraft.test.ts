import { afterEach, describe, expect, it, vi } from 'vitest'

import type { AircraftCollection } from '@/api/schemas'
import { ApiError } from '@/api/client'
import { fetchAircraft, viewportBbox } from '@/components/map/aircraft'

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

function bounds(west: number, south: number, east: number, north: number) {
  return {
    getWest: () => west,
    getSouth: () => south,
    getEast: () => east,
    getNorth: () => north,
  }
}

afterEach(() => {
  vi.unstubAllGlobals()
})

describe('viewportBbox', () => {
  it('rounds to one decimal, matching the server cache key', () => {
    expect(viewportBbox(bounds(-4.24, 39.44, -3.76, 39.86))).toBe('-4.2,39.4,-3.8,39.9')
    expect(viewportBbox(bounds(-0.04, -0.04, 0.04, 0.04))).toBe('0.0,0.0,0.0,0.0')
  })

  it('accepts exactly ten degrees and refuses anything wider', () => {
    expect(viewportBbox(bounds(0, 0, 10, 10))).toBe('0.0,0.0,10.0,10.0')
    expect(viewportBbox(bounds(0, 0, 10.1, 10))).toBeNull()
    expect(viewportBbox(bounds(0, 0, 10, 10.1))).toBeNull()
  })

  it('returns null for unknown or non-finite bounds', () => {
    expect(viewportBbox(null)).toBeNull()
    expect(viewportBbox(undefined)).toBeNull()
    expect(viewportBbox(bounds(Number.NaN, 0, 1, 1))).toBeNull()
  })
})

describe('fetchAircraft', () => {
  it('requests the rounded bbox and parses the payload', async () => {
    const fetchMock = vi.fn(
      async () =>
        new Response(JSON.stringify(COLLECTION), {
          status: 200,
          headers: { 'Content-Type': 'application/json' },
        }),
    )
    vi.stubGlobal('fetch', fetchMock)

    const result = await fetchAircraft('-4.2,39.4,-3.8,39.9')

    expect(fetchMock).toHaveBeenCalledWith(
      '/api/v1/map/aircraft?bbox=-4.2%2C39.4%2C-3.8%2C39.9',
      expect.objectContaining({ headers: { Accept: 'application/json' } }),
    )
    expect(result.aircraft[0].callsign).toBe('IBE123')
  })

  it('surfaces the 503 as an ApiError (the map keeps working)', async () => {
    vi.stubGlobal(
      'fetch',
      vi.fn(
        async () =>
          new Response(
            JSON.stringify({
              error: {
                code: 'air_traffic_unavailable',
                message: 'OpenSky is unavailable (rate_limited)',
                request_id: 'req-1',
              },
            }),
            { status: 503, headers: { 'Content-Type': 'application/json' } },
          ),
      ),
    )

    await expect(fetchAircraft('-4.2,39.4,-3.8,39.9')).rejects.toMatchObject({
      name: 'ApiError',
      status: 503,
    })
    await expect(fetchAircraft('-4.2,39.4,-3.8,39.9')).rejects.toBeInstanceOf(ApiError)
  })
})
